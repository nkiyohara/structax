"""Local identities and backward liveness for a finished SSA program."""

from dataclasses import replace

import numpy as np

from .. import kernels
from .program import Instruction, Program, Region, live


def _subnormal(value):
    # Some backends flush subnormal inputs and results to zero during arithmetic.
    return value.dtype.kind == "f" and 0 < abs(value) < np.finfo(value.dtype).smallest_normal


class Rewrite:
    """Keep SSA substitutions and instruction origins for the planner's retained metadata."""

    def __init__(self):
        self.aliases = {}
        self.origins = {}
        self.definitions = {}
        self.nonnegative = set()
        self.params = set()

    def resolve(self, v):
        target = v
        while target in self.aliases:
            target = self.aliases[target]
        if target is not v:
            self.aliases[v] = target
        return target

    def origin(self, ins):
        return self.origins.get(ins.outputs, ins)

    def definition(self, v):
        ins = self.definitions.get(v)
        while ins is not None and ins.op == "guard":
            ins = self.definitions.get(ins.inputs[0])
        return ins

    def identity(self, op, x, other):
        """Is the other operand an identity for x, including its IEEE corner cases?"""
        producer = self.definition(other)
        if producer is None:
            return False
        if op == "matmul":
            return producer.op == "eye" and np.result_type(x.dtype, other.dtype).kind in "biu"
        if producer.op != "constant" or other.shape:
            return False
        literal = np.asarray(dict(producer.static)["value"], dtype=other.dtype)
        if op == "maximum":
            return (
                literal == 0
                and literal.dtype.kind in "iu"
                and np.dtype(x.dtype).kind in "iu"
                and x in self.nonnegative
            )
        kind = np.result_type(x.dtype, other.dtype).kind
        if op in ("div", "mul"):
            # Complex arithmetic mixes the real and imaginary components (0 * inf).
            return literal == 1 and kind != "c"
        if literal != 0 or kind == "c":
            return False
        if kind != "f" or np.dtype(x.dtype).kind in "biu":
            return True
        # x + (-0) and x - (+0) preserve the sign of either zero. For the
        # opposite sign we need evidence that x cannot be negative zero.
        source = self.definition(x)
        return np.signbit(literal) == (op == "add") or (
            source is not None and source.op in ("abs", "eye")
        )

    def replacement(self, ins, args):
        if len(ins.outputs) != 1 or not args:
            return None
        op = ins.op
        x = args[0]
        if op == "guard":
            if not args[1:] and not x.guards and x.per_column == ins.outputs[0].per_column:
                return x
        elif op in ("astype", "reshape"):
            if op == "reshape" or ins.outputs[0].dtype == x.dtype:
                return x
        elif op == "moveaxis":
            axes = dict(ins.static)
            if axes["source"] == axes["destination"]:
                return x
            inner = self.definition(x)
            if inner and inner.op == "moveaxis":
                previous = dict(inner.static)
                if (
                    previous["source"] == axes["destination"]
                    and previous["destination"] == axes["source"]
                ):
                    return inner.inputs[0]
        elif op in ("abs", "real", "conj", "neg", "transpose"):
            if op in ("real", "conj") and np.dtype(x.dtype).kind != "c":
                return x
            inner = self.definition(x)
            if inner is not None and inner.op == op:
                return x if op in ("abs", "real") else inner.inputs[0]
        elif op in ("matmul", "add", "sub", "div", "mul", "maximum"):
            y = args[1]
            if op == "maximum" and x is y:
                return x
            if self.identity(op, x, y):
                return x
            if op not in ("sub", "div") and self.identity(op, y, x):
                return y
        return None

    def constant_arithmetic(self, op, args, out):
        if out.shape or out.dtype.kind not in "biuf":
            return None
        literals = []
        for v in args:
            ins = self.definitions.get(v)
            if ins is None or ins.op != "constant" or v.shape or v.dtype.kind not in "biuf":
                return None
            literal = np.asarray(dict(ins.static)["value"], dtype=v.dtype)
            if (
                not np.isfinite(literal)
                or _subnormal(literal)
                or (op == "sub" and v.dtype.kind == "b")
            ):
                return None
            literals.append(literal)
        # A constant's optional operand determines its device and carries its guards.
        left, right = (self.definitions[v] for v in args)
        if left.inputs != right.inputs:
            return None
        operation = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op]
        with np.errstate(all="ignore"):
            result = operation(*literals, dtype=out.dtype)
        if _subnormal(result):
            return None
        options = {"dtype": out.dtype, "value": result.item()}
        _, work = kernels.describe("constant", *left.inputs, **options)
        return Instruction("constant", left.inputs, tuple(options.items()), (out,), work)

    def record(self, body, ins, original):
        body.append(ins)
        if ins is not original:
            self.origins[ins.outputs] = self.origin(original)
        for v in ins.outputs:
            self.definitions[v] = ins
        # maximum(0, x) is also a common *numerical* clamp (e.g. on signed
        # exponents). Prove the range of its operand before dropping the clamp.
        op = ins.op
        if ins.outputs[-1].dtype == "key" or np.dtype(ins.outputs[-1].dtype).kind not in "iu":
            return
        if op in ("check", "verify") or any(isinstance(v, Region) for v in ins.inputs):
            self.nonnegative.add(ins.outputs[-1])
        elif op in ("max", "guard", "reshape") and ins.inputs[0] in self.nonnegative:
            self.nonnegative.add(ins.outputs[0])
        elif op == "maximum" and not self.nonnegative.isdisjoint(ins.inputs):
            self.nonnegative.add(ins.outputs[0])
        elif op == "constant" and not ins.outputs[0].shape:
            if np.asarray(dict(ins.static)["value"], dtype=ins.outputs[0].dtype) >= 0:
                self.nonnegative.add(ins.outputs[0])
        elif op == "astype" and ins.inputs[0].dtype == np.bool_:
            self.nonnegative.add(ins.outputs[0])
        elif op == "mul":
            # Network statuses are an integer-cast predicate times a failure code.
            # Multiplication by this 0 or 1 cannot overflow a nonnegative code.
            for bit, code in (ins.inputs, ins.inputs[::-1]):
                cast = self.definition(bit)
                if (
                    code in self.nonnegative
                    and cast
                    and cast.op == "astype"
                    and cast.inputs[0].dtype == np.bool_
                ):
                    self.nonnegative.add(ins.outputs[0])
                    break

    def metadata(self, v):
        guards = tuple(dict.fromkeys(map(self.resolve, v.guards)))
        source = self.resolve(v.source)
        return (
            v
            if guards == v.guards and source is v.source
            else replace(v, guards=guards, source=source)
        )

    def fold(self, body, ins, out, kept, args):
        # Include dependencies of the removed operand even on manually assembled IR.
        inherited = (g for v in args for g in v.guards if g in self.params or g in self.definitions)
        guards = tuple(dict.fromkeys((*out.guards, *inherited)))
        if out.dtype != kept.dtype:
            _, work = kernels.describe("astype", kept, dtype=out.dtype)
            cast = replace(out, guards=kept.guards, source=None)
            self.record(
                body, Instruction("astype", (kept,), (("dtype", out.dtype),), (cast,), work), ins
            )
            kept = cast
        # Builder outputs carry all visible operand guards. Preserve that exact scope:
        # an intervening guard can replace column checks with a single whole status.
        if kept.guards != guards or kept.per_column != out.per_column:
            source = kept.source if kept.source is not None else kept
            guarded = replace(out, guards=guards, source=None if out.per_column else source)
            self.record(
                body, Instruction("guard", (kept, *guards), (), (guarded,), kernels.Work()), ins
            )
            kept = guarded
        self.aliases[ins.outputs[0]] = kept

    def block(self, instructions):
        body = []
        # A parameter explicitly passed as a guard obeys the Status contract.
        self.nonnegative.update(
            v
            for ins in instructions
            if ins.op == "guard"
            for v in ins.inputs[1:]
            if v in self.params
        )
        for ins in instructions:
            args = tuple(
                self.region(v) if isinstance(v, Region) else self.resolve(v) for v in ins.inputs
            )
            if ins.op == "guard":
                args = (args[0], *dict.fromkeys(args[1:]))
            outs = tuple(map(self.metadata, ins.outputs))
            if ins.op == "reshape":
                inner = self.definitions.get(args[0])
                if inner is not None and inner.op == "reshape":
                    args = inner.inputs
            kept = self.replacement(ins, args)
            if kept is not None and kept.shape == outs[0].shape:
                self.fold(body, ins, outs[0], kept, args)
                continue

            work = ins.work
            if any(isinstance(v, Region) and v is not old for v, old in zip(args, ins.inputs)):
                _, work = kernels.describe(ins.op, *args, **dict(ins.static))
            rewritten = ins
            if args != ins.inputs or outs != ins.outputs:
                rewritten = replace(ins, inputs=args, outputs=outs, work=work)
            if ins.op in ("add", "sub", "mul"):
                constant = self.constant_arithmetic(ins.op, args, outs[0])
                if constant is not None:
                    rewritten = constant
            self.record(body, rewritten, ins)
            self.aliases.update(
                (old, new) for old, new in zip(ins.outputs, outs, strict=True) if new is not old
            )
        return tuple(body)

    def region(self, region):
        self.params.update(region.params)
        body = self.block(region.body)
        values = tuple(map(self.resolve, region.results))
        status = self.resolve(region.status)
        body, captures = live(body, (*values, status), region.params)
        if (
            body == region.body
            and captures == region.captures
            and values == region.results
            and status is region.status
        ):
            return region
        return replace(region, captures=captures, body=body, results=values, status=status)

    def program(self, program):
        self.params.update(program.inputs)
        self.nonnegative.update(r.status for r in program.results if r.status in self.params)
        for _ in range(8):
            body = self.block(program.body)
            results = tuple(
                replace(
                    r,
                    value=tuple(map(self.resolve, r.value))
                    if isinstance(r.value, tuple)
                    else self.resolve(r.value),
                    status=self.resolve(r.status),
                    diagnostics=tuple((k, self.resolve(v)) for k, v in r.diagnostics),
                )
                for r in program.results
            )
            roots = (v for r in results for v in r.leaves())
            body, _ = live(body, roots, program.inputs)
            if body == program.body and results == program.results:
                break
            program = Program(program.inputs, body, results)
        return program


def optimize_program(program: Program) -> Program:
    """Fold typed identities, preserve guard dependencies, and prune unused instructions."""
    return Rewrite().program(program)
