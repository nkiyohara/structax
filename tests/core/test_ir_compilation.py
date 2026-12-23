"""The compiler preserves checked SSA results while simplifying executable work."""

import re
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
from structax import ir
from structax import kernels as k
from structax.backends import by_name


def _woodbury(d, u, y):
    a = stx.diag(d, stx.positive_definite) + stx.low_rank(u)
    return stx.inv(a) @ y, stx.logdet(a)


def _text(program):
    compact = str(program)
    verbose = ir.format_program(program, show_checks=True)
    assert compact == ir.format_program(program)
    assert "Poly(terms=" not in compact + verbose
    assert len(compact) < 3000 and len(repr(program)) < 80
    assert " ! " in compact and "return (" in compact
    return compact, verbose


def test_only_explicit_safety_masks_are_excluded_from_rule_ranking():
    from structax.ir.trace import checked_input, fragment

    x = ir.Value((5,), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        valid = k.ne(x, 0)
        mask = checked_input(x, valid)
        branch = k.where(valid, x, 1)
        status = ir.require(k.all(valid))
        protected = ir.guard(mask, status)
        program = b.finish(protected)
    body, score, *_ = fragment(b.body, (protected,), (), (), x.dtype)
    _, ordinary, *_ = fragment(b.body, (branch,), (), (), x.dtype)
    assert int(score.flops) == 0 < int(ordinary.flops)
    assert int(program.work.flops) >= int(ordinary.flops)
    for instructions in (body, program.body):
        assert {"ne", "where", "check"} <= {ins.op for ins in instructions}


def test_woodbury_identity_dot_is_absent_from_ssa_work_and_hlo():
    n, rank = 2000, 50
    rng = np.random.default_rng(518)
    d = rng.uniform(1, 2, n)
    u = rng.normal(size=(n, rank)) / np.sqrt(n)
    y = rng.normal(size=n)
    with jax.enable_x64():
        args = tuple(map(jnp.asarray, (d, u, y)))
        plan = stx.plan(_woodbury(*args))
        program = plan._program
        assert 5_000_000 < float(program.work.flops) <= 6_058_657
        eyes = {v for ins in program.body if ins.op == "eye" for v in ins.outputs}
        # The determinant lemma still needs the additive I in the small core.
        uses = [[ins.op for ins in program.body if eye in ins.inputs] for eye in eyes]
        assert ["add"] in uses
        assert all(ops in (["add"], ["where"]) for ops in uses)
        compact, verbose = _text(program)
        assert "cholesky(" in compact and "! positive_definite" in compact
        assert "residual" in compact and "finite" in compact
        assert "guard(" not in compact and "guard(" in verbose and "verify(" in verbose
        assert compact.startswith(
            "program(x0: f64[n], x1: f64[n, m], x2: f64[n]) {  # n=2000, m=50"
        )
        divisor = re.search(r"(%\d+) = where\(%\d+, x0, %\d+\)", compact)
        assert divisor and f"= {divisor[1]}[:, None]" in compact
        compiled = jax.jit(lambda *arrays: plan.results(_woodbury(*arrays))).lower(*args)
        hlo = compiled.compiler_ir("hlo").as_hlo_text()
        # A [n,k] @ [k,k] dot has a [n,k] result. This plan only needs
        # matrix-vector products and the [k,n] @ [n,k] Gram matrix.
        assert " dot(" in hlo
        assert not re.search(r"= f64\[2000,50\][^\n]*? dot\(", hlo)
        solve, logdet = compiled.compile()(*args)
    assert solve.ok and logdet.ok
    dense = np.diag(d) + u @ u.T
    np.testing.assert_allclose(solve.value, np.linalg.solve(dense, y), rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(logdet.value, np.linalg.slogdet(dense)[1], rtol=1e-11)


def test_identities_dce_and_casts_preserve_values_and_statuses():
    x = ir.Value((3, 3), np.dtype("float32"))
    integer = ir.Value((3, 3), np.dtype("int32"))
    with ir.Builder((x, integer)) as b:
        eye = k.eye(n=3, dtype=integer.dtype)
        a = k.reshape(k.astype(x.T.T, dtype=x.dtype), shape=x.shape)
        hi = k.constant(value=1, dtype=np.float64)
        promoted = hi * integer
        result = (
            abs(abs(promoted)),
            -(-a.conj().conj()),
            (integer @ eye + 0) - 0,
            0 + eye @ integer,
        )
        status = ir.require(k.all(x >= 0))
        merged = k.maximum(k.maximum(0, status), k.maximum(status, status))
        guarded = b.emit("guard", result[0], merged, merged)[0]
        b.emit("neg", promoted)
        raw = ir.Program(b.inputs, tuple(b.body), (ir.Output((guarded, *result[1:]), merged),))
    program = ir.optimize_program(raw)
    ops = [ins.op for ins in program.body]
    assert set(ops).isdisjoint(
        {
            "matmul",
            "eye",
            "reshape",
            "div",
            "mul",
            "add",
            "sub",
            "neg",
            "conj",
            "transpose",
            "maximum",
        }
    )
    assert ops.count("abs") == ops.count("astype") == 1
    assert program.results[0].value[1:] == (x, integer, integer)
    (guard,) = (ins for ins in program.body if ins.op == "guard")
    assert guard.inputs[1:] == (status,) == guard.outputs[0].guards
    assert ir.optimize_program(program) is program
    a = np.arange(9, dtype=np.float32).reshape(3, 3)
    (actual,) = ir.run(program, (a, a.astype(np.int32)), by_name("numpy"))
    assert actual.status == stx.Status.OK and actual.value[0].dtype == np.float64
    np.testing.assert_array_equal(actual.value[0], a)


@pytest.mark.parametrize("code", [stx.Status.VIOLATED, stx.Status.UNRESOLVED])
@pytest.mark.parametrize("op", ["matmul", "mul", "add"])
def test_eliminated_checked_operand_keeps_failed_status_and_nan(code, op):
    x = ir.Value((2, 2), np.dtype("int32"))
    with ir.Builder((x,)) as b:
        s = ir.require(k.all(x > 0), code)
        identity = (
            k.eye(n=2, dtype=x.dtype) if op == "matmul" else b.constant(1 if op == "mul" else 0)
        )
        guarded = ir.guard(identity, s)
        value = k.declaration(op)(x, guarded)
        result = b.result(value)
        masked = k.where(k.eq(result.status, 0), k.astype(value, dtype=np.float64), np.nan)
        program = b.finish(replace(result, value=masked, diagnostics=(("raw", value),)))
    assert not any(ins.op == op for ins in program.body)
    preserved = dict(program.results[0].diagnostics)["raw"]
    assert preserved.guards == (s,) and program.results[0].status is s
    x_data = np.array([[1, -2], [3, 4]], dtype=x.dtype)
    (out,) = ir.run(program, (x_data,), by_name("numpy"))
    assert out.status == code and np.all(np.isnan(out.value))


def test_broadcast_signed_zero_nonfinite_and_signed_integer_clamps():
    x = ir.Value((2,), np.dtype("float64"))
    ix = ir.Value((2,), np.dtype("int32"))
    with ir.Builder((x, ix)) as b:
        larger = k.constant(value=((1,), (1,)), dtype=x.dtype)
        values = (x + 0.0, x - 0.0, x + -0.0, x * 0, x * larger, k.maximum(0, ix))
        program = b.finish(values)
    a = np.array([-0.0, np.inf])
    with np.errstate(invalid="ignore"):
        answers = ir.run(program, (a, np.array([-3, 2], np.int32)), by_name("numpy"))
    plus, sub, negative, product, broadcast, clamp = (out.value for out in answers)
    assert not np.signbit(plus[0]) and np.signbit(sub[0]) and np.signbit(negative[0])
    assert np.isnan(product[1]) and broadcast.shape == (2, 2)
    np.testing.assert_array_equal(clamp, [0, 2])


def test_recursive_dce_rewrites_captures_results_diagnostics_and_map_work():
    x = ir.Value((4, 3), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        rows = k.map(lambda p: abs(abs(p.conj())), x, count=4)
        program = b.finish(rows)
    (ins,) = (ins for ins in program.body if ins.op == "map")
    region = ins.inputs[0]
    assert [i.op for i in region.body] == ["abs"]
    assert int(ins.work.flops) == 12
    assert region.captures == (region.status,)
    a = np.arange(-6.0, 6.0).reshape(4, 3)
    (actual,) = ir.run(program, (a,), by_name("numpy"))
    np.testing.assert_array_equal(actual.value, abs(a))
    compact, verbose = _text(program)
    assert "map(region(p0: f64[3]) {\n    %1 = abs(p0)  # 3\n    return (%1,)" in compact
    assert "status=" in verbose and "region(" in str(region) and "map(region(" in str(ins)


def test_canonical_text_golden_and_named_dimensions():
    n = k.Poly.symbol("$0.0", 3)
    x = ir.Value((n,), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        v = abs(x)
        program = b.finish(ir.guard(v, ir.require(k.all(k.isfinite(v)))))
    assert str(program) == (
        "program(x0: f64[n]) {  # n=3\n  %0 = abs(x0)  ! finite  # n\n  return (%0)\n}"
    )
    assert "x0: f64[width]" in ir.format_program(program, names=["width"])
    verbose = ir.format_program(program, show_checks=True)
    assert "  %3 = check(%2, otherwise=2)" in verbose and "  %4 = guard(%0, %3)" in verbose
    assert "return (output(%4, status=%3))" in verbose


def test_kronecker_solve_and_tensor_network_text():
    def programs():
        a, b = np.diag([2.0, 4.0]), np.diag([1.0, 3.0, 5.0])
        kron = stx.kron(stx.dense(a, stx.positive_definite), stx.dense(b, stx.positive_definite))
        rules = stx.api.default_rules.without("lu")
        return (
            stx.plan(stx.solve(kron, np.arange(6.0)), rules=rules)._program,
            stx.plan(stx.einsum("ab,bc->ac", a, np.ones((2, 3))))._program,
        )

    with stx.use_backend("numpy"):
        kron, network = programs()
        assert str(kron).count("cholesky(") == 2
        assert re.findall(
            r"= cholesky\(.+\)  ! positive_definite, finite, hermitian  # 1/3·([nm])³", str(kron)
        ) == ["n", "m"]
        assert str(network).splitlines()[-3:] == [
            "  %0 = einsum(x0, x1, subscripts='ab,bc->ac')  ! finite  # 12",
            "  return (%0)",
            "}",
        ]
        for program, other in zip((kron, network), programs(), strict=True):
            compact, verbose = _text(program)
            assert compact == str(other)
            for name in ("maximum", "check", "verify", "guard"):
                assert verbose.count(f"= {name}(") == sum(i.op == name for i in program.body)


def test_nested_unary_identities_preserve_explicit_guard_scope():
    x = ir.Value((2,), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        columns = ir.require(x > 0, per_column=True)
        checked = ir.guard(x, columns)
        whole = b.whole_status(columns)
        rescaled = b.emit("guard", -checked, whole)[0]
        no_checks = b.emit("guard", x)[0]
        program = b.finish((-rescaled, no_checks, k.real(k.real(x))))
    first, second, third = program.results
    assert first.value.guards == (whole,) and first.status is whole
    assert second.value is x
    assert third.value is x and not any(i.op == "real" for i in program.body)
    assert not any(i.op == "neg" for i in program.body)
    answers = ir.run(program, (np.array([1.0, -2.0]),), by_name("numpy"))
    assert [r.status for r in answers] == [stx.Status.UNRESOLVED, stx.Status.OK, stx.Status.OK]


def test_only_inverse_permutations_cancel_on_equal_length_axes():
    x = ir.Value((2, 2, 2), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        cycle = k.moveaxis(x, source=0, destination=2)
        inverse = k.moveaxis(cycle, source=2, destination=0)
        twice = k.moveaxis(cycle, source=0, destination=2)
        program = b.finish((inverse, twice))
    assert program.results[0].value is x and program.results[1].value is not x
    a = np.arange(8.0).reshape(2, 2, 2)
    actual = ir.run(program, (a,), by_name("numpy"))
    np.testing.assert_array_equal(actual[0].value, a)
    np.testing.assert_array_equal(actual[1].value, np.moveaxis(np.moveaxis(a, 0, 2), 0, 2))


def test_complex_inf_and_user_identity_matrices_keep_dense_ieee_arithmetic():
    x = ir.Value((2,), np.dtype("complex128"))
    matrix = ir.Value((2, 2), x.dtype)
    with ir.Builder((x, matrix)) as b:
        one = k.constant(value=1, dtype=x.dtype)
        program = b.finish((x * one, x / one, x @ matrix))
    assert {"mul", "div", "matmul"}.issubset(i.op for i in program.body)
    a = np.array([complex(np.inf, 2), 3 - 0j])
    identity = np.eye(2, dtype=x.dtype)
    with np.errstate(invalid="ignore"):
        actual = ir.run(program, (a, identity), by_name("numpy"))
        expected = a * (1 + 0j), a / (1 + 0j), a @ identity
    for r, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(r.value, reference)


def test_status_parameters_and_checks_used_as_numerical_results():
    x = ir.Value((), np.dtype("float32"))
    s = ir.Value((), np.dtype("int32"))
    with ir.Builder((x, s)) as b:
        status = k.maximum(0, s)
        predicate = ir.require(k.isfinite(x))
        program = b.finish((ir.Output(ir.guard(x, s), status), predicate))
    assert "maximum" not in [i.op for i in program.body]
    assert program.results[0].status is s
    assert " = check(" in str(program)
    for code in stx.Status:
        result, checked = ir.run(program, (np.float32(np.nan), np.int32(code)), by_name("numpy"))
        assert result.status == code and checked.value == stx.Status.UNRESOLVED


def test_key_and_numeric_dtype_tokens_for_unused_input_slots():
    tokens = ("float64", "float32", "complex128", "complex64", "int64", "int32", "bool", "key")
    values = tuple(ir.Value((), t if t == "key" else np.dtype(t)) for t in tokens)
    p = ir.Program(values, (), (ir.Output(values[0], values[5]),))
    assert str(p).splitlines()[0] == (
        "program(x0: f64  ! status, x1: f32, x2: c128, x3: c64, x4: i64, x5: i32, "
        "x6: bool, x7: key) {"
    )


def test_identity_plan_binds_host_arrays_to_the_selected_jax_backend():
    x = ir.Value((2,), np.dtype("float32"))
    with ir.Builder((x,)) as builder:
        program = builder.finish(k.astype(x, dtype=x.dtype))
    assert program.results[0].value is x
    data = np.array([1, -2], dtype=np.float32)
    (actual,) = ir.run(program, (data,), by_name("jax"))
    assert isinstance(actual.value, jax.Array)
    np.testing.assert_array_equal(actual.value, data)


@pytest.mark.parametrize("left_eye", [True, False], ids=["eye_left", "eye_right"])
def test_dense_eye_preserves_ieee_values_and_guards(left_eye):
    x = ir.Value((2,), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        eye = k.eye(n=2, dtype=x.dtype)
        v = eye @ x if left_eye else x @ eye
        raw = b.raw_program((v, ir.guard(v[1], ir.require(k.isfinite(v[1])))))
    optimized = ir.optimize_program(raw)
    for data, status in (([np.inf, 2.0], stx.Status.UNRESOLVED), ([-0.0, 3.0], stx.Status.OK)):
        with np.errstate(invalid="ignore"):
            expected, actual = (
                ir.run(program, (np.array(data),), by_name("numpy")) for program in (raw, optimized)
            )
        assert actual[1].status == expected[1].status == status
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(after.value, before.value, strict=True)
            np.testing.assert_array_equal(np.signbit(after.value), np.signbit(before.value))


@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.bool_])
@pytest.mark.parametrize("backend", ["jax", "numpy"])
def test_real_and_conjugate_identity_preserve_values_and_dtype(dtype, backend):
    x = ir.Value((2,), np.dtype(dtype))
    with ir.Builder((x,)) as b:
        raw = b.raw_program((k.real(x), k.conj(x)))
    optimized = ir.optimize_program(raw)
    assert all(r.value is x for r in optimized.results)
    data = np.array([-0.0, 3.0], dtype=dtype)
    before, after = (ir.run(p, (data,), by_name(backend)) for p in (raw, optimized))
    for reference, answer in zip(before, after, strict=True):
        np.testing.assert_array_equal(answer.value, reference.value, strict=True)


@pytest.mark.parametrize(
    ("op", "left", "right"), [(k.mul, 2, 0), (k.add, 2, 3), (k.sub, -0.0, 0.0)]
)
def test_scalar_constant_arithmetic_matches_raw_program(op, left, right):
    with ir.Builder() as b:
        raw = b.raw_program(op(b.constant(left), b.constant(right)))
    optimized = ir.optimize_program(raw)
    assert {i.op for i in optimized.body} == {"constant"}
    (expected,), (answer,) = (ir.run(p, (), by_name("numpy")) for p in (raw, optimized))
    np.testing.assert_array_equal(answer.value, expected.value, strict=True)
    assert np.signbit(answer.value) == np.signbit(expected.value)


@pytest.mark.parametrize(("left", "right"), [(2e-40, 2.0), (1e-32, 1e-7)])
def test_constant_products_preserve_backend_subnormal_arithmetic(left, right):
    with ir.Builder() as b:
        raw = b.raw_program(
            k.constant(value=left, dtype=np.float32) * k.constant(value=right, dtype=np.float32)
        )
    optimized = ir.optimize_program(raw)
    for backend in ("numpy", "jax"):
        (reference,), (answer,) = (ir.run(p, (), by_name(backend)) for p in (raw, optimized))
        np.testing.assert_array_equal(answer.value, reference.value, strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_arithmetic_identities_preserve_backend_subnormal_handling(dtype):
    x = ir.Value((2,), np.dtype(dtype))
    with ir.Builder((x,)) as builder:
        one = k.constant(value=1, dtype=dtype)
        zero = k.constant(value=0, dtype=dtype)
        negative_zero = k.constant(value=-0.0, dtype=dtype)
        raw = builder.raw_program((x * one, x / one, x + negative_zero, x - zero))
    optimized = ir.optimize_program(raw)
    assert {"mul", "div", "add", "sub"} <= {i.op for i in optimized.body}
    tiny = np.finfo(dtype).smallest_subnormal
    data = np.array([tiny, -tiny], dtype=dtype)
    for backend in ("jax", "numpy"):
        before, after = (ir.run(p, (data,), by_name(backend)) for p in (raw, optimized))
        for reference, actual in zip(before, after, strict=True):
            assert np.asarray(actual.value).tobytes() == np.asarray(reference.value).tobytes()


def test_fused_reshape_preserves_order_and_guard():
    x = ir.Value((6,), np.dtype("float64"))
    with ir.Builder((x,)) as b:
        checked = ir.guard(x, ir.require(k.all(k.isfinite(x))))
        raw = b.raw_program(checked.reshape((3, 2)).reshape((2, 3)))
    optimized = ir.optimize_program(raw)
    (reshape,) = (i for i in optimized.body if i.op == "reshape")
    assert reshape.inputs == (checked,)
    for bad in (False, True):
        data = np.array([-0.0, 1.0, 2.0, 3.0, 4.0, np.inf if bad else 5.0])
        (before,), (after,) = (ir.run(p, (data,), by_name("numpy")) for p in (raw, optimized))
        assert after.status == before.status == (stx.Status.UNRESOLVED if bad else stx.Status.OK)
        np.testing.assert_array_equal(after.value, before.value, strict=True)
        np.testing.assert_array_equal(np.signbit(after.value), np.signbit(before.value))


def test_square_solve_dimensions_without_residual_matmul():
    with stx.use_backend("numpy"):
        matrix = stx.dense(np.eye(6), stx.positive_definite)
        rules = stx.api.default_rules.without("lu")
        plan = stx.plan(stx.solve(matrix, np.ones(6)), rules=rules, verify_residuals=False)
    assert str(plan._program).startswith("program(x0: f64[n, n], x1: f64[n]) {  # n=6\n")


@pytest.mark.torch
@pytest.mark.filterwarnings("error:.*functools.lru_cache.*")
def test_fullgraph_compute_specializes_distinct_matrix_shapes():
    torch = pytest.importorskip("torch")

    @torch.compile(fullgraph=True, isolate_recompiles=True, backend="aot_eager")
    @stx.compute
    def spd_system(a, rhs):
        return stx.solve(stx.dense(a, stx.positive_definite), rhs)

    for n in (5, 3):
        a = torch.diag(torch.arange(1, n + 1, dtype=torch.float64))
        rhs = torch.ones(n, dtype=a.dtype)
        torch.testing.assert_close(spd_system(a, rhs), torch.linalg.solve(a, rhs))


@pytest.mark.torch
@pytest.mark.filterwarnings("error:.*functools.lru_cache.*")
def test_fullgraph_plan_runs_with_changed_tensor_values():
    torch = pytest.importorskip("torch")
    rhs = torch.arange(4, dtype=torch.float64)

    def query(a):
        return stx.einsum("ij,j->i", a, rhs), stx.solve(stx.diag(rhs + 1), rhs)

    matrix = torch.eye(4, dtype=rhs.dtype)
    compiled = stx.plan(query(matrix)).compile(backend="aot_eager", fullgraph=True)
    for a in (matrix, -matrix):
        product, solution = compiled(query(a))
        torch.testing.assert_close(product, a @ rhs)
        torch.testing.assert_close(solution, rhs / (rhs + 1))
