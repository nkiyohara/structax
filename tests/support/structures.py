"""Random structured expressions for the fuzzer, each with its dense matrix.

An expression is built bottom-up from a seeded generator, and its dense matrix is built
alongside it by NumPy alone, never by Structax, so the two are independent witnesses of
the same map. A property is promised only where the construction makes it true: a leaf
is positive definite because it was built as X Xᴴ + c I, a sum of positive definite
terms is promised so only through the planner's own facts, never by hand.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from support.boundary import convolution_matrix

import structax as stx

Array = Any


@dataclass(frozen=True)
class Sample:
    """An operator, its dense matrix, and the queries that make sense of it.

    `queries` maps a short name to a pair: a function from the operator to a Structax
    query, and a function from the dense matrix to the expected value. A query appears
    only when its premises hold by construction: solve and slogdet for an invertible
    operator, logdet for a positive definite one, eigvals for a Hermitian one."""

    operator: Any
    dense: np.ndarray
    queries: dict[str, tuple[Any, Any]]
    seed: int
    source: str

    def describe(self) -> str:
        """The expression as code, for a failure message that can be pasted to
        reproduce it."""
        return self.source


@dataclass(frozen=True)
class _Expression:
    code: str
    matrix: np.ndarray
    invertible: bool
    hermitian: bool
    psd: bool


def _matvec(v, matrix):
    return matrix @ v


class _Generator:
    def __init__(self, seed, complex_):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.complex = complex_
        self.arrays = {}

    def draw(self, *shape):
        values = self.rng.standard_normal(shape)
        return values + 1j * self.rng.standard_normal(shape) if self.complex else values

    def store(self, value):
        name = f"a{len(self.arrays)}"
        self.arrays[name] = np.asarray(value)
        return name

    def leaf(self, n, kind=None):
        if kind is None:
            kind = self.rng.choice(
                (
                    "dense",
                    "spd",
                    "psd",
                    "diagonal",
                    "triangular",
                    "orthonormal",
                    "permutation",
                    "identity",
                    "toeplitz",
                    "circulant",
                    "reflect",
                    "dirichlet",
                    "banded",
                    "low_rank",
                    "linear",
                    "sparse",
                )
            )
        hermitian = kind in ("spd", "psd", "diagonal", "identity", "toeplitz", "low_rank")
        invertible = kind not in ("psd", "low_rank", "sparse")
        data = self.draw(n, n)
        if kind in ("spd", "psd", "low_rank"):
            if kind == "spd":
                matrix = data @ data.conj().T + n * np.eye(n)
                args = (matrix,)
                code = f"stx.dense({self.store(matrix)}, stx.positive_definite)"
            else:
                u = data[:, : max(1, n // 2)]
                if kind == "psd":
                    matrix = u @ u.conj().T
                    args = (matrix,)
                    code = f"stx.dense({self.store(matrix)}, stx.positive_semidefinite)"
                else:
                    args = (u,)
                    code = f"stx.low_rank({self.store(u)})"
        elif kind in ("dense", "linear", "triangular"):
            matrix = data + np.diag(1 + np.sum(np.abs(data), axis=1))
            args = (matrix,)
            stored = self.store(matrix)
            if kind == "linear":
                code = f"stx.linear(_matvec, ({n}, {n}), {stored}.dtype, inputs=({stored},))"
            else:
                code = f"stx.{kind}({stored})"
        elif kind in ("diagonal", "banded"):
            diagonal = 1 + np.abs(data[0])
            args = (diagonal,)
            main = self.store(diagonal)
            if kind == "banded":
                upper = data[1, 1:]
                args = (diagonal, upper)
                code = f"stx.banded(({main}, {self.store(upper)}), (0, 1))"
            else:
                code = f"stx.diag({main}, stx.positive_definite)"
        elif kind in ("toeplitz", "circulant"):
            column = data[0].copy()
            column[0] = 1 + 2 * np.sum(np.abs(column[1:]))
            args = (column,)
            promise = ", stx.positive_definite" if kind == "toeplitz" else ""
            code = f"stx.{kind}({self.store(column)}{promise})"
        elif kind in ("reflect", "dirichlet"):
            side = data[0, 0] / 4
            taps = np.array([side, 1 + 2 * abs(side), side])
            hermitian = not self.complex
            args = (taps, (n,))
            promise = ", stx.positive_definite" if hermitian else ""
            code = (
                f"stx.structures.convolution({self.store(taps)}, ({n},){promise}, "
                f"boundary={str(kind)!r})"
            )
        elif kind == "orthonormal":
            q, _ = np.linalg.qr(data)
            args = (q,)
            code = f"stx.orthonormal({self.store(q)})"
        elif kind == "permutation":
            dtypes = (np.uint8, np.int16, np.uint32, np.int64)
            args = (self.rng.permutation(n).astype(dtypes[(self.seed + len(self.arrays)) % 4]),)
            code = f"stx.permutation({self.store(args[0])})"
        elif kind == "sparse":
            values = data[:2].ravel()
            coordinates = self.rng.integers(n, size=(2, values.size), dtype=np.int32)
            coordinates[:, -1] = coordinates[:, 0]
            args = (values, *coordinates, (n, n))
            v, r, c = map(self.store, args[:3])
            code = f"stx.sparse({v}, {r}, {c}, ({n}, {n}))"
        else:
            args = (n,)
            code = f"stx.identity({n})"
        return _Expression(code, leaf_matrix(kind, *args), invertible, hermitian, hermitian)

    def tree(self, n, depth):
        if depth <= 1 or self.rng.random() < 0.24:
            return self.leaf(n)
        choices = ["sum", "product", "adjoint", "transpose", "inverse"]
        if n >= 4 and n % 2 == 0:
            choices.extend(["kron", "mapped_direct_sum", "block"])
        kind = self.rng.choice(choices)
        size = n // 2 if kind in ("kron", "mapped_direct_sum", "block") else n
        a = self.tree(size, depth - 1)
        if kind == "inverse" and a.invertible:
            return _Expression(
                f"stx.inv({a.code})", np.linalg.inv(a.matrix), True, a.hermitian, a.psd
            )
        if kind in ("adjoint", "inverse", "transpose"):
            transpose = kind == "transpose"
            code = f"({a.code}).{'T' if transpose else 'H'}"
            matrix = a.matrix.T if transpose else a.matrix.conj().T
            return _Expression(code, matrix, a.invertible, a.hermitian, a.psd)
        b = self.tree(2 if kind == "kron" else size, depth - 1)
        nonsingular = a.invertible and b.invertible
        hermitian = a.hermitian and b.hermitian
        psd = a.psd and b.psd
        if kind == "sum":
            w = self.rng.choice([1.0, 1.0, 0.5, -0.5]).item()
            if self.complex and self.rng.random() < 0.25:
                w += 0.25j
            code = f"({a.code} + ({w!r}) * {b.code})"
            psd = psd and np.isreal(w) and w.real > 0
            return _Expression(
                code,
                a.matrix + w * b.matrix,
                psd and (a.invertible or b.invertible),
                hermitian and np.isreal(w),
                psd,
            )
        if kind == "product":
            return _Expression(
                f"({a.code} @ {b.code})", a.matrix @ b.matrix, nonsingular, False, False
            )
        if kind == "kron":
            return _Expression(
                f"stx.kron({a.code}, {b.code})",
                np.kron(a.matrix, b.matrix),
                nonsingular,
                hermitian,
                psd,
            )
        zero = np.zeros_like(a.matrix)
        if kind == "block":
            upper = self.tree(size, depth - 1)
            code = f"stx.block([[{a.code}, {upper.code}], [None, {b.code}]])"
            matrix = np.block([[a.matrix, upper.matrix], [zero, b.matrix]])
            return _Expression(code, matrix, nonsingular, False, False)
        code = f"stx.block_diag({a.code}, {b.code})"
        return _Expression(
            code, np.block([[a.matrix, zero], [zero, b.matrix]]), nonsingular, hermitian, psd
        )

    def sample(self, expr, *, columns=(), offsets=()):
        rhs = self.draw(expr.matrix.shape[1], *columns)
        lines = [
            f"# seed {self.seed}",
            "import jax",
            "import numpy as np",
            "import structax as stx",
            "jax.config.update('jax_enable_x64', True)",
        ]
        if "_matvec" in expr.code:
            lines.extend(["def _matvec(v, matrix):", "    return matrix @ v"])
        for name, value in self.arrays.items():
            lines.append(f"{name} = np.array({value.tolist()!r}, dtype={value.dtype.name!r})")
        lines += [f"K = {expr.code}", f"rhs = np.array({rhs.tolist()!r})"]
        # The exact expression printed on failure is also the one evaluated here.
        op = eval(expr.code, {"stx": stx, "_matvec": _matvec, **self.arrays})
        queries = query_pairs(
            rhs,
            invertible=expr.invertible,
            positive=expr.psd and expr.invertible,
            hermitian=expr.hermitian,
            square=expr.matrix.shape[0] == expr.matrix.shape[1],
            offsets=offsets,
        )
        return Sample(op, expr.matrix, queries, self.seed, "\n".join(lines))


def random_sample(seed: int, *, depth: int = 3, complex_: bool = False) -> Sample:
    """An expression of at most `depth` levels, from `seed` alone.

    Leaves: dense (general, positive definite, positive semidefinite), diagonal,
    triangular, orthonormal, permutation, identity, Toeplitz, circulant, reflected
    and Dirichlet convolution, banded,
    low-rank, sparse by coordinates, and a map known by its action. Composites:
    weighted sums, products, Kronecker products, direct sums, 2 × 2 block matrices,
    inverses of invertible parts, adjoints and transposes. Sides stay small (at most
    24) so that the dense witness is cheap."""
    if depth < 1:
        raise ValueError("depth must be positive")
    generator = _Generator(seed, complex_)
    n = int(generator.rng.choice((2, 3, 4, 6, 8)))
    return generator.sample(generator.tree(n, depth))


def wide_sum(seed: int, terms: int) -> Sample:
    """A sum of `terms` Kronecker products of positive definite and semidefinite
    factors, for measuring how the planner scales with the number of terms."""
    if terms < 1:
        raise ValueError("terms must be positive")
    generator = _Generator(seed, False)
    products = []
    matrices = []
    for i in range(terms):
        kind = "spd" if i == 0 else "psd"
        left, right = generator.leaf(2, kind), generator.leaf(3, kind)
        products.append(f"stx.kron({left.code}, {right.code})")
        matrices.append(np.kron(left.matrix, right.matrix))
    return generator.sample(_Expression(" + ".join(products), sum(matrices), True, True, True))


def deep_sample(seed: int, *, complex_: bool = False) -> Sample:
    generator = _Generator(seed, complex_)
    block = seed % 2 == 1
    nested = seed % 4 >= 2
    side = (2, 4, 8)[(seed // 4) % 3]

    def axis(n):
        return generator.leaf(n, generator.rng.choice(("spd", "diagonal", "toeplitz")))

    def inverse(a):
        return _Expression(f"stx.inv({a.code})", np.linalg.inv(a.matrix), True, a.hermitian, a.psd)

    def kron(invert_axis=False):
        a, b = axis(side), axis(min(side, 4) if block else side)
        if invert_axis:
            a = inverse(a)
        return _Expression(
            f"stx.kron({a.code}, {b.code})", np.kron(a.matrix, b.matrix), True, True, True
        )

    left, right = kron(nested), kron()
    if block:
        upper = kron(True)
        code = f"stx.block([[{left.code}, {upper.code}], [None, {right.code}]])"
        matrix = np.block([[left.matrix, upper.matrix], [np.zeros_like(left.matrix), right.matrix]])
        expr = _Expression(code, matrix, True, False, False)
        if nested:
            expr = inverse(expr)
    else:
        summed = _Expression(
            f"({left.code} + {right.code})", left.matrix + right.matrix, True, True, True
        )
        expr = inverse(summed)
    return generator.sample(expr)


def leaf_matrix(kind, *arrays):
    a = np.asarray(arrays[0])
    if kind in ("reflect", "dirichlet"):
        return convolution_matrix(a, arrays[1], kind)
    if kind in ("dense", "spd", "psd", "orthonormal", "linear"):
        return a
    if kind == "diagonal":
        return np.diag(a)
    if kind == "sparse":
        rows, cols, shape = arrays[1:]
        matrix = np.zeros(shape, dtype=a.dtype)
        np.add.at(matrix, (rows, cols), a)
        return matrix
    if kind == "triangular":
        return np.tril(a)
    if kind == "permutation":
        return np.eye(a.size)[a]
    if kind == "identity":
        return np.eye(int(a))
    if kind == "banded":
        return np.diag(a) + np.diag(np.asarray(arrays[1]), k=1)
    if kind == "low_rank":
        return a @ a.conj().T
    if kind in ("toeplitz", "circulant"):
        indices = np.arange(a.size)
        offset = indices[:, None] - indices[None, :]
        if kind == "circulant":
            return a[offset % a.size]
        entries = a[np.abs(offset)]
        return np.where(offset < 0, entries.conj(), entries)
    raise ValueError(f"unknown leaf kind {kind!r}")


def query_pairs(rhs, *, invertible, positive, hermitian, square=True, offsets=()):
    b = np.asarray(rhs)
    pairs = {"apply": (lambda a: stx.apply(a, rhs), lambda a: a @ b)}
    if square:
        pairs["quad"] = (
            lambda a: stx.quadratic_form(a, rhs),
            lambda a: np.sum(b.conj() * (a @ b), axis=0),
        )
    pairs["diagonal"] = (stx.diagonal, np.diagonal)
    if square:
        pairs["trace"] = (stx.trace, np.trace)
    for k in offsets:
        pairs[f"diagonal offset {k}"] = (
            lambda a, k=k: stx.diagonal(a, offset=k),
            lambda a, k=k: np.diagonal(a, offset=k),
        )
    if invertible:
        pairs["solve"] = (lambda a: stx.solve(a, rhs), lambda a: np.linalg.solve(a, b))
        pairs["slogdet"] = (stx.slogdet, np.linalg.slogdet)
    if positive:
        pairs["logdet"] = (stx.logdet, lambda a: np.linalg.slogdet(a)[1])
    if hermitian:
        pairs["eigvals"] = (stx.eigvals, np.linalg.eigvalsh)
    return pairs


def structured_sample(seed):
    """Cover every newer family in seed order, including rectangular operators."""
    variant, family = divmod(seed, 6)
    gen = _Generator(seed, complex_=bool(variant % 2))
    rng = gen.rng
    n = int(rng.integers(3, 6))
    invertible = hermitian = positive = False

    if family == 0:
        rank = int(rng.integers(1, 4))
        first, second = gen.draw(2, 3, rank), gen.draw(rank, n, 2)
        names = gen.store(first[None]), gen.store(second[..., None])
        source = f"stx.structures.tensor_train(({names[0]}, {names[1]}))"
        matrix = sum(np.kron(first[..., k], second[k]) for k in range(rank))
    elif family == 1:
        rank = 1 + variant % 3
        d, u, v = 2 + rng.random(n), gen.draw(n, rank) / 8, gen.draw(n, rank) / 8
        transitions = gen.draw(n - 1, rank, rank) / (4 * rank)
        lower = np.zeros((n, n), dtype=u.dtype)
        for column in range(n):
            state = v[column]
            for row in range(column + 1, n):
                state = transitions[row - 1] @ state
                lower[row, column] = u[row] @ state
        off_diagonal = lower + lower.conj().T
        scale = max(1, 2 * np.max(np.sum(np.abs(off_diagonal), axis=1)))
        u /= scale
        matrix = np.diag(d) + off_diagonal / scale
        arrays = ", ".join(map(gen.store, (d, u, v)))
        source = (
            f"stx.state_space.semiseparable({arrays}, stx.positive_definite, "
            f"transitions={gen.store(transitions)}, chunk_size={2 + variant % n})"
        )
        invertible = hermitian = positive = True
    elif family == 2:
        width = 1 + variant % 3
        diagonal = gen.draw(n, width, width) / 8 + 4 * np.eye(width)
        lower, upper = (gen.draw(n - 1, width, width) / 8 for _ in range(2))
        matrix = np.zeros((n, width, n, width), dtype=diagonal.dtype)
        blocks = np.arange(n)
        matrix[blocks, :, blocks, :] = diagonal
        matrix[blocks[1:], :, blocks[:-1], :] = lower
        matrix[blocks[:-1], :, blocks[1:], :] = upper
        matrix = matrix.reshape(n * width, n * width)
        diag_code, lower_code, upper_code = map(gen.store, (diagonal, lower, upper))
        source = f"stx.structures.block_tridiagonal({diag_code}, {lower_code}, upper={upper_code})"
        invertible = True
    elif family == 3:
        rows = np.r_[np.arange(n), np.arange(n - 1), 0]
        cols = np.r_[np.arange(n), np.arange(1, n), 1]
        values = np.r_[3 + rng.random(n), gen.draw(n) / 8]
        matrix = leaf_matrix("sparse", values, rows, cols, (n, n))
        source = (
            f"stx.sparsity.static_sparse({gen.store(values)}, {tuple(rows.tolist())}, "
            f"{tuple(cols.tolist())}, ({n}, {n}))"
        )
        invertible = True
    else:
        m = n + (-1 if variant % 3 == 1 else 2)
        rank = int(rng.integers(1, min(m, n) + 1))
        left, _ = np.linalg.qr(gen.draw(m, rank))
        right, _ = np.linalg.qr(gen.draw(n, rank))
        singular = 1 + rng.random(rank)
        entries = (left * singular) @ right.conj().T
        inverse = (right / singular) @ left.conj().T
        stored = f"stx.dense({gen.store(entries)})"
        if family == 4:
            source, matrix = f"stx.pinv({stored}, rank={rank})", inverse
        else:
            source = f"stx.linalg.null_space({stored}, rank={rank})"
            matrix = np.eye(n) - inverse @ entries

    if variant % 3 == 1:
        source, matrix = f"({source}).H", matrix.conj().T
    elif variant % 3 == 2:
        source, matrix = f"({source}).T", matrix.T

    offsets = (-1, 1, int(rng.integers(-matrix.shape[0] - 1, matrix.shape[1] + 2)))
    expr = _Expression(source, matrix, invertible, hermitian, positive)
    return gen.sample(
        expr, columns=(2,) if variant % 2 else (), offsets=tuple(dict.fromkeys(offsets))
    )


def corrupted_sample(seed: int) -> tuple[Sample, str]:
    """A random sample with one input changed so that a requirement its plan checks is
    false: an out-of-range selection index or sparse coordinate, a promised positive
    definite leaf made indefinite, or a pivot of an inverted triangular or diagonal leaf
    set to zero. The
    second value names the corruption, for the failure message. Only corruptions the
    chosen plan actually checks are made, so the property cannot flake."""
    kinds = ("selection", "positive_definite", "triangular", "diagonal", "sparse")
    variant, family = divmod(seed, len(kinds))
    generator = _Generator(seed, complex_=variant % 3 == 2)
    rng = generator.rng
    n = int(rng.integers(2, 7))
    kind = kinds[family]
    columns = (2,) if variant % 2 else ()
    where = f"seed {seed}, {kind}"

    if kind == "selection":
        adjoint = variant % 2 == 1
        k = n + 1
        valid = rng.integers(0, n, k, dtype=np.int32)
        row = int(rng.integers(k))
        broken = valid.copy()
        broken[row] = n if variant % 4 in (1, 2) else -1
        rhs = generator.draw(k if adjoint else n, *columns)
        if variant % 3 == 0:
            rhs = rng.integers(1, 10, rhs.shape, dtype=np.int64)

        def build(indices):
            r = stx.selection(indices, n)
            return r.H if adjoint else r

        def dense(indices):
            # An unchecked selection substitutes index zero for an invalid entry.
            safe = np.where((0 <= indices) & (indices < n), indices, 0)
            r = np.eye(n)[safe]
            return r.T if adjoint else r

        def apply(r):
            return r @ rhs

        queries = {
            "apply": (apply, apply),
            "trace of Gram": (lambda r: stx.trace(r.H @ r), lambda r: np.trace(r.T @ r)),
            "diagonal of Gram": (lambda r: stx.diagonal(r.H @ r), lambda r: np.diag(r.T @ r)),
        }
        if not adjoint:

            def damped_cg(r):
                gram = stx.assume(r.H @ r + 0.5 * stx.identity(n), stx.positive_definite)
                return stx.solve(gram, rhs, method=stx.methods.CG())

            queries["damped Gram solve"] = (
                damped_cg,
                lambda r: np.linalg.solve(r.T @ r + 0.5 * np.eye(n), rhs),
            )
        description = f"selection index {row} set to {broken[row]} outside [0, {n})"
    elif kind == "sparse":
        values = generator.draw(2 * n)
        if variant % 3 == 0:
            values = rng.integers(-5, 6, size=values.shape)
        valid = rng.integers(n, size=(2, values.size), dtype=np.int32)
        axis = variant % 2
        entry = int(rng.integers(values.size))
        broken = valid.copy()
        broken[axis, entry] = -1 if variant % 4 < 2 else n
        rhs = generator.draw(n, *columns)

        def build(coordinates):
            return stx.sparse(values, *coordinates, (n, n))

        def dense(coordinates):
            safe = np.where((0 <= coordinates) & (coordinates < n), coordinates, 0)
            return leaf_matrix("sparse", values, *safe, (n, n))

        queries = {
            "apply": (lambda a: a @ rhs, lambda a: a @ rhs),
            "diagonal": (stx.diagonal, np.diagonal),
            "trace": (stx.trace, np.trace),
        }
        dimension = ("row", "column")[axis]
        description = f"sparse {dimension} {entry} set to {broken[axis, entry]} outside [0, {n})"
    else:
        row = int(rng.integers(n))
        valid = generator.draw(n, n)
        if kind == "positive_definite":
            valid = valid @ valid.conj().T + n * np.eye(n)
            broken = valid.copy()
            broken[row, row] = -1

            def build(a):
                return stx.dense(a, stx.positive_definite)

            if variant % 2:
                queries = {
                    "logdet of Kronecker product": (
                        lambda a: stx.logdet(stx.kron(stx.identity(2), a)),
                        lambda a: 2 * np.linalg.slogdet(a)[1],
                    )
                }
                promise_path = "K.factors[1]"
            else:
                queries = {"logdet": (stx.logdet, lambda a: np.linalg.slogdet(a)[1])}
                promise_path = "K"
            description = f"positive_definite leaf made indefinite at diagonal entry {row}"
        else:
            rhs = generator.draw(n, *columns)
            if kind == "triangular":
                valid = np.tril(valid, -1) + np.diag(1 + np.abs(valid).sum(axis=1))
                build = stx.triangular
            else:
                valid = 1 + np.abs(valid.diagonal())
                build = stx.diag
            broken = valid.copy()
            broken[(row, row) if kind == "triangular" else row] = 0
            queries = {
                "solve": (lambda a: stx.solve(a, rhs), lambda a: np.linalg.solve(a, rhs)),
                "diagonal of inverse": (
                    lambda a: stx.diagonal(stx.inv(a)),
                    lambda a: np.diag(np.linalg.inv(a)),
                ),
            }
            description = f"{kind} pivot {row} set to zero"
        dense = np.diag if kind == "diagonal" else np.asarray

    original = build(valid)
    for name, (ask, expected) in queries.items():
        query = ask(original)
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        if kind == "positive_definite":
            assert (promise_path, stx.positive_definite) in plan.verified, where
        answer = plan.results(query)
        assert answer.ok, (where, name)
        np.testing.assert_allclose(answer.value, expected(dense(valid)), err_msg=where)
    source = (
        "import jax\nimport structax as stx\nfrom structures import corrupted_sample\n"
        "jax.config.update('jax_enable_x64', True)\n"
        f"sample, _ = corrupted_sample({seed})\n"
        "K = sample.operator"
    )
    return Sample(build(broken), dense(broken), queries, seed, source), description
