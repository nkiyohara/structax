"""Public query contracts agree across structured operators and tensor notation."""

from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context
from os import cpu_count
from site import addsitedir

import numpy as np
import pytest

import structax as stx
from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace


@pytest.fixture(scope="module", autouse=True)
def numpy_backend():
    with stx.use_backend("numpy"):
        yield


@cache
def _representations(family, promised=False):
    a = np.array([[2.0, 0.2], [0.2, 3.0]])
    b = np.array([[1.5, -0.1], [-0.1, 2.0]])
    d = np.array([2.0, 3.0])
    u = np.array([[0.4], [-0.3]])
    wrap = stx.dense

    def kron(x, y):
        # A promise on the entire sum cannot certify its matrix pencil.
        props = (stx.positive_definite,) if promised and family == "pencil" else ()
        left, right = wrap(x, *props), wrap(y, *props)

        def raw(a):
            if not props:
                return a
            axis = TensorSpace((Axis(len(a)),))
            return TensorNetwork.from_array(
                a,
                *props,
                signature=Signature(inputs=axis, outputs=axis),
            )

        return (
            stx.kron(left, right),
            stx.einsum("ij,kl->ik|jl", left, right),
            stx.einsum("ij,kl->ik|jl", raw(x), raw(y)),
        )

    diagonal = stx.diag(d)
    diagonals = (diagonal, stx.einsum("ij->i|j", diagonal), stx.einsum("i->i|i", d))
    if family == "diagonal of a matrix":
        # All three layouts store the square input, so their default formation budgets agree.
        return np.diag(np.diag(a)), (
            stx.tensor_ops.multiply(stx.identity(len(a)), wrap(a)),
            stx.einsum("ii->i|i", wrap(a)),
            stx.einsum("ii->i|i", a),
        )
    if family == "diag":
        return np.diag(d), diagonals
    if family == "kron":
        return np.kron(a, b), kron(a, b)
    if family == "pencil":
        c, e = b, a
        return np.kron(a, b) + np.kron(c, e), tuple(
            x + y for x, y in zip(kron(a, b), kron(c, e), strict=True)
        )
    if family == "diag + low_rank":
        terms = (
            stx.low_rank(u),
            stx.einsum("ir,jr->i|j", wrap(u), wrap(u)),
            stx.einsum("ir,jr->i|j", u, u),
        )
        matrix = np.diag(d) + u @ u.T
    else:
        terms = (wrap(a), stx.einsum("ij->i|j", wrap(a)), stx.einsum("ij->i|j", a))
        matrix = np.diag(d) + a
    return matrix, tuple(diagonal + term for term in terms)


def _options(error, operator):
    """Compare remedies on the same matrix, independent of its storage path."""
    paths = {}
    for i, term in enumerate(getattr(operator, "terms", ())):
        if hasattr(term, "nodes"):
            for j, node in enumerate(term.nodes):
                if len(node.ports) != 2:
                    continue
                # The free row port identifies the Kronecker factor even after
                # canonicalization reorders nodes.
                row = node.ports[0]
                if row in term.output_ports:
                    factor = term.output_ports.index(row)
                    path = f"K.terms[{i}].nodes[{j}].value"
                    source = path if hasattr(node.value, "properties") else f"stx.dense({path})"
                    paths[source] = f"K.terms[{i}].factors[{factor}]"

    def normalize(text):
        for path, name in paths.items():
            text = text.replace(path, name)
        return text

    return frozenset(normalize(option) for option in error.options)


@cache
def _outcome(family, promised, query, variant):
    with stx.use_backend("numpy"):
        matrix, operators = _representations(family, promised)
        operator = operators[variant]
        if promised:
            operator = stx.assume(operator, stx.positive_definite)
        rhs = np.arange(1.0, len(matrix) + 1)
        args = (rhs,) if query in {"apply", "solve"} else ()
        question = getattr(stx.linalg if query in stx.linalg.__all__ else stx, query)(
            operator, *args
        )
        try:
            result = stx.results(question)
        except stx.PlanningError as error:
            return "refused", _options(error, operator)

    expected = {
        "apply": lambda: matrix @ rhs,
        "solve": lambda: np.linalg.solve(matrix, rhs),
        "logdet": lambda: np.linalg.slogdet(matrix)[1],
        "trace": lambda: np.trace(matrix),
        "diagonal": lambda: np.diag(matrix),
        "dense_entries": lambda: matrix,
        "sqrt_factor": lambda: matrix,
    }[query]()
    assert result.status_name == "OK"
    value = result.value @ result.value.T if query == "sqrt_factor" else result.value
    np.testing.assert_allclose(value, expected, atol=1e-12)
    return "answered", result.status_name


@pytest.fixture(scope="module")
def outcome(request):
    """Plan each selected layout once and let xdist own parallelism when it is active."""
    if hasattr(request.config, "workerinput"):
        yield _outcome
        return
    cases = {}
    for item in request.session.items:
        if item.obj is test_representation_invariance:
            case = item.callspec.params
            for variant in (0, case["variant"]):
                cases[case["family"], case["promised"], case["query"], variant] = None
    if len(cases) < 12:
        yield _outcome
        return

    # A refusal checks every suggested remedy with a complete plan. These
    # independent NumPy plans can run concurrently even in a standalone run.
    with ProcessPoolExecutor(
        max_workers=min(cpu_count() or 1, 12),
        mp_context=get_context("spawn"),
        initializer=addsitedir,
        initargs=(str(request.config.rootpath),),
    ) as pool:
        order = sorted(cases, key=lambda c: (c[0] != "pencil", c[2] not in {"solve", "logdet"}))
        futures = {case: pool.submit(_outcome, *case) for case in order}
        yield lambda *case: futures[case].result()


@pytest.mark.parametrize(
    "family", ["pencil", "kron", "diag + low_rank", "diag", "diagonal of a matrix", "dense + diag"]
)
@pytest.mark.parametrize("promised", [False, True], ids=["plain", "positive_definite"])
@pytest.mark.parametrize(
    "query", ["solve", "logdet", "trace", "diagonal", "sqrt_factor", "dense_entries", "apply"]
)
@pytest.mark.parametrize("variant", [1, 2], ids=["matrix_operands", "raw_arrays"])
def test_representation_invariance(family, promised, query, variant, outcome):
    reference = outcome(family, promised, query, 0)
    assert outcome(family, promised, query, variant) == reference
    if family == "pencil" and query == "solve":
        assert reference[0] == ("answered" if promised else "refused")


def test_weighted_woodbury_and_batched_kronecker_sum():
    d = np.linspace(2.0, 3.0, 6)
    u, v = np.random.default_rng(804).normal(size=(2, 6, 2)) * 0.1
    s = np.array([1.5, -0.25])
    update = stx.einsum("ir,r,jr->i|j", u, s, v)
    query = stx.solve(stx.diag(d) + update, d)
    plan = stx.plan(query)
    result = plan.results(query)
    assert result.ok and any(rule.name == "woodbury" for rule in plan.rules_used)
    np.testing.assert_allclose(result.value, np.linalg.solve(np.diag(d) + (u * s) @ v.T, d))

    a, b = np.arange(8.0).reshape(2, 2, 2), np.linspace(-2.0, 2.0, 8).reshape(2, 2, 2)
    network = stx.einsum("eij,ekl->ik|jl", a, b)
    first, second = (stx.kron(stx.dense(x), stx.dense(y)) for x, y in zip(a, b, strict=True))
    structured = first + second
    expected = sum(np.kron(x, y) for x, y in zip(a, b, strict=True))
    for op in (network, structured):
        result = stx.results(stx.linalg.dense_entries(op))
        assert result.ok
        np.testing.assert_allclose(result.value, expected, atol=1e-12)


def test_promises_and_failed_status_are_visible_across_representations():
    a = np.array([[3.0, 0.25], [0.25, 2.0]])
    symmetry = ("K", stx.hermitian)
    pd = ("K", stx.positive_definite)
    for op, verified, relied_on in (
        (stx.dense(a), (symmetry, pd), ()),
        (stx.einsum("ij->i|j", stx.dense(a)), (pd,), (symmetry,)),
        (stx.einsum("ij->i|j", a), (pd,), (symmetry,)),
    ):
        op = stx.assume(op, stx.positive_definite)
        query = stx.solve(op, np.ones(2))
        plan = stx.plan(query)
        assert plan.relied_on == relied_on
        assert plan.verified == verified
        for path, prop in plan.verified + plan.relied_on:
            assert f"{path} {prop.name}" in plan.explain()
    bad = np.array([2.0, -1.0])
    for op in (stx.diag(bad), stx.einsum("i->i|i", bad)):
        result = stx.results(stx.logdet(stx.assume(op, stx.positive_definite)))
        assert result.status_name == "VIOLATED" and np.isnan(result.value)
