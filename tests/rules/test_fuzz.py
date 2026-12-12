"""Randomized structural tests: every plan either answers correctly or refuses with a
reason, and the same holds for its derivatives.

`STRUCTAX_FUZZ=N` runs N seeds instead of the default; a failure prints the seed and the
expression as code, so it can be turned into an ordinary test.
"""

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.cases import representative_cases
from support.structures import (
    corrupted_sample,
    deep_sample,
    random_sample,
    structured_sample,
    wide_sum,
)

import structax as stx
from structax.checks import tolerance
from structax.fields import array_leaves
from structax.operators import Sum, operators_in
from structax.planner import report
from structax.planner.assemble import assemble
from structax.planner.extract import extract
from structax.planner.search import search
from structax.planner.structure import bind_inputs, separate_inputs
from structax.rules.forms import congruent_product, positive_literal_weights

SEEDS = range(int(os.environ.get("STRUCTAX_FUZZ", 40)))

REFUSALS = (stx.PlanningError, stx.Unsupported, stx.SearchBudgetExceeded)


def answer_or_refusal(query, **options):
    """The answer, or None for a refusal that states a reason. Any other exception fails."""
    try:
        return stx.results(query, **options)
    except REFUSALS as refusal:
        assert str(refusal).strip(), "a refusal must say why"
        return None


@pytest.mark.slow
@pytest.mark.parametrize(
    "seed", [seed if seed < 6 else pytest.param(seed, marks=pytest.mark.slow) for seed in SEEDS]
)
def test_every_answer_is_right_or_refused(seed):
    sample = random_sample(seed, complex_=seed % 4 == 3)
    _compare_answers(sample, stx.Limits())


@pytest.mark.slow
@pytest.mark.parametrize(
    "seed", [seed if seed < 6 else pytest.param(seed, marks=pytest.mark.slow) for seed in SEEDS]
)
def test_structured_queries_match_dense_references(seed):
    sample = structured_sample(seed)
    _compare_answers(sample, stx.Limits(max_dense_entries=sample.dense.size), require_ok=True)


def _compare_answers(sample, limits, *, require_ok=False):
    for name, (ask, expected) in sample.queries.items():
        try:
            query = ask(sample.operator)
            if require_ok:
                answer = stx.results(query, limits=limits)
            else:
                answer = answer_or_refusal(query, limits=limits)
        except Exception as error:
            error.add_note(f"{name}, {limits}, {sample.describe()}")
            raise
        if answer is None:
            continue
        if require_ok:
            assert answer.ok, (name, answer.status, sample.describe())
        value = np.asarray(answer.value)
        if answer.ok:
            reference = np.asarray(expected(sample.dense))
            assert value.shape == reference.shape, f"{name} of {sample.describe()}"
            if name == "eigvals" and np.iscomplexobj(value):
                value = np.sort(value)
            assert np.allclose(value, reference, rtol=1e-6, atol=1e-8), (
                f"{name} of {sample.describe()}"
            )
            if require_ok and name == "solve":
                rhs = np.asarray(query.vector)
                residual = np.linalg.norm(sample.dense @ value - rhs, axis=0)
                scale = np.linalg.norm(sample.dense, 2) * np.linalg.norm(value, axis=0)
                limit = tolerance(len(value), value.dtype)
                assert np.all(residual <= limit * (scale + np.linalg.norm(rhs, axis=0)))
                error = np.asarray(answer.diagnostics.backward_error)
                assert np.all((error >= 0) & (error <= limit))
        else:
            assert np.isnan(value).all(), (
                f"a value that is not OK must be NaN: {name} of {sample.describe()}"
            )


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS[:40])
def test_the_same_structure_gives_the_same_plan(seed):
    sample = random_sample(seed)
    rebuilt = random_sample(seed)
    for name, (ask, _) in sample.queries.items():
        try:
            first = stx.plan(ask(sample.operator))
        except REFUSALS:
            continue
        structure, _ = separate_inputs(ask(rebuilt.operator))
        graph = search(structure, first.rules, first.limits, verify_residuals=True)
        assert report.explain(assemble(graph, extract(graph))) == first.explain(), name


def _reports():
    for sample in (
        random_sample(1),
        random_sample(7, complex_=True),
        random_sample(18),
        wide_sum(0, 2),
    ):
        names = ("solve", "logdet") if sample.seed == 0 else ("apply", "trace")
        plan = stx.plan([sample.queries[name][0](sample.operator) for name in names])
        print(plan.explain(), plan.cost(), sep="\n")


@pytest.mark.slow
def test_hash_seed_preserves_plan_and_cost():
    reports = [
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                f"import runpy; runpy.run_path({str(Path(__file__))!r})['_reports']()",
            ],
            env={
                **os.environ,
                "PYTHONHASHSEED": seed,
                "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent), *sys.path]),
            },
            text=True,
        )
        for seed in ("13", "211")
    ]
    assert reports[0] == reports[1]


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS[:40])
def test_forward_and_reverse_mode_are_transposes(seed):
    """For a direction E of the arrays and a cotangent ȳ, Re⟨ȳ, J E⟩ = Re⟨Jᴴ ȳ, E⟩,
    or both modes refuse."""
    sample = random_sample(seed, complex_=seed % 4 == 3)
    rng = np.random.default_rng([seed, 37])
    eligible = {}
    for name, (ask, _) in sample.queries.items():
        query = ask(sample.operator)
        if any(a.dtype.kind in "fc" for a in array_leaves(query)):
            eligible[name] = query
    name = rng.choice(tuple(eligible))
    query = eligible[name]
    structure, slots = separate_inputs(query)
    floating = [i for i, slot in enumerate(slots) if slot.dtype.kind in "fc"]
    points = tuple(jnp.asarray(slots[i]) for i in floating)

    def draw(value):
        z = rng.normal(size=value.shape)
        if np.iscomplexobj(value):
            z = z + 1j * rng.normal(size=value.shape)
        return jnp.asarray(z, value.dtype)

    def value(*inputs):
        values = list(slots)
        for i, x in zip(floating, inputs, strict=True):
            values[i] = x
        return stx.compute(bind_inputs(structure, values))

    directions = tuple(map(draw, points))
    where = f"{name} of {sample.describe()}"
    try:
        answer = stx.results(query)
    except REFUSALS as err:
        assert str(err).strip(), where
        return
    bars = jax.tree.map(draw, answer.value)

    def pair(left, right):
        return sum(jax.tree.leaves(jax.tree.map(jnp.vdot, left, right))).real

    def forward():
        _, tangent = jax.jvp(value, points, directions)
        return pair(bars, tangent)

    def reverse():
        _, pullback = jax.vjp(value, *points)
        input_bars = jax.tree.map(jnp.conj, pullback(jax.tree.map(jnp.conj, bars)))
        return pair(input_bars, directions)

    results = []
    for mode in (forward, reverse):
        try:
            results.append(float(mode()))
        except REFUSALS as err:
            assert str(err).strip(), where
            results.append(str(err))
    if any(isinstance(v, str) for v in results):
        assert all(isinstance(v, str) for v in results), (results, where)
        return
    if np.isnan(results).all():
        if not answer.ok:
            return
        if name == "eigvals":
            spectrum = np.linalg.eigvalsh(sample.dense)
            gap = tolerance(len(spectrum), spectrum.dtype) * np.max(np.abs(spectrum))
            if np.any(np.diff(spectrum) <= gap):
                return
    assert np.isfinite(results).all(), (results, where)
    np.testing.assert_allclose(*results, rtol=1e-6, atol=1e-8, err_msg=where)


@pytest.mark.slow
def test_most_samples_plan():
    """A fuzzer that is mostly refused tests little: at least three quarters of the
    queries asked must plan."""
    cases = ((random_sample(seed, complex_=seed % 4 == 3), stx.Limits()) for seed in SEEDS)
    passed, total = _plan_counts("default", cases)
    assert 4 * passed >= 3 * total

    checked = Counter()
    for stratum, seeds in (("structural", SEEDS), ("deep", SEEDS[:12])):
        for seed in seeds:
            sample, limits = _case(stratum, seed)
            checked.update(_sampled_compositions(sample, limits))
    assert checked["congruence"] and checked["sum"], checked


def _sampled_compositions(sample, limits):
    key = jax.random.key(sample.seed)
    for covariance in dict.fromkeys(operators_in(sample.operator)):
        if isinstance(covariance, Sum) and positive_literal_weights(covariance):
            kind, parts = "sum", covariance.terms
        elif (congruence := congruent_product(covariance)) is not None:
            kind, parts = "congruence", (congruence[1],)
        else:
            continue
        if any(part.shape[0] != part.shape[1] for part in parts):
            continue
        for part in parts:
            draw = answer_or_refusal(stx.sample(part, key), limits=limits)
            if draw is None or not draw.ok:
                break
        else:
            draw = stx.results(stx.sample(covariance, key), limits=limits)
            assert draw.ok, (sample.describe(), covariance, draw.status)
            yield kind


def _plan_counts(stratum, cases):
    refusals = Counter()
    total = formed = 0
    for sample, limits in cases:
        for ask, _ in sample.queries.values():
            total += 1
            try:
                plan = stx.plan(ask(sample.operator), limits=limits)
            except REFUSALS as err:
                reasons = err.missing if isinstance(err, stx.PlanningError) else (str(err),)
                assert reasons, sample.describe()
                refusals[reasons[0]] += 1
            else:
                formed += any(
                    c.rule and c.rule.name == "materialize_dense" for c in plan._choice.values()
                )
    passed = total - sum(refusals.values())
    print(
        f"{stratum}: {passed}/{total} queries planned, {formed} used materialize_dense.",
        refusals.most_common(),
    )
    if stratum == "structural":
        assert formed == 0
    return passed, total


def _case(stratum, seed):
    if stratum == "structural":
        return random_sample(seed, complex_=seed % 4 == 3), stx.Limits(max_dense_entries=0)
    sample = deep_sample(seed, complex_=(seed // 2) % 3 == 0)
    entries = max((a.size for a in array_leaves(sample.operator)), default=0)
    return sample, stx.Limits(max_dense_entries=entries)


@pytest.mark.slow
@pytest.mark.parametrize("stratum", ["structural", "deep"])
def test_structural_plan_coverage(stratum):
    seeds = SEEDS if stratum == "structural" else SEEDS[:12]
    passed, total = _plan_counts(stratum, (_case(stratum, seed) for seed in seeds))
    # Deep compositions include unsupported subproblems. Keep the default
    # three-quarter coverage floor there and require 90% for shallow trees.
    minimum = 0.90 if stratum == "structural" else 0.75
    assert total and passed >= minimum * total, (stratum, passed, total)


@pytest.mark.slow
@pytest.mark.parametrize("stratum", ["structural", "deep"])
@pytest.mark.parametrize("seed", SEEDS[:12])
def test_structural_answers(stratum, seed):
    _compare_answers(*_case(stratum, seed))


@pytest.mark.slow
@pytest.mark.parametrize("terms", [2, 3, 4, 5, 6])
def test_planning_scales_with_the_number_of_terms(terms):
    """A sum of up to six Kronecker products plans, or refuses with a reason, within
    the default search budget, never by exceeding it."""
    sample = wide_sum(terms, terms)
    for _, (ask, _) in sample.queries.items():
        try:
            stx.plan(ask(sample.operator))
        except stx.SearchBudgetExceeded:
            raise
        except (stx.PlanningError, stx.Unsupported) as err:
            assert str(err).strip(), sample.describe()


@pytest.mark.slow
@pytest.mark.parametrize("seed", SEEDS[:40])
def test_a_broken_requirement_is_never_ok(seed):
    """Corrupt one input so that a requirement the plan checks is false: the answer is
    not OK, and its value is NaN (zero for an exact integer value)."""
    sample, corruption = corrupted_sample(seed)
    for name, (ask, _) in sample.queries.items():
        query = ask(sample.operator)
        where = (
            f"{corruption}\n{sample.describe()}\nq = sample.queries[{name!r}][0](K)\n"
            "stx.compute(q, limits=stx.Limits(max_dense_entries=0))"
        )
        plan = stx.plan(query, limits=stx.Limits(max_dense_entries=0))
        answer = plan.results(query)
        value = np.asarray(answer.value)
        assert np.all(np.asarray(answer.status) != stx.Status.OK), where
        assert value.dtype == plan._program.results[0].value.dtype, where
        if value.dtype.kind in "biu":
            assert np.all(value == 0), where
        else:
            assert np.isnan(value).all(), where


@pytest.mark.parametrize(
    *representative_cases(
        (
            "seed",
            [seed if seed < 6 else pytest.param(seed, marks=pytest.mark.slow) for seed in SEEDS],
        )
    )
)
def test_every_answer_is_right_or_refused_smoke(seed):
    test_every_answer_is_right_or_refused(seed)


@pytest.mark.parametrize(
    *representative_cases(
        (
            "seed",
            [seed if seed < 6 else pytest.param(seed, marks=pytest.mark.slow) for seed in SEEDS],
        )
    )
)
def test_structured_queries_match_dense_references_smoke(seed):
    test_structured_queries_match_dense_references(seed)
