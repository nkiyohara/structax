"""Operator equality, property provenance and integration with query goals."""

import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace
from structax.calculus import facts
from structax.egraph import EGraph, OperatorEGraph, saturate_operators
from structax.egraph.operator_egraph import collect_literal_sum
from structax.families.lti_state_space import LTIStateSpace
from structax.generic.catalog import core_rules
from structax.ir import Value, ask, guard, verify_promise
from structax.operators import (
    Dense,
    Diagonal,
    Inverse,
    Kronecker,
    MappedDirectSum,
    Product,
    Pseudoinverse,
    Sum,
    Zero,
)
from structax.operators.expressions import ActionVariation, FixedExpression, FunctionVariation
from structax.planner.goals import answer_call
from structax.properties import Property
from structax.queries import DenseEntries, TensorEntries
from structax.rules import Rules, equivalence, fact, factorization, infer, reduction, rewrite
from structax.rules import (
    forms as factored_forms,
)
from structax.rules.core import RewriteStep


@rewrite()
def diagonal_as_dense(a: Diagonal):
    yield stx.dense(kernels.diag(a.values))


def test_operator_union_merges_properties_and_records_rewrite():
    values = np.array([2.0, 3.0], dtype=np.float32)
    source = stx.diag(values, stx.invertible)
    entries = np.diag(values)
    result = stx.dense(entries, stx.hermitian)
    graph = OperatorEGraph(rules=stx.api.default_rules)
    i, j = graph.add(source), graph.add(result)

    assert graph.add(stx.dense(entries, stx.hermitian)) == j
    assert graph.find(graph.add(stx.dense(entries.copy(), stx.hermitian))) != graph.find(j)
    assert graph.find(i) != graph.find(j)

    step = RewriteStep(diagonal_as_dense, None, None, source, result)
    graph.union(i, j, step=step)
    graph.rebuild()

    assert graph.find(i) == graph.find(j)
    assert set(graph[i].members) == {source, result}
    assert {stx.invertible, stx.hermitian, stx.properties.normal, stx.symmetric} <= graph[
        i
    ].properties
    assert graph[i].steps[source] == ()
    assert graph[i].steps[result] == (step,)
    assert graph[i].steps[result][0].source is source
    assert graph[i].steps[result][0].result is result


@pytest.mark.parametrize("network", [False, True], ids=["product", "network"])
def test_union_repairs_congruence_through_operator_parents(network):
    diagonal = stx.diag(np.array([2.0, 3.0]))
    dense = stx.dense(np.diag(diagonal.values))
    multiplier = stx.dense(np.array([[1.0, 2.0], [3.0, 4.0]]))
    if network:
        child = TensorNetwork.from_array
        left = child(diagonal) @ child(multiplier)
        right = child(dense) @ child(multiplier)
    else:
        left, right = diagonal @ multiplier, dense @ multiplier

    graph = OperatorEGraph(rules=stx.api.default_rules)
    i, j = graph.add(left), graph.add(right)
    assert graph.find(i) != graph.find(j)
    step = RewriteStep(diagonal_as_dense, None, None, diagonal, dense)
    graph.union(graph.add(diagonal), graph.add(dense), step=step)
    graph.rebuild()

    assert graph.find(i) == graph.find(j)
    assert set(graph[i].members) == {left, right}
    assert dict(graph.equivalents(left))[right] == (step,)
    (reverse,) = dict(graph.equivalents(right))[left]
    assert reverse.rule is diagonal_as_dense
    assert reverse.source is dense
    assert reverse.result is diagonal
    assert reverse.premise_subject is diagonal


def test_inference_preserves_leaf_premises_for_derived_facts():
    leaf = stx.dense(np.eye(2), stx.positive_semidefinite)
    identity = stx.identity(2, dtype=leaf.dtype)
    total = leaf + identity
    provenance = {}

    assert stx.positive_definite in infer(total, stx.api.default_rules, provenance=provenance)
    rule, premises = provenance[total, stx.positive_definite]
    assert rule is facts.positive_definite_sum
    assert set(premises) == {
        (leaf, stx.positive_semidefinite),
        (identity, stx.positive_semidefinite),
        (identity, stx.positive_definite),
    }
    assert (leaf, stx.positive_semidefinite) not in provenance


@pytest.mark.parametrize(
    ("promise", "inferred", "rule"),
    [
        (stx.symmetric, stx.hermitian, facts.real_symmetric_is_hermitian),
        (stx.hermitian, stx.symmetric, facts.real_hermitian_is_symmetric),
    ],
)
def test_inference_translates_real_symmetry_and_hermitian_promises(promise, inferred, rule):
    matrix = stx.dense(np.eye(2), promise)
    provenance = {}

    assert inferred in infer(matrix, stx.api.default_rules, provenance=provenance)
    assert provenance[matrix, inferred] == (rule, ((matrix, promise),))

    complex_matrix = stx.dense(np.eye(2, dtype=np.complex128), promise)
    assert inferred not in infer(complex_matrix, stx.api.default_rules)


@pytest.mark.parametrize(
    ("outputs", "inputs"),
    [
        ((), ()),
        ((4,), ()),
        ((3,), (2,)),
        ((2, 3), (4,)),
        ((2, 0), (4,)),
        ((2,), (0, 4)),
    ],
)
def test_contract_output_spec_preserves_boundary_axes(outputs, inputs):
    signature = Signature(
        outputs=TensorSpace(tuple(Axis(n) for n in outputs)),
        inputs=TensorSpace(tuple(Axis(n) for n in inputs)),
    )
    entries = np.zeros(outputs + inputs, dtype=np.float32)
    network = TensorNetwork.from_array(entries, signature=signature)

    assert TensorEntries(operator=network).output_spec(frozenset()) == (
        entries.shape,
        entries.dtype,
    )


def test_plan_keeps_rewrite_path_and_exact_candidate_promises():
    @equivalence(
        statement="A weighted equality wire represents a diagonal matrix.",
        proof="Test rule.",
        when=stx.symmetric,
    )
    def expose_diagonal(a: TensorNetwork):
        yield stx.diag(a.wires[0].weight, *a.properties)

    @reduction(TensorEntries, when=(stx.positive_definite, stx.hermitian))
    def contract_diagonal(a: Diagonal):
        positive = verify_promise(stx.positive_definite, a, kernels.all(a.values > 0))
        return guard(kernels.diag(a.values), positive)

    network = stx.assume(
        TensorNetwork.from_diagonal(np.array([2.0, 3.0])),
        stx.positive_definite,
        stx.symmetric,
    )
    rules = Rules((expose_diagonal, contract_diagonal))
    with stx.use_backend("numpy"):
        plan = stx.plan(network, rules=rules, verify_residuals=False)
        np.testing.assert_array_equal(plan(network), np.diag([2.0, 3.0]))
    (step,) = plan.rewrite_steps
    assert plan.rules_used == (expose_diagonal, contract_diagonal)
    assert step.rule is expose_diagonal
    assert isinstance(step.source, TensorNetwork) and isinstance(step.result, Diagonal)
    assert step.result.properties == step.source.properties == network.properties
    assert plan.verified == (("K", stx.positive_definite),)
    assert set(plan.relied_on) == {("K", stx.symmetric), ("K", stx.hermitian)}


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_network_diagonal_facts_respect_the_scalar_field(dtype):
    diagonal = TensorNetwork.from_diagonal(np.array([2, 3], dtype=dtype))
    properties = infer(diagonal, stx.api.default_rules)
    assert {stx.symmetric, stx.properties.normal} <= properties
    assert (stx.hermitian in properties) == (dtype is np.float32)
    assert stx.positive_definite not in properties

    promised = stx.assume(diagonal, stx.properties.positive_diagonal)
    assert stx.positive_definite in infer(promised, stx.api.default_rules)


def test_network_permutation_requires_bijective_wiring():
    wire = TensorNetwork.from_wire(Axis(2))
    identity = wire.tensor_product(wire)
    swapped = identity.transpose((0, 1, 3, 2))
    assert {stx.properties.unitary, stx.positive_definite} <= infer(identity, stx.api.default_rules)
    assert stx.properties.unitary in infer(swapped, stx.api.default_rules)
    assert stx.positive_definite not in infer(swapped, stx.api.default_rules)

    repeated_wire = TensorNetwork.from_wire(Axis(2), outputs=2, inputs=2)
    assert repeated_wire.shape == swapped.shape
    assert stx.properties.unitary not in infer(repeated_wire, stx.api.default_rules)


def test_network_kronecker_positive_definiteness_requires_matched_component_order():
    a, b = (
        TensorNetwork.from_array(stx.dense(np.diag(values), stx.positive_definite))
        for values in (np.array([2.0, 3.0]), np.array([4.0, 7.0]))
    )
    product = a.tensor_product(b)
    props = infer(product, stx.api.default_rules)
    assert {stx.positive_definite, stx.hermitian, stx.invertible} <= props

    swapped = product.transpose((0, 1, 3, 2))
    props = infer(swapped, stx.api.default_rules)
    assert stx.invertible in props
    assert not props.intersection({stx.positive_definite, stx.hermitian})


def test_complex_network_congruences_distinguish_transpose_and_adjoint():
    flank = TensorNetwork.from_array(
        stx.dense(np.array([[1, 1j], [1j, 2], [1, 1j]], dtype=np.complex64))
    )
    hermitian = TensorNetwork.from_array(
        stx.dense(np.array([[3, 1j], [-1j, 4]]), stx.positive_definite)
    )
    symmetric = TensorNetwork.from_array(stx.dense(np.array([[3, 1j], [1j, 4]]), stx.symmetric))
    ah = flank @ hermitian @ flank.H
    at = flank @ symmetric @ flank.T

    assert {stx.hermitian, stx.positive_semidefinite} <= infer(ah, stx.api.default_rules)
    assert stx.positive_definite not in infer(ah, stx.api.default_rules)
    assert stx.symmetric in infer(at, stx.api.default_rules)
    assert stx.hermitian not in infer(flank @ hermitian @ flank.T, stx.api.default_rules)
    assert stx.symmetric not in infer(flank @ symmetric @ flank.H, stx.api.default_rules)


@equivalence(
    statement="A weighted equality wire is represented by its stored diagonal.",
    proof="Test rule.",
)
def diagonal_network_as_operator(a: TensorNetwork):
    yield stx.diag(a.wires[0].weight)


def test_reduction_can_rely_on_a_property_of_a_different_equivalent():
    @equivalence(
        statement="A diagonal with strictly positive entries is invertible.",
        proof="Test rule.",
        when=stx.properties.positive_diagonal,
    )
    def invertible_diagonal(a: TensorNetwork):
        yield stx.diag(a.wires[0].weight, stx.invertible)

    @reduction(TensorEntries, when=stx.invertible, where=lambda a: not a.properties)
    def contract_diagonal(a: Diagonal):
        return kernels.diag(a.values)

    network = stx.assume(
        TensorNetwork.from_diagonal(np.array([2.0, 3.0])), stx.properties.positive_diagonal
    )
    rules = Rules((diagonal_network_as_operator, invertible_diagonal, contract_diagonal))
    with stx.use_backend("numpy"):
        plan = stx.plan(network, rules=rules, verify_residuals=False)
        np.testing.assert_array_equal(plan(network), np.diag([2.0, 3.0]))
    graph = saturate_operators(network, rules, stx.Limits(), backend="numpy")
    witness = graph.property_source(network, stx.invertible)
    (step,) = plan.rewrite_steps
    assert step.rule is diagonal_network_as_operator
    assert stx.invertible not in infer(step.source, rules)
    assert stx.invertible not in infer(step.result, rules)
    assert isinstance(witness, Diagonal) and stx.invertible in witness.properties
    candidate = next(c for c in plan._choice.values() if c.rule is contract_diagonal)
    assert {(type(subject.read()), prop) for subject, prop in candidate.relied_on} == {
        (TensorNetwork, stx.properties.positive_diagonal),
        (Diagonal, stx.invertible),
    }
    assert plan.relied_on == (("K", stx.properties.positive_diagonal),)


def test_equivalent_operator_supplies_factorization_for_form_goal():
    @factorization(factored_forms.dense)
    def materialize_diagonal(a: Diagonal):
        return stx.dense(kernels.diag(a.values))

    @reduction(
        TensorEntries, forms=lambda a: (factored_forms.FormRequest(a, factored_forms.dense),)
    )
    def contract_from_dense(a: TensorNetwork, forms):
        (stored,) = forms
        return stored.matrix

    network = TensorNetwork.from_diagonal(np.array([2.0, 3.0]))
    rules = Rules((diagonal_network_as_operator, materialize_diagonal, contract_from_dense))
    with stx.use_backend("numpy"):
        plan = stx.plan(network, rules=rules, limits=stx.Limits(max_dense_entries=4))
        np.testing.assert_array_equal(plan(network), np.diag([2.0, 3.0]))
    assert set(plan.rules_used) == {
        diagonal_network_as_operator,
        materialize_diagonal,
        contract_from_dense,
    }
    (step,) = plan.rewrite_steps
    assert step.rule is diagonal_network_as_operator
    assert isinstance(step.source, TensorNetwork) and isinstance(step.result, Diagonal)


def test_saturation_budget_bounds_a_rule_yielding_repeated_results():
    @rewrite()
    def yield_without_progress(a: Diagonal):
        for _ in range(8):
            yield a
        pytest.fail("saturation did not stop at its search budget")

    operator = stx.diag(np.array([2, 3], dtype=np.float32))
    graph = saturate_operators(
        (operator,), Rules((yield_without_progress,)), stx.Limits(search_budget=4)
    )
    assert not graph.complete
    assert graph.equivalents(operator) == ((operator, ()),)


def test_finite_sum_congruence_uses_exact_binary_rationals():
    a = stx.dense(np.eye(2, dtype=np.complex128))
    tiny = 2.0**-100
    real = Sum((1.0, tiny, -1.0), (a, a, a))
    imaginary = Sum((1j, tiny * 1j, -1j), (a, a, a))
    large = Sum((1e200,), (a,))
    overflow = Sum((1e200, -1e200, 2), (large, large, a))
    overflowed_sum = Sum((1e308, 1e308), (a, a))
    overflowed_product = Sum((2,), (Sum((1e308,), (a,)),))
    nonfinite = Sum((float("inf"), -float("inf")), (a, a))
    graph = OperatorEGraph(core_rules)

    assert graph.add(real) == graph.add(Sum((tiny,), (a,)))
    assert graph.add(imaginary) == graph.add(Sum((tiny * 1j,), (a,)))
    assert graph.add(overflow) == graph.add(Sum((2,), (a,)))
    assert graph.add(overflowed_sum) != graph.add(overflowed_product)
    assert graph.add(nonfinite) != graph.add(Zero(a.shape, a.dtype))
    unit = Sum((1e16, 1, -1e16), (a, a, a))
    (proof,) = dict(graph.equivalents(unit))[a]
    assert (proof.rule, proof.source, proof.result) == (collect_literal_sum, unit, a)


@pytest.mark.parametrize("large", [1e16, 1e16j])
def test_public_literal_addition_retains_a_small_coefficient(large):
    with stx.use_backend("numpy"):
        diagonal = np.array([2.0, -3.0], dtype=np.complex128)
        operator = stx.diag(diagonal)
        one = 1j if isinstance(large, complex) else 1.0
        partial = large * operator + one * operator
        assert isinstance(partial, Sum) and partial.weights == (large, one)
        rhs = np.array([0.5, 2.0])
        result = stx.compute(stx.apply(partial - large * operator, rhs))
        np.testing.assert_array_equal(result, one * diagonal * rhs)
        overflow = 1e308 * operator + 1e308 * operator
        assert overflow.weights == (1e308, 1e308)


@pytest.mark.parametrize("inverse", [stx.inv, lambda a: stx.pinv(a, rank=2)])
def test_collection_preserves_inverse_domain_checks(inverse):
    with stx.use_backend("numpy"):
        a = inverse(stx.diag(np.array([0.0, 2.0])))
        difference = Sum((1, -1), (a, a))
        graph = saturate_operators(difference, stx.api.default_rules, stx.Limits())
        assert graph.add(difference) != graph.add(Zero(a.shape, a.dtype))
        assert not any(isinstance(op, Zero) for op, _ in graph.equivalents(difference))


def test_sum_cancellation_retains_the_child_equality_in_both_directions():
    a = stx.diag(np.array([2.0, 3.0]))
    b = stx.dense(np.diag(a.values))
    difference = Sum((1, -1), (a, b))
    graph = OperatorEGraph(core_rules)
    graph.add(difference)
    child_step = RewriteStep(diagonal_as_dense, None, None, a, b)
    graph.union(graph.add(a), graph.add(b), child_step)

    ((zero, path),) = (
        (op, path) for op, path in graph.equivalents(difference) if isinstance(op, Zero)
    )
    proof, collection = path
    assert proof == child_step.reverse()
    assert (proof.source, proof.result) == (b, a)
    assert collection.rule is collect_literal_sum
    assert dict(graph.equivalents(zero))[difference] == (collection.reverse(), child_step)


def test_lookup_saturates_late_terms_without_repeating_prior_rule_attempts():
    visited = []

    @equivalence(statement="A one-factor product is its factor.", proof="Test.")
    def unwrap(a: Product):
        visited.append(a.shape)
        yield a.factors[0]

    rules = Rules((unwrap,))
    a, b = (stx.dense(np.eye(n)) for n in (2, 3))
    first, late = Product((a,)), Product((b,))
    graph = saturate_operators(first, rules, stx.Limits())
    assert visited == [(2, 2)]
    assert dict(graph.equivalents(late))[b][0].rule is unwrap
    assert dict(graph.equivalents(first))[a][0].rule is unwrap
    assert graph.complete
    assert visited == [(2, 2), (3, 3)]


def test_expanding_rewrite_keeps_its_proof_and_remains_available_as_a_directed_step():
    @rewrite()
    def insert_identity(a: Diagonal):
        yield Product((stx.identity(a.shape[0], dtype=a.dtype), a))

    a = stx.diag(np.array([2.0, 3.0]))
    graph = saturate_operators(a, Rules((insert_identity,)), stx.Limits())
    ((expanded, proof),) = (
        (op, path) for op, path in graph.equivalents(a) if isinstance(op, Product)
    )
    assert proof[0].rule is insert_identity
    assert graph.add(expanded) == graph.add(a)
    assert graph.equivalents(a, defer_rewrites=True) == ((a, ()),)
    assert graph.handles(a, insert_identity)
    assert not graph.handles(a, insert_identity, defer_rewrites=True)


def test_plan_saturates_an_operand_created_by_a_delegated_query():
    @equivalence(statement="A one-factor product is its factor.", proof="Test.")
    def unwrap(a: Product):
        yield a.factors[0]

    @reduction(TensorEntries)
    def delegated(a: Diagonal):
        return ask(DenseEntries(operator=Product((a,))))

    @reduction(DenseEntries)
    def entries(a: Diagonal):
        return kernels.diag(a.values)

    a = stx.diag(np.array([2.0, 3.0]))
    with stx.use_backend("numpy"):
        rules = Rules((unwrap, delegated, entries))
        with pytest.raises(stx.PlanningError, match="max_dense_entries"):
            stx.plan(TensorEntries(operator=a), rules=rules, limits=stx.Limits(max_dense_entries=3))
        plan = stx.plan(TensorEntries(operator=a), rules=rules)
        np.testing.assert_array_equal(plan(TensorEntries(operator=a)), np.diag(a.values))
    (step,) = plan.rewrite_steps
    assert step.rule is unwrap


@pytest.mark.parametrize(
    ("transform", "variation"),
    [(stx.inv, ActionVariation), (stx.expm, FunctionVariation)],
)
def test_delegated_variation_has_a_reusable_goal(transform, variation):
    matrix = Value((2, 2), np.dtype("float64"))
    rhs = Value((2,), matrix.dtype)
    varied = transform(stx.dense(matrix))
    query = stx.apply(variation(FixedExpression(varied), varied), rhs)

    goal, inputs = answer_call(query, "numpy")
    repeated, repeated_inputs = answer_call(query, "numpy")

    assert inputs == repeated_inputs
    assert goal == repeated
    assert hash(goal) == hash(repeated)


def test_rules_see_independent_child_choices_in_either_slot():
    @equivalence(
        statement="Mark the product of a stored dense and diagonal factor.",
        proof="Test.",
        where=lambda a: isinstance(a.factors[0], Dense) and isinstance(a.factors[1], Diagonal),
    )
    def expose_mixed(a: Product):
        yield stx.assume(a, stx.invertible)

    left, right = (stx.dense(np.diag(values)) for values in ([2.0, 4.0], [3.0, 5.0]))
    original = Product((left, right))
    graph = saturate_operators(original, Rules((expose_mixed,)), stx.Limits())
    for child in (left, right):
        graph.union(graph.add(child), graph.add(stx.diag(np.diag(child.matrix))))
    assert any(path and path[-1].rule is expose_mixed for _, path in graph.equivalents(original))
    assert graph.complete


def test_parent_evidence_combines_promises_from_distinct_members():
    p, q, r = map(Property, ("first_premise", "second_premise", "inverse_conclusion"))

    @fact(r, when=(p, q), proof="Test.")
    def infer_from_both(a: Inverse):
        return (a.operand,)

    @equivalence(statement="Retain the first promise.", proof="Test.", when=p)
    def second_promise(a: Dense):
        yield stx.dense(a.matrix, q)

    a = stx.dense(np.eye(2), p)
    parent = Inverse(a)
    graph = saturate_operators(parent, Rules((infer_from_both, second_promise)), stx.Limits())
    assert r in graph.properties(parent)
    (step,), premises = graph.property_evidence(parent, r)
    assert step.rule is second_promise
    assert premises == ((a, p), (step.result, q))
    assert all(r not in infer(op, graph.rules) for op, _ in graph.equivalents(parent))


def test_lazy_constructor_lifting_reaches_structured_operator_fields():
    diagonal = stx.diag(np.array([2.0, 3.0]))
    dense = stx.dense(np.diag(diagonal.values))
    parent = LTIStateSpace(dense, np.ones(2), np.ones(2), 4)
    multiplier = stx.dense(np.eye(4))
    outer = Product((parent, multiplier))
    graph = OperatorEGraph(core_rules)
    root = graph.add(parent)
    graph.add(outer)
    child_step = RewriteStep(diagonal_as_dense, None, None, diagonal, dense)
    graph.union(graph.add(diagonal), graph.add(dense), child_step)
    assert graph[root].members == (parent,)

    ((lifted, (proof,)),) = (
        (op, path) for op, path in graph.equivalents(parent) if op is not parent
    )
    assert lifted.transition is diagonal
    assert lifted.b is parent.b and lifted.c is parent.c
    assert (proof.source, proof.result) == (dense, diagonal)
    (outer_lifted,) = (op for op, _ in graph.equivalents(outer) if op is not outer)
    assert outer_lifted.factors == (lifted, multiplier)


def test_mapped_lifting_rewrites_slices_and_retains_batched_storage():
    @equivalence(statement="A one-factor product is its factor.", proof="Test.")
    def unwrap(a: Product):
        assert a.shape == (2, 2)
        yield stx.assume(a.factors[0], stx.invertible)

    entries = np.broadcast_to(np.eye(2), (3, 2, 2))
    stack = MappedDirectSum(Product((Dense(entries),)), 3)
    rules = Rules((*stx.api.default_rules.of_kind("fact"), unwrap))
    graph = saturate_operators(stack, rules, stx.Limits())
    assert stx.invertible not in infer(stack, rules)
    assert stx.invertible in graph.properties(stack)
    ((lifted, (step,)),) = ((op, path) for op, path in graph.equivalents(stack) if op is not stack)
    assert isinstance(lifted.block, Dense) and lifted.block.matrix is entries
    assert lifted.shape == stack.shape == (6, 6)
    assert step.rule is unwrap and step.source.shape == (2, 2)


@pytest.mark.parametrize("constructor", [Product, Kronecker])
def test_constructor_lifting_flattens_newly_exposed_factors(constructor):
    left, middle, right = (stx.dense(np.eye(2)) for _ in range(3))
    decomposed = constructor((middle, right))
    original = stx.dense(np.eye(decomposed.shape[0]))
    parent = constructor((left, original))
    graph = OperatorEGraph(core_rules)
    graph.add(parent)
    graph.union(graph.add(original), graph.add(decomposed))
    assert any(op.factors == (left, middle, right) for op, _ in graph.equivalents(parent))


def test_pseudoinverse_lifting_preserves_the_singular_value_cutoff():
    a = stx.dense(np.eye(2))
    identity = stx.identity(2, dtype=a.dtype)
    inverse = Pseudoinverse(a, rtol=0.5)
    discarded = Pseudoinverse(a, rtol=1.5)
    graph = OperatorEGraph(core_rules)
    graph.add(inverse)
    graph.add(discarded)
    graph.union(graph.add(a), graph.add(identity))
    assert identity in dict(graph.equivalents(inverse))
    assert any(isinstance(op, Zero) for op, _ in graph.equivalents(discarded))
    # At the unit singular value the separation check must survive lifting.
    tie = stx.results(stx.pinv(identity, rtol=1.0) @ np.ones(2))
    assert tie.status == stx.Status.UNRESOLVED
    assert np.isnan(tie.value).all()


def test_sum_lifting_coalesces_only_exactly_representable_weights():
    a, b = (stx.dense(np.eye(2)) for _ in range(2))
    total = Sum((1, 2), (a, b))
    inexact = Sum((1.0, 2.0**-100), (a, b))
    graph = OperatorEGraph(core_rules)
    graph.add(total)
    graph.add(inexact)
    graph.union(graph.add(a), graph.add(b))
    assert any(op.weights == (3,) for op, _ in graph.equivalents(total))
    assert all(isinstance(op, Sum) and len(op.weights) == 2 for op, _ in graph.equivalents(inexact))


def test_constructor_budget_exhaustion_persists_through_unrelated_lookups():
    children = [stx.dense(np.eye(2)) for _ in range(4)]
    parent = Product((children[0], stx.dense(np.eye(2))))
    graph = saturate_operators(parent, Rules(()), stx.Limits(search_budget=1))
    for other in children[1:3]:
        graph.union(graph.add(children[0]), graph.add(other))

    assert len(graph.equivalents(parent)) == 2
    assert not graph.complete
    assert graph.equivalents(children[-1]) == ((children[-1], ()),)
    assert not graph.complete


def test_saturating_concrete_storage_records_conditional_steps_in_order():
    @rewrite(when=stx.properties.positive_diagonal)
    def expose_inverse_promise(a: TensorNetwork):
        yield stx.diag(a.wires[0].weight, stx.invertible)

    @rewrite(
        when=stx.invertible,
        where=lambda a: a.dtype.kind != "c" and stx.hermitian not in a.properties,
    )
    def expose_hermitian_promise(a: Diagonal):
        yield stx.assume(a, stx.hermitian)

    values = np.array([2, 3], dtype=np.float32)
    source = stx.assume(TensorNetwork.from_diagonal(values), stx.properties.positive_diagonal)
    rules = Rules((expose_inverse_promise, expose_hermitian_promise))
    for _ in range(2):
        graph = saturate_operators((source,), rules, stx.Limits())
        assert graph.complete
        ((original, ()), (middle, first_path), (result, path)) = graph.equivalents(source)
        first, second = path
        assert original is source
        assert first_path == (first,)
        assert middle.properties == {stx.invertible}
        assert result.properties == {stx.invertible, stx.hermitian}
        assert (first.rule, second.rule) == (expose_inverse_promise, expose_hermitian_promise)
        assert first.premise_subject == source
        assert second.premise_subject == middle
        assert first.result.values is values
        assert second.result.values is values


def test_standalone_saturation_skips_numerical_rewrites():
    @rewrite()
    def materialize(a: Diagonal):
        assert isinstance(a.values, Value)
        yield stx.dense(kernels.diag(a.values))

    operator = stx.diag(np.array([2, 3], dtype=np.float32))
    graph = saturate_operators((operator,), Rules((materialize,)), stx.Limits())
    assert graph.complete
    assert graph.equivalents(operator) == ((operator, ()),)


def test_tensor_node_inference_uses_array_promises_and_operator_structure():
    space = TensorSpace((Axis(2),))
    signature = Signature(outputs=space, inputs=space)
    array = TensorNetwork.from_array(
        np.eye(2, dtype=np.float32),
        stx.symmetric,
        signature=signature,
    )
    operator = TensorNetwork.from_array(stx.diag(np.array([2, 3], dtype=np.complex64)))
    (array_node,), (operator_node,) = array.nodes, operator.nodes
    provenance = {}

    assert stx.hermitian in infer(array, stx.api.default_rules, provenance=provenance)
    assert provenance[array_node, stx.hermitian] == (
        facts.real_symmetric_tensor_node,
        ((array_node, stx.symmetric),),
    )
    assert (array_node, stx.symmetric) not in provenance

    assert stx.symmetric in infer(operator, stx.api.default_rules, provenance=provenance)
    assert provenance[operator_node, stx.symmetric] == (facts.diagonal_tensor_node, ())
    assert stx.hermitian not in infer(operator_node, stx.api.default_rules)


def test_positive_identity_scale_is_positive_definite():
    identity = TensorNetwork.from_wire(Axis(2))
    positive = infer(3 * identity, stx.api.default_rules)
    assert stx.positive_definite in positive
    assert stx.properties.unitary not in positive
    assert stx.positive_semidefinite not in infer(-3 * identity, stx.api.default_rules)


def test_unchanged_tensor_generator_forwards_custom_properties():
    custom = Property("custom_test_property")
    tensor = TensorNetwork.from_array(stx.dense(np.eye(2, dtype=complex), custom))
    (node,) = tensor.nodes
    provenance = {}

    assert custom in infer(tensor, stx.api.default_rules, provenance=provenance)
    assert provenance[tensor, custom] == (facts.tensor_single_node_facts, ((node, custom),))
    assert provenance[node, custom] == (
        facts.tensor_stored_node_facts,
        ((node.value, custom),),
    )
    assert custom not in infer(tensor.T, stx.api.default_rules)
    assert custom not in infer(tensor.T.H, stx.api.default_rules)


@pytest.mark.parametrize(
    "operation,rule",
    [
        *(
            (op, rule)
            for op in ("transpose", "adjoint")
            for rule in facts.tensor_transposed_node_facts
        ),
        *(("conjugate", rule) for rule in facts.tensor_conjugated_node_facts),
    ],
    ids=lambda x: x.name if hasattr(x, "name") else x,
)
def test_tensor_cut_matches_the_claimed_generator_and_premise(operation, rule):
    prop = rule.when
    matrix = np.array([[2, 1j], [-1j, 3]])
    if prop in (
        stx.properties.isometric,
        stx.properties.full_column_rank,
        stx.properties.full_row_rank,
    ):
        matrix = np.array([[0, 1j], [1, 0], [0, 0]])
        if prop == stx.properties.full_row_rank:
            matrix = matrix.T
    elif prop == stx.properties.unitary:
        matrix = np.array([[0, 1j], [1, 0]])
    elif prop == stx.properties.skew_hermitian:
        matrix = 1j * matrix
    elif prop == stx.properties.symplectic:
        matrix = np.array([[1.0, 2.0], [0.0, 1.0]])
    elif prop == stx.symmetric:
        matrix = np.array([[1, 1j], [1j, 3]])

    rows, cols = (TensorSpace((Axis(n),)) for n in matrix.shape)
    signature = Signature(outputs=rows, inputs=cols)
    tensor = TensorNetwork.from_array(
        matrix,
        *(prop,),
        signature=signature,
    )
    cut, expected = {
        "conjugate": (tensor.T.H, matrix.conj()),
        "transpose": (tensor.T, matrix.T),
        "adjoint": (tensor.H, matrix.conj().T),
    }[operation]
    with stx.use_backend("numpy"):
        np.testing.assert_array_equal(stx.to_dense(cut), expected)

    (after,) = rule.implies
    (generator,) = cut.nodes
    provenance = {}
    rules = Rules((rule,))
    assert after in infer(cut, rules, provenance=provenance)
    assert provenance[cut, after] == (rule, ((generator, prop),))
    # A scaled generator or a contraction needs an independent justification.
    assert after not in infer(-2 * cut, rules)
    assert after not in infer(cut @ cut.H, rules)


def test_reconstructed_kronecker_middle_retains_original_tensor_node_premises():
    space = TensorSpace((Axis(2),))
    wide = space * space
    basis = TensorNetwork.from_array(
        np.eye(4).reshape((2, 2, 2, 2)), signature=Signature(inputs=wide, outputs=wide)
    )
    signature = Signature(inputs=space, outputs=space)
    left = TensorNetwork.from_array(
        np.eye(2),
        stx.positive_semidefinite,
        signature=signature,
    )
    right = TensorNetwork.from_array(
        np.array([[3.0, 1.0], [1.0, 3.0]]),
        stx.positive_semidefinite,
        signature=signature,
    )
    congruence = basis @ left.tensor_product(right) @ basis.H
    provenance = {}

    assert stx.positive_semidefinite in infer(
        congruence, stx.api.default_rules, provenance=provenance
    )
    rule, ((middle, premise),) = provenance[congruence, stx.positive_semidefinite]
    assert rule is facts.tensor_positive_semidefinite_congruence
    _, sources = provenance[middle, premise]
    assert set(sources) == {
        (node, stx.positive_semidefinite) for node in congruence.nodes if node.properties
    }


@pytest.mark.parametrize("late_parent", [False, True], ids=["rebuild", "late-insertion"])
def test_network_congruence_aligns_reordered_generators(late_parent):
    common = stx.dense(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), stx.invertible)
    diagonal = stx.diag(np.array([2.0, 3.0], dtype=np.float32))
    dense = stx.dense(np.diag(diagonal.values))
    left = TensorNetwork.from_array(common) @ TensorNetwork.from_array(diagonal)
    right = TensorNetwork.from_array(common) @ TensorNetwork.from_array(dense)
    assert tuple(node.value for node in left.nodes) == (common, diagonal)
    assert tuple(node.value for node in right.nodes) == (dense, common)

    graph = OperatorEGraph(core_rules)
    i = graph.add(left)
    if not late_parent:
        j = graph.add(right)
        assert graph.find(i) != graph.find(j)
    step = RewriteStep(diagonal_as_dense, None, None, diagonal, dense)
    graph.union(graph.add(diagonal), graph.add(dense), step=step)
    if late_parent:
        j = graph.add(right)

    assert graph.find(i) == graph.find(j)
    (proof,) = dict(graph.equivalents(left))[right]
    assert proof.rule is step.rule
    assert proof.source is diagonal
    assert proof.result is dense


@pytest.mark.parametrize("dims", [(2, 3), (2, 0)])
def test_explicit_contract_plan_restores_tensor_axes_from_matrix_equivalent(dims):
    @equivalence(statement="Read the boundary-aligned matrix generator.", proof="Test rule.")
    def stored_matrix(a: TensorNetwork):
        yield a.nodes[0].value

    @reduction(TensorEntries)
    def entries(a: Dense):
        return a.matrix

    rows, cols = TensorSpace(tuple(Axis(n) for n in dims)), TensorSpace((Axis(4),))
    matrix = np.arange(rows.size * cols.size, dtype=np.float64).reshape(rows.size, cols.size)
    network = TensorNetwork.from_array(
        stx.dense(matrix), signature=Signature(outputs=rows, inputs=cols)
    )
    query = TensorEntries(operator=network)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, rules=Rules((stored_matrix, entries)))
        np.testing.assert_array_equal(plan(query), matrix.reshape(network.tensor_shape))
    assert tuple(step.rule for step in plan.rewrite_steps) == (stored_matrix,)


def test_broken_constructor_propagates_its_programming_error(monkeypatch):
    graph = OperatorEGraph(rules=stx.api.default_rules)
    index = graph.add(stx.diag(np.arange(3.0)))

    def broken(*args, **kwargs):
        raise AttributeError("constructor defect")

    monkeypatch.setattr(OperatorEGraph, "_canonical_constructor", staticmethod(broken))
    with pytest.raises(AttributeError, match="constructor defect"):
        graph._construct(graph._terms[index], ())


def test_suspended_saturation_stays_with_its_owner():
    visited = []

    @rewrite()
    def alternatives(a: Diagonal):
        for i in range(3):
            visited.append(i)
            yield a

    rules = Rules((alternatives,))
    source = stx.diag(np.array([2.0, 3.0]))
    graph = saturate_operators((source,), rules, stx.Limits(search_budget=1))
    assert not graph.complete
    assert visited == [0]
    with pytest.raises(RuntimeError, match="suspended"):
        graph.fork()
    index = graph.lookup_index()
    assert index.add(source) == graph.add(source)
    index.add(stx.inv(source))
    assert len(index._terms) > len(graph._terms)
    graph.saturate(rules, stx.Limits(search_budget=5))
    assert visited == [0, 1, 2]
    assert graph.complete


def test_interrupted_rewrite_leaves_the_frontier_retryable():
    from structax.tensors.topology import active_meter

    attempts = []

    @rewrite()
    def costly(a: Diagonal):
        attempts.append(a.shape)
        active_meter.get().charge(3)
        yield a

    rules = Rules((costly,))
    graph = OperatorEGraph(rules)
    for n in (2, 3):
        graph.add(stx.diag(np.arange(n, dtype=float)))
    with pytest.raises(stx.SearchBudgetExceeded):
        graph.saturate(rules, stx.Limits(search_budget=2))
    assert not graph.complete
    assert active_meter.get() is None
    graph.saturate(rules, stx.Limits(search_budget=9))
    assert graph.complete
    assert attempts == [(2, 2), (2, 2), (3, 3)]


@pytest.mark.parametrize("graph_type", [OperatorEGraph, EGraph])
def test_graph_rejects_undeclared_fields(graph_type):
    graph = graph_type(Rules(()))
    with pytest.raises(AttributeError, match="_stray"):
        graph._stray = []


def test_every_mutable_index_and_trial_bucket_has_a_single_owner():
    from dataclasses import fields

    from structax.errors import Declined
    from structax.tensors.topology import Meter

    def independent(left, right):
        assert left == right
        if isinstance(left, (dict, list, set, Meter)):
            assert left is not right
        if isinstance(left, dict):
            for key, item in left.items():
                independent(item, right[key])
        elif isinstance(left, list):
            for a, b in zip(left, right, strict=True):
                independent(a, b)
        elif isinstance(left, Meter):
            independent(left.incidence, right.incidence)
            independent(left.layouts, right.layouts)

    def check_record(original, copied):
        for field in fields(original):
            independent(getattr(original, field.name), getattr(copied, field.name))

    @rewrite()
    def decline(a: Diagonal):
        raise Declined("not applicable")

    a = stx.diag(np.arange(1.0, 4.0))
    b = stx.diag(np.arange(2.0, 5.0))
    graph = OperatorEGraph(stx.api.default_rules.extend(decline))
    graph.add(stx.inv(a + b))
    graph.union(graph.add(a), graph.add(b))
    graph.saturate(graph.rules, stx.Limits(search_budget=100))
    graph.equivalents(a + b)
    assert any((decline, "not applicable") in bucket for bucket in graph._trial.declines.values())
    fork = graph.fork()
    index = graph.lookup_index()
    check_record(graph._lookup, fork._lookup)
    check_record(graph._lookup, index._lookup)
    check_record(graph._trial, fork._trial)
    assert index._trial == OperatorEGraph(graph.rules)._trial
