"""Operator equality, property provenance and integration with query goals."""

import numpy as np
import pytest

import structax as stx
from structax import kernels
from structax.algebra import Axis, Signature, TensorNetwork, TensorSpace
from structax.egraph import OperatorEGraph, saturate_operators
from structax.ir import Value, guard, verify_promise
from structax.operators import Dense, Diagonal
from structax.planner.goals import Form, RewriteStep, operand
from structax.planner.search import search
from structax.planner.structure import separate_inputs
from structax.properties import Property
from structax.queries import Contract
from structax.rules import (
    Rules,
    factorization,
    facts,
    infer,
    network_rewrite,
    reduction,
    rewrite,
    shapes,
)


@rewrite()
def diagonal_as_dense(a: Diagonal):
    yield stx.dense(kernels.diag(a.values))


def test_operator_union_merges_properties_and_records_rewrite():
    values = np.array([2.0, 3.0], dtype=np.float32)
    source = stx.diag(values, stx.invertible)
    entries = np.diag(values)
    result = stx.dense(entries, stx.hermitian)
    graph = OperatorEGraph(rules=stx.default_rules)
    i, j = graph.add(source), graph.add(result)

    assert graph.add(stx.dense(entries, stx.hermitian)) == j
    assert graph.find(graph.add(stx.dense(entries.copy(), stx.hermitian))) != graph.find(j)
    assert graph.find(i) != graph.find(j)

    step = RewriteStep(diagonal_as_dense, None, None, source, result)
    graph.union(i, j, step=step)
    graph.rebuild()

    assert graph.find(i) == graph.find(j)
    assert set(graph[i].members) == {source, result}
    assert {stx.invertible, stx.hermitian, stx.normal, stx.symmetric} <= graph[i].properties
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

    graph = OperatorEGraph(rules=stx.default_rules)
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

    assert stx.positive_definite in infer(total, stx.default_rules, provenance=provenance)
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

    assert inferred in infer(matrix, stx.default_rules, provenance=provenance)
    assert provenance[matrix, inferred] == (rule, ((matrix, promise),))

    complex_matrix = stx.dense(np.eye(2, dtype=np.complex128), promise)
    assert inferred not in infer(complex_matrix, stx.default_rules)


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
    network = TensorNetwork.from_array(entries, signature)

    assert Contract(operator=network).output_spec(frozenset()) == (entries.shape, entries.dtype)


def test_goal_graph_keeps_rewrite_path_and_exact_candidate_promises():
    @network_rewrite(
        statement="A weighted equality wire represents a diagonal matrix.",
        proof="Test rule.",
        when=stx.symmetric,
    )
    def expose_diagonal(a: TensorNetwork):
        yield stx.diag(a.wires[0].weight, *a.properties)

    @reduction(Contract, when=(stx.positive_definite, stx.hermitian))
    def contract_diagonal(a: Diagonal):
        positive = verify_promise(stx.positive_definite, a, kernels.all(a.values > 0))
        return guard(kernels.diag(a.values), positive)

    network = stx.assume(
        TensorNetwork.from_diagonal(np.array([2.0, 3.0])),
        stx.positive_definite,
        stx.symmetric,
    )
    rules = Rules((expose_diagonal, contract_diagonal))
    structure, _ = separate_inputs(network)
    graph = search(structure, rules, stx.Limits(), verify_residuals=False)
    ((goal, _),) = graph.roots
    (candidate,) = graph.candidates[goal]
    (step,) = candidate.rewrites

    assert goal.query is Contract
    assert candidate.rule is contract_diagonal
    assert step.rule is expose_diagonal
    assert operand(step.source, structure.backend) == goal.operator
    assert operand(step.result, structure.backend) == candidate.operator
    assert isinstance(candidate.operator.read(), Diagonal)
    assert candidate.verified == ((candidate.operator, stx.positive_definite),)
    assert candidate.relied_on == (
        (goal.operator, stx.symmetric),
        (candidate.operator, stx.hermitian),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_network_diagonal_facts_respect_the_scalar_field(dtype):
    diagonal = TensorNetwork.from_diagonal(np.array([2, 3], dtype=dtype))
    properties = infer(diagonal, stx.default_rules)
    assert {stx.symmetric, stx.normal} <= properties
    assert (stx.hermitian in properties) == (dtype is np.float32)
    assert stx.positive_definite not in properties

    promised = stx.assume(diagonal, stx.positive_diagonal)
    assert stx.positive_definite in infer(promised, stx.default_rules)


def test_network_permutation_requires_bijective_wiring():
    wire = TensorNetwork.from_wire(Axis(2))
    identity = wire.tensor_product(wire)
    swapped = identity.transpose((0, 1, 3, 2))
    assert {stx.unitary, stx.positive_definite} <= infer(identity, stx.default_rules)
    assert stx.unitary in infer(swapped, stx.default_rules)
    assert stx.positive_definite not in infer(swapped, stx.default_rules)

    repeated_wire = TensorNetwork.from_wire(Axis(2), outputs=2, inputs=2)
    assert repeated_wire.shape == swapped.shape
    assert stx.unitary not in infer(repeated_wire, stx.default_rules)


def test_network_kronecker_positive_definiteness_requires_matched_component_order():
    a, b = (
        TensorNetwork.from_array(stx.dense(np.diag(values), stx.positive_definite))
        for values in (np.array([2.0, 3.0]), np.array([4.0, 7.0]))
    )
    product = a.tensor_product(b)
    props = infer(product, stx.default_rules)
    assert {stx.positive_definite, stx.hermitian, stx.invertible} <= props

    swapped = product.transpose((0, 1, 3, 2))
    props = infer(swapped, stx.default_rules)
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

    assert {stx.hermitian, stx.positive_semidefinite} <= infer(ah, stx.default_rules)
    assert stx.positive_definite not in infer(ah, stx.default_rules)
    assert stx.symmetric in infer(at, stx.default_rules)
    assert stx.hermitian not in infer(flank @ hermitian @ flank.T, stx.default_rules)
    assert stx.symmetric not in infer(flank @ symmetric @ flank.H, stx.default_rules)


@network_rewrite(
    statement="A weighted equality wire is represented by its stored diagonal.",
    proof="Test rule.",
)
def diagonal_network_as_operator(a: TensorNetwork):
    yield stx.diag(a.wires[0].weight)


def test_reduction_can_rely_on_a_property_of_a_different_equivalent():
    @network_rewrite(
        statement="A diagonal with strictly positive entries is invertible.",
        proof="Test rule.",
        when=stx.positive_diagonal,
    )
    def invertible_diagonal(a: TensorNetwork):
        yield stx.diag(a.wires[0].weight, stx.invertible)

    @reduction(Contract, when=stx.invertible, where=lambda a: not a.properties)
    def contract_diagonal(a: Diagonal):
        return kernels.diag(a.values)

    network = stx.assume(TensorNetwork.from_diagonal(np.array([2.0, 3.0])), stx.positive_diagonal)
    rules = Rules((diagonal_network_as_operator, invertible_diagonal, contract_diagonal))
    structure, _ = separate_inputs(network)
    graph = search(structure, rules, stx.Limits(), verify_residuals=False)
    ((goal, _),) = graph.roots
    (candidate,) = graph.candidates[goal]

    source = goal.operator.read()
    active = candidate.operator.read()
    witness = stx.diag(active.values, stx.invertible)
    assert stx.invertible not in infer(source, rules)
    assert stx.invertible not in infer(active, rules)
    assert tuple(step.rule for step in candidate.rewrites) == (diagonal_network_as_operator,)
    assert len(candidate.relied_on) == 2
    assert set(candidate.relied_on) == {
        (goal.operator, stx.positive_diagonal),
        (operand(witness, structure.backend), stx.invertible),
    }


def test_equivalent_operator_supplies_factorization_for_form_goal():
    @factorization(shapes.dense)
    def materialize_diagonal(a: Diagonal):
        return stx.dense(kernels.diag(a.values))

    @reduction(Contract, forms=lambda a: (shapes.Request(a, shapes.dense),))
    def contract_from_dense(a: TensorNetwork, forms):
        (stored,) = forms
        return stored.matrix

    network = TensorNetwork.from_diagonal(np.array([2.0, 3.0]))
    rules = Rules((diagonal_network_as_operator, materialize_diagonal, contract_from_dense))
    structure, _ = separate_inputs(network)
    graph = search(structure, rules, stx.Limits(max_dense_entries=4), verify_residuals=False)
    ((goal, _),) = graph.roots
    (candidate,) = graph.candidates[goal]
    (form,) = candidate.needs
    assert form == Form(goal.operator, shapes.dense)

    (producer,) = graph.candidates[form]
    assert producer.rule is materialize_diagonal
    (step,) = producer.rewrites
    assert step.rule is diagonal_network_as_operator
    assert operand(step.source, structure.backend) == goal.operator
    assert operand(step.result, structure.backend) == producer.operator
    assert shapes.dense.parts(producer.result) is not None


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


def test_saturating_concrete_storage_records_conditional_steps_in_order():
    @rewrite(when=stx.positive_diagonal)
    def expose_inverse_promise(a: TensorNetwork):
        yield stx.diag(a.wires[0].weight, stx.invertible)

    @rewrite(
        when=stx.invertible,
        where=lambda a: a.dtype.kind != "c" and stx.hermitian not in a.properties,
    )
    def expose_hermitian_promise(a: Diagonal):
        yield stx.assume(a, stx.hermitian)

    values = np.array([2, 3], dtype=np.float32)
    source = stx.assume(TensorNetwork.from_diagonal(values), stx.positive_diagonal)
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
        np.eye(2, dtype=np.float32), signature, properties=(stx.symmetric,)
    )
    operator = TensorNetwork.from_array(stx.diag(np.array([2, 3], dtype=np.complex64)))
    (array_node,), (operator_node,) = array.nodes, operator.nodes
    provenance = {}

    assert stx.hermitian in infer(array, stx.default_rules, provenance=provenance)
    assert provenance[array_node, stx.hermitian] == (
        facts.real_symmetric_tensor_generator,
        ((array_node, stx.symmetric),),
    )
    assert (array_node, stx.symmetric) not in provenance

    assert stx.symmetric in infer(operator, stx.default_rules, provenance=provenance)
    assert provenance[operator_node, stx.symmetric] == (facts.diagonal_tensor_generator, ())
    assert stx.hermitian not in infer(operator_node, stx.default_rules)


def test_positive_identity_scale_is_positive_definite():
    identity = TensorNetwork.from_wire(Axis(2))
    positive = infer(3 * identity, stx.default_rules)
    assert stx.positive_definite in positive
    assert stx.unitary not in positive
    assert stx.positive_semidefinite not in infer(-3 * identity, stx.default_rules)


def test_unchanged_tensor_generator_forwards_custom_properties():
    custom = Property("custom_test_property")
    tensor = TensorNetwork.from_array(stx.dense(np.eye(2, dtype=complex), custom))
    (node,) = tensor.nodes
    provenance = {}

    assert custom in infer(tensor, stx.default_rules, provenance=provenance)
    assert provenance[tensor, custom] == (facts.tensor_single_generator_facts, ((node, custom),))
    assert provenance[node, custom] == (
        facts.tensor_stored_generator_facts,
        ((node.value, custom),),
    )
    assert custom not in infer(tensor.T, stx.default_rules)
    assert custom not in infer(tensor.T.H, stx.default_rules)


def test_reconstructed_kronecker_middle_retains_original_tensor_node_premises():
    space = TensorSpace((Axis(2),))
    wide = space * space
    basis = TensorNetwork.from_array(
        np.eye(4).reshape((2, 2, 2, 2)), Signature(inputs=wide, outputs=wide)
    )
    signature = Signature(inputs=space, outputs=space)
    left = TensorNetwork.from_array(np.eye(2), signature, properties=(stx.positive_semidefinite,))
    right = TensorNetwork.from_array(
        np.array([[3.0, 1.0], [1.0, 3.0]]), signature, properties=(stx.positive_semidefinite,)
    )
    congruence = basis @ left.tensor_product(right) @ basis.H
    provenance = {}

    assert stx.positive_semidefinite in infer(congruence, stx.default_rules, provenance=provenance)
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

    graph = OperatorEGraph()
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
    @network_rewrite(statement="Read the boundary-aligned matrix generator.", proof="Test rule.")
    def stored_matrix(a: TensorNetwork):
        yield a.nodes[0].value

    @reduction(Contract)
    def entries(a: Dense):
        return a.matrix

    rows, cols = TensorSpace(tuple(Axis(n) for n in dims)), TensorSpace((Axis(4),))
    matrix = np.arange(rows.size * cols.size, dtype=np.float64).reshape(rows.size, cols.size)
    network = TensorNetwork.from_array(stx.dense(matrix), Signature(outputs=rows, inputs=cols))
    query = Contract(network)
    with stx.use_backend("numpy"):
        plan = stx.plan(query, rules=Rules((stored_matrix, entries)))
        np.testing.assert_array_equal(plan(query), matrix.reshape(network.tensor_shape))
    assert tuple(step.rule for step in plan.rewrite_steps) == (stored_matrix,)
