"""A failed status stays visible through reductions, `python -O` and `dataclasses.replace`."""

import copy
import copyreg
import io
import pickle
import subprocess
import sys
from dataclasses import InitVar, dataclass, field, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.arrays import to_host_array

import structax as stx
from structax.backends import register_kinds
from structax.distributions import Gaussian
from structax.result import worst_status

NAN = float("nan")
BACKENDS = ["numpy", "jax", pytest.param("torch", marks=pytest.mark.torch)]


def arrays(name):
    if name == "numpy":
        return np.asarray
    if name == "jax":
        return jnp.asarray
    return pytest.importorskip("torch").as_tensor


def answer(value, status, **options):
    return stx.Result(value, status, stx.Diagnostics(), **options)


def codes(*values):
    return np.array(values, dtype=np.int32)


def solved(name, k=2):
    """A solve from a plan, whose value is trusted to carry its own failures."""
    array = arrays(name)
    a = stx.diag(array(np.array([2.0, 4.0, 5.0])), stx.positive_definite)
    b = array(np.arange(1.0, 3 * k + 1).reshape(3, k))
    with stx.use_backend(name):
        result = stx.results(stx.solve(a, b))
    assert result.status.shape == (k,) and bool(result.ok)
    return result


# Runtime checks


@pytest.mark.parametrize("flags", [(), ("-O",), ("-OO",)], ids=["plain", "O", "OO"])
def test_assert_mode_raises_in_an_optimized_process(flags):
    script = """
import sys
import numpy as np
import structax as stx

def result(code):
    return stx.Result(np.array(7.0), code, stx.Diagnostics(origin="solve/guard"))

for code in (np.array(0), np.array([0, 0]), 0):
    if result(code).unwrap(mode="assert") != 7:
        sys.exit("a successful result was refused")
for code in (np.array(2), np.array([0, 3]), np.array([0, -1]), np.int32(99), 1, -1):
    try:
        result(code).unwrap(mode="assert")
    except AssertionError as error:
        if "solve/guard" not in str(error):
            sys.exit(f"the message lost its origin: {error}")
    else:
        sys.exit(f"status {code!r} returned a value")
print("optimize", sys.flags.optimize)
"""
    done = subprocess.run([sys.executable, *flags, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["optimize", str(sum(f.count("O") for f in flags))]


# Codes outside `Status`


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.bool_])
@pytest.mark.parametrize(
    "status",
    [-1, 4, 99, codes(0, -1), codes(-1, 0), codes(-7, 0), codes(0, 4), codes(1, -1)],
    ids=repr,
)
def test_invalid_code_is_a_violation_in_every_reader(name, dtype, status):
    array = arrays(name)
    value = np.ones((3, 2), dtype=dtype)
    result = answer(array(value), array(np.asarray(status, dtype=np.int32)))
    assert not bool(result.ok)
    assert int(worst_status(result)) == stx.Status.VIOLATED
    for mode in ("auto", "host"):
        with pytest.raises(stx.NumericalError, match="VIOLATED") as caught:
            result.unwrap(mode=mode)
        assert caught.value.status == stx.Status.VIOLATED
    with pytest.raises(stx.NumericalError, match="VIOLATED"):
        stx.values(result, errors="raise")
    assert "VIOLATED" in repr(result)
    if dtype is not np.float64:
        with pytest.raises(stx.NumericalError, match="VIOLATED"):
            stx.values(result)
        return
    failed = np.broadcast_to(np.asarray(status) != 0, (2,))
    np.testing.assert_array_equal(np.asarray(stx.values(result)), np.where(failed, NAN, value))


@pytest.mark.parametrize("status", [-1, 4, np.int32(-1), np.int64(99)], ids=repr)
def test_invalid_host_scalar_has_a_name(status):
    result = answer(np.array(7), status)
    assert result.status_name == "VIOLATED" and not result.ok
    with pytest.raises(stx.NumericalError, match="VIOLATED"):
        result.unwrap()


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_valid_codes_keep_their_severity(name, dtype):
    array = arrays(name)
    value = array(np.ones((3, 2), dtype=dtype))
    good = answer(value, array(codes(0, 0)))
    assert bool(good.ok) and int(worst_status(good)) == 0
    for mode in ("auto", "host", "assert"):
        assert good.unwrap(mode=mode) is good.value
    np.testing.assert_array_equal(np.asarray(stx.values(good)), np.ones((3, 2)))
    for code in (stx.Status.NOT_CONVERGED, stx.Status.UNRESOLVED, stx.Status.VIOLATED):
        bad = answer(value, array(codes(0, code)))
        assert int(worst_status(bad)) == code
        with pytest.raises(stx.NumericalError, match=code.name) as caught:
            bad.unwrap()
        assert caught.value.status == code


@pytest.mark.parametrize("mode", ["auto", "assert"])
@pytest.mark.parametrize("mapped", [False, True])
def test_traced_check_sees_a_negative_code(mode, mapped):
    def checked(value, code):
        return answer(value, code).unwrap(mode=mode)

    value = jnp.arange(2)
    status = jnp.array([0, -1], dtype=jnp.int32)
    run = jax.jit(jax.vmap(checked) if mapped else checked)
    np.testing.assert_array_equal(run(value, jnp.zeros_like(status)), value)
    jax.effects_barrier()
    with pytest.raises(Exception, match="VIOLATED"):
        jax.block_until_ready(run(value, status))
        jax.effects_barrier()


def test_closed_over_status_is_checked_inside_a_trace():
    bad = answer(jnp.arange(2), jnp.array([0, -1], dtype=jnp.int32))
    with pytest.raises(stx.NumericalError, match="VIOLATED"):
        jax.jit(lambda x: x + bad.unwrap())(jnp.arange(2))


# `dataclasses.replace`


@pytest.mark.parametrize("name", BACKENDS)
def test_replaced_status_masks_a_finished_plan_answer(name):
    r = solved(name)
    expected = np.asarray(r.value)
    bad = replace(r, status=arrays(name)(codes(0, 3)))
    masked = np.where([False, True], NAN, expected)
    for _ in range(2):
        np.testing.assert_array_equal(np.asarray(stx.values(bad)), masked)
    np.testing.assert_array_equal(np.asarray(stx.values(r)), expected)
    assert int(worst_status(bad)) == 3 and not bool(bad.ok)
    invalid = replace(r, status=arrays(name)(codes(-1, 0)))
    np.testing.assert_array_equal(
        np.asarray(stx.values(invalid)), np.where([True, False], NAN, expected)
    )


@pytest.mark.parametrize("name", BACKENDS)
def test_replaced_value_takes_the_mask_of_the_kept_status(name):
    array = arrays(name)
    bad = replace(solved(name), status=array(codes(0, 2)))
    fresh = np.arange(6.0).reshape(3, 2) + 10
    changed = replace(bad, value=array(fresh))
    for _ in range(2):
        np.testing.assert_array_equal(
            np.asarray(stx.values(changed)), np.where([False, True], NAN, fresh)
        )
    healthy = replace(solved(name), value=array(fresh))
    np.testing.assert_array_equal(np.asarray(stx.values(healthy)), fresh)


@pytest.mark.parametrize("name", BACKENDS)
def test_replaced_value_and_status_are_read_together(name):
    array = arrays(name)
    bad = replace(solved(name), status=array(codes(3, 0)))
    fresh = np.arange(6.0).reshape(3, 2) + 10
    changed = replace(bad, value=array(fresh), status=array(codes(0, 1)))
    np.testing.assert_array_equal(
        np.asarray(stx.values(changed)), np.where([False, True], NAN, fresh)
    )
    recovered = replace(bad, value=array(fresh), status=array(codes(0, 0)))
    np.testing.assert_array_equal(np.asarray(stx.values(recovered)), fresh)
    assert bool(recovered.ok)


@pytest.mark.parametrize("name", BACKENDS)
def test_replaced_scalar_status_masks_the_whole_answer(name):
    array = arrays(name)
    with stx.use_backend(name):
        r = stx.results(stx.logdet(stx.diag(array(np.array([2.0, 4.0])), stx.positive_definite)))
    bad = replace(r, status=array(np.int32(2)))
    assert np.isnan(np.asarray(stx.values(bad)))
    assert np.isfinite(np.asarray(stx.values(r)))
    assert np.isnan(np.asarray(stx.values(replace(bad, value=r.value))))


@pytest.mark.parametrize("name", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
def test_host_status_masks_a_device_answer(name):
    r = solved(name)
    bad = stx.values(replace(r, status=codes(0, -1)))
    assert type(bad) is type(r.value)
    np.testing.assert_array_equal(
        np.asarray(bad), np.where([False, True], NAN, np.asarray(r.value))
    )


def test_replace_rereads_changed_status_axes():
    value = np.arange(4.0).reshape(2, 2)
    column = answer(value, codes(0, 1), status_axes=("column",), _masked=True)
    batch = replace(column, status_axes=("batch",))
    np.testing.assert_array_equal(stx.values(batch), [[0.0, 1.0], [NAN, NAN]])


def test_replace_masks_tuple_and_nested_answers_and_keeps_exact_leaves():
    inner = answer(np.ones(2), np.array(0))
    trusted = answer((np.ones(2), {"x": inner}, np.arange(2)), np.array(0), _masked=True)
    bad = replace(trusted, status=np.array(3))
    assert np.isnan(bad.value[0]).all()
    assert isinstance(bad.value[1]["x"], stx.Result)
    assert np.isnan(bad.value[1]["x"].value).all()
    np.testing.assert_array_equal(bad.value[2], np.arange(2))
    with pytest.raises(stx.NumericalError, match="VIOLATED"):
        stx.values(bad)
    for status in (0, np.array(0)):
        good = replace(trusted, status=status)
        assert isinstance(good.value[1]["x"], stx.Result)
        np.testing.assert_array_equal(stx.values(good)[1]["x"], np.ones(2))


def test_integer_answer_survives_replace_and_still_raises():
    counts = stx.results(stx.linalg.inertia(stx.diag(np.array([1.0, -2.0]), stx.hermitian)))
    bad = replace(counts, status=np.int32(-1))
    np.testing.assert_array_equal(bad.value, counts.value)
    with pytest.raises(stx.NumericalError, match="VIOLATED"):
        stx.values(bad)


def test_replace_keeps_the_mask_of_unchanged_fields():
    array = jnp.asarray
    r = replace(solved("jax"), status=array(codes(0, 3)))
    noted = replace(r, diagnostics=replace(r.diagnostics, origin="note"))
    assert noted.value is r.value and noted.diagnostics.origin == "note"
    assert replace(r).value is r.value
    assert replace(r, status=r.status, value=r.value).value is r.value


def test_explicit_trust_is_not_masked_again():
    value = np.arange(4.0).reshape(2, 2)
    status = codes(0, 1)
    trusted = answer(value, status, _masked=True)
    assert stx.values(trusted) is value
    turned = value.T
    moved = replace(trusted, value=turned, _masked=True)
    assert stx.values(moved) is turned
    checked = replace(trusted, _masked=False)
    np.testing.assert_array_equal(stx.values(checked), np.where([False, True], NAN, value))


@pytest.mark.skipif(sys.version_info < (3, 13), reason="copy.replace is new in Python 3.13")
def test_copy_replace_follows_the_same_rule():
    bad = copy.replace(solved("numpy"), status=codes(0, 3))
    assert np.isnan(stx.values(bad)[:, 1]).all() and np.isfinite(stx.values(bad)[:, 0]).all()


# Reconstruction by transforms


@pytest.mark.parametrize("name", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
def test_pytree_round_trip_keeps_arrays_and_later_replacements_checked(name):
    array = arrays(name)
    r = replace(solved(name), status=array(codes(0, 3)))
    if name == "jax":
        leaves, tree = jax.tree.flatten(r)
        rebuilt = jax.tree.unflatten(tree, leaves)
        assert jax.tree.structure(rebuilt) == tree
    else:
        from torch.utils import _pytree

        leaves, tree = _pytree.tree_flatten(r)
        rebuilt = _pytree.tree_unflatten(leaves, tree)
    assert rebuilt.value is r.value and rebuilt.status is r.status
    assert stx.values(rebuilt) is r.value
    swapped = replace(rebuilt, status=array(codes(3, 3)))
    assert np.isnan(np.asarray(stx.values(swapped))).all()


def test_copies_keep_the_mask():
    r = replace(solved("numpy"), status=codes(0, 3))
    for clone in (copy.copy(r), copy.deepcopy(r)):
        np.testing.assert_array_equal(stx.values(clone), r.value)


@pytest.mark.parametrize("name", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_nonleading_mapped_axis_is_not_masked_again(name, axis):
    array = arrays(name)
    # Equal extents make a misplaced mask silent instead of a shape error.
    data = np.arange(27.0).reshape(3, 3, 3)
    status = codes(0, 3, 0, 1, 0, 0, 0, 0, 2).reshape(3, 3)

    def lane(x, code):
        return replace(answer(x, code * 0, status_axes=("column",)), status=code)

    if name == "jax":
        mapped = jax.vmap(lane, out_axes=axis)
    else:
        mapped = pytest.importorskip("torch").func.vmap(lane, out_dims=axis)
    r = mapped(array(data), array(status))
    assert r.status_axes == ("batch", "column")
    expected = np.moveaxis(np.where(status[:, None, :] != 0, NAN, data), 0, axis)
    for _ in range(2):
        assert stx.values(r) is r.value
        np.testing.assert_array_equal(np.asarray(stx.values(r)), expected)
    noted = replace(r, diagnostics=stx.Diagnostics(origin="later"))
    assert stx.values(noted) is r.value


def test_conditional_branches_agree_after_replace():
    r = solved("jax")

    @jax.jit
    def select(flag):
        return jax.lax.cond(flag, lambda: r, lambda: replace(r, status=jnp.asarray(codes(0, 3))))

    np.testing.assert_array_equal(stx.values(select(True)), r.value)
    assert np.isnan(stx.values(select(False))[:, 1]).all()


@pytest.mark.parametrize("name", BACKENDS)
def test_recover_takes_replaced_columns_from_the_fallback(name):
    r = solved(name)
    bad = replace(r, status=arrays(name)(codes(0, -1)))
    saved = stx.recover(bad, r)
    assert bool(saved.ok)
    np.testing.assert_array_equal(np.asarray(stx.values(saved)), np.asarray(r.value))


def test_replaced_failure_has_no_gradient():
    status = jnp.asarray(codes(0, 3))

    def total(x):
        r = replace(answer(x, status * 0, status_axes=("column",)), status=status)
        return jnp.nansum(stx.values(r))

    np.testing.assert_array_equal(jax.grad(total)(jnp.ones((3, 2))), [[1.0, 0.0]] * 3)


def test_replace_keeps_the_derivative_of_a_copied_nan(autodiff_backend):
    # Column 1 failed before the copy, and column 2 fails with the new status. The
    # derivative of a copied NaN belongs to its producer, which can make it NaN as well.
    # It is finite here because a zero cotangent times NaN would hide a lost connection.
    array = autodiff_backend.array
    lost = array(np.array([0.0, NAN, 0.0]))

    def column(x, j):
        r = stx.Result(x + lost, array(codes(0, 3, 0)), stx.Diagnostics(), _masked=True)
        copied = replace(r, value=r.value * 2, status=array(codes(0, 3, 3)))
        return copied.value[0, j]

    x = np.ones((1, 3))
    for j, (value, gradient) in enumerate([(2.0, 2.0), (NAN, 2.0), (NAN, 0.0)]):
        if autodiff_backend.name == "jax":
            import jax

            answer, slope = jax.value_and_grad(column)(array(x), j)
        else:
            import torch

            leaf = array(x).requires_grad_()
            answer = column(leaf, j)
            (slope,) = torch.autograd.grad(answer, leaf)
        np.testing.assert_array_equal(to_host_array(answer), value)
        np.testing.assert_array_equal(to_host_array(slope)[0, j], gradient)


# A healthy entry, then failed entries with no, one and both components masked
COMPLEX = [complex(3, np.inf), 7 + 8j, complex(7, NAN), complex(NAN, 8), complex(NAN, 0)]
COMPLEX_MASKED = [COMPLEX[0], complex(NAN, 0), complex(NAN, NAN), complex(NAN, 0), complex(NAN, 0)]


def copy_with_failures(value, array):
    clean = stx.Result(value, array(codes(0, 0, 0, 0, 0)), stx.Diagnostics(), _masked=True)
    return replace(clean, status=array(codes(0, 3, 3, 3, 3)))


def assert_components(actual, expected, dtype):
    actual = to_host_array(actual)
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual.real, np.real(expected))
    np.testing.assert_array_equal(actual.imag, np.imag(expected))


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_replace_masks_each_component_of_a_complex_value(name, dtype):
    array = arrays(name)
    copied = copy_with_failures(array(np.array([COMPLEX], dtype)), array)
    assert_components(copied.value, [COMPLEX_MASKED], dtype)
    fallback = replace(copied, value=array(np.ones((1, 5), dtype)), status=copied.status * 0)
    saved = stx.recover(copied, fallback)
    assert_components(saved.value, [[COMPLEX[0], 1, 1, 1, 1]], dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("part", ["real", "imag"])
def test_replace_cuts_the_derivative_of_a_masked_component(autodiff_backend, dtype, part):
    array = arrays(autodiff_backend.name)
    # Torch arithmetic spreads a NaN to both components, so differentiate the entries directly.
    x = np.array([COMPLEX], dtype)
    fallback = array(np.ones((1, 5), dtype))

    def component(x, j, recovered):
        r = copy_with_failures(x, array)
        if recovered:
            r = stx.recover(r, replace(r, value=fallback, status=r.status * 0))
        return getattr(r.value[0, j], part)

    # A copied NaN component stays connected, and every other failed component is constant.
    connected = {"real": [1, 0, 0, 1, 1], "imag": [1, 0, 1, 0, 0]}[part]
    for recovered, slopes in [(False, connected), (True, [1, 0, 0, 0, 0])]:
        for j, expected in enumerate(slopes):
            if autodiff_backend.name == "jax":
                slope = jax.grad(component)(array(x), j, recovered)
            else:
                import torch

                leaf = array(x).requires_grad_()
                (slope,) = torch.autograd.grad(component(leaf, j, recovered), leaf)
            np.testing.assert_array_equal(np.abs(to_host_array(slope)), np.eye(5)[[j]] * expected)


@pytest.mark.torch
def test_complex_replace_inside_a_full_torch_graph():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True)
    def function(value):
        return copy_with_failures(value, torch.as_tensor).value

    value = torch.tensor([COMPLEX], dtype=torch.complex64)
    assert_components(function(value), [COMPLEX_MASKED], np.complex64)


@pytest.mark.torch
@pytest.mark.parametrize("code", [0, 3])
@pytest.mark.parametrize("dtype", [np.float64, np.complex64])
def test_replace_accepts_a_host_copy_of_a_torch_value(code, dtype):
    torch = pytest.importorskip("torch")
    value = torch.tensor(np.array([1, 2], dtype), requires_grad=True)
    r = stx.Result(value * 1, torch.tensor(code), stx.Diagnostics(), _masked=True)
    copied = replace(r, value=r.value.detach().numpy())
    assert isinstance(copied.value, np.ndarray) and copied.status is r.status
    assert_components(copied.value, [NAN, NAN] if code else [1, 2], dtype)
    np.testing.assert_array_equal(stx.values(copied), copied.value)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("status_name", BACKENDS)
def test_replace_masks_a_value_with_the_status_of_another_library(name, status_name):
    array, status_array = arrays(name), arrays(status_name)
    value = np.arange(1.0, 5.0).reshape(2, 2)
    r = stx.Result(status_array(-value), status_array(codes(0, 3)), stx.Diagnostics())
    copied = replace(r, value=array(value))
    assert type(copied.value) is type(array(value)) and copied.status is r.status
    np.testing.assert_array_equal(np.asarray(copied.value), np.where([False, True], NAN, value))
    scalar = stx.Result(array(value), status_array(np.int32(3)), stx.Diagnostics())
    assert np.isnan(np.asarray(stx.values(scalar))).all()


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("status_name", BACKENDS)
@pytest.mark.parametrize("columns", [1, 3])
def test_replace_keeps_the_shape_of_an_empty_batch(name, status_name, columns):
    array, status_array = arrays(name), arrays(status_name)
    status = status_array(np.zeros((0, columns), np.int32))
    value = array(np.zeros((0, 2, columns)))
    r = stx.Result(status_array(np.zeros((0, 2, columns))), status, stx.Diagnostics())
    copied = replace(r, value=value)
    assert type(copied.value) is type(value) and copied.status is status
    direct = stx.Result(value, status, stx.Diagnostics())
    for result in (copied, direct):
        assert result.status_axes == ("batch", "column")
        assert tuple(stx.values(result).shape) == (0, 2, columns)


def test_replace_masks_a_host_value_with_a_traced_status():
    value = np.arange(1.0, 5.0).reshape(2, 2)

    @jax.jit
    def function(status):
        r = stx.Result(jnp.ones((2, 2)), status, stx.Diagnostics())
        return replace(r, value=value).value, replace(r, value=value + 1j).value

    real, imaginary = function(jnp.asarray(codes(0, 3)))
    np.testing.assert_array_equal(real, np.where([False, True], NAN, value))
    assert_components(imaginary, np.where([False, True], NAN, value + 1j), np.complex128)


@pytest.mark.torch
def test_replace_inside_a_full_torch_graph():
    torch = pytest.importorskip("torch")

    @torch.compile(backend="eager", fullgraph=True)
    def function(value, clean, code):
        r = stx.Result(value, clean, stx.Diagnostics(), status_axes=("column",))
        noted = replace(r, diagnostics=stx.Diagnostics(origin="note"))
        return stx.values(replace(noted, status=code)), stx.values(noted)

    value = torch.arange(6.0).reshape(3, 2)
    bad, good = function(value, torch.tensor([0, 0]), torch.tensor([0, -1]))
    np.testing.assert_array_equal(bad.numpy(), np.where([False, True], NAN, value.numpy()))
    np.testing.assert_array_equal(good.numpy(), value.numpy())


# Trust that a caller did not state


class LegacyPickler(pickle.Pickler):
    """Write a result as v0.8.0 did, with its mask flag stored under `_masked`."""

    def reducer_override(self, item):
        if type(item) is not stx.Result:
            return NotImplemented
        state = {
            name: getattr(item, name) for name in ("value", "status", "diagnostics", "status_axes")
        }
        return copyreg.__newobj__, (stx.Result,), {**state, "_masked": bool(item._masked)}


@pytest.mark.parametrize("trusted", [True, False])
def test_legacy_pickle_cannot_state_trust_for_replaced_fields(trusted):
    value = np.array([[0.5, 0.5], [0.25, 0.25]])
    source = solved("numpy") if trusted else answer((value, value), np.array(0))
    stream = io.BytesIO()
    LegacyPickler(stream).dump(source)
    old = pickle.loads(stream.getvalue())
    assert "_masked" not in vars(old) and bool(old._masked) is trusted
    if not trusted:
        assert np.isnan(stx.values(replace(old, status=np.array(3)))[0]).all()
        return
    assert stx.values(old) is old.value
    bad = stx.values(replace(old, status=codes(0, -1)))
    np.testing.assert_array_equal(bad, np.where([False, True], NAN, source.value))
    fresh = stx.values(replace(replace(old, status=codes(0, 3)), value=source.value + 1))
    np.testing.assert_array_equal(fresh, np.where([False, True], NAN, source.value + 1))


@pytest.mark.parametrize("masked", [None, False])
def test_explicit_distrust_masks_every_replaced_field(masked):
    r = answer(np.ones((2, 2)), codes(0, 0), status_axes=("column",))
    bad = replace(r, status=codes(0, -1), _masked=masked)
    np.testing.assert_array_equal(stx.values(bad), [[1.0, NAN]] * 2)
    fresh = replace(bad, value=np.full((2, 2), 2.0), _masked=masked)
    np.testing.assert_array_equal(stx.values(fresh), [[2.0, NAN]] * 2)
    rows = replace(bad, value=np.ones((2, 2)), status_axes=("batch",), _masked=masked)
    np.testing.assert_array_equal(stx.values(rows), [[1.0, 1.0], [NAN, NAN]])
    np.testing.assert_array_equal(stx.values(replace(r, _masked=masked)), np.ones((2, 2)))
    trusted = replace(r, status=codes(0, -1), _masked=True)
    assert stx.values(trusted) is r.value


def test_mask_argument_reads_as_the_state_of_the_record():
    masked = answer(np.ones((2, 2)), codes(0, 0), status_axes=("column",))
    plain = answer(np.ones(2), np.array(0))
    assert masked._masked and not plain._masked
    assert stx.Result._masked is None
    for r in (masked, plain):
        # Assigning the argument cannot shadow the state that `replace` reads.
        clone = copy.copy(r)
        object.__setattr__(clone, "_masked", True)
        assert "_masked" not in vars(clone) and clone._masked
        bad = replace(clone, status=np.full_like(r.status, 3))
        assert np.isnan(stx.values(bad)).all()
    # Passing the state on is a copy, not a statement of trust.
    bad = stx.Result(
        masked.value,
        codes(0, 3),
        masked.diagnostics,
        _masked=masked._masked,
        status_axes=("column",),
    )
    np.testing.assert_array_equal(stx.values(bad), [[1.0, NAN]] * 2)


def test_rebuilt_record_can_be_copied():
    leaves, tree = jax.tree.flatten(solved("jax"))
    r = jax.tree.unflatten(tree, leaves)
    clone = copy.copy(r)
    assert clone.value is r.value and clone._masked
    assert np.isnan(stx.values(replace(clone, status=jnp.asarray(codes(0, 3))))[:, 1]).all()


# Distributions that replace a value already carrying its failures


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("method", ["whiten", "unwhiten"])
@pytest.mark.parametrize("events", [2, 3], ids=["rectangular", "square"])
def test_trailing_event_axis_keeps_each_failure_on_its_event(name, method, events):
    array = arrays(name)
    x = np.arange(1.0, 3 * events + 1).reshape(events, 3)
    broken = x.copy()
    broken[1, 0] = NAN
    scale = np.sqrt([1.0, 2.0, 4.0])
    expected = x / scale if method == "whiten" else x * scale
    with stx.use_backend(name):
        law = Gaussian.from_covariance(
            stx.diag(array(np.array([1.0, 2.0, 4.0])), stx.positive_definite),
            mean=array(np.zeros(3)),
        )
        apply = getattr(law, method)
        good = apply(array(x), event_axis=-1)
        bad = apply.results(array(broken), event_axis=-1)
        failed = stx.values(bad)
    np.testing.assert_allclose(np.asarray(good), expected, rtol=1e-6)
    assert np.asarray(bad.status).tolist() == [0, 2, 0][:events]
    expected[1] = NAN
    np.testing.assert_allclose(np.asarray(failed), expected, rtol=1e-6)


@pytest.mark.parametrize("name", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
@pytest.mark.parametrize("read", ["mean", "log_prob", "chained"])
def test_failed_factored_gaussian_has_nan_derivatives(name, read):
    array = arrays(name)
    grad = jax.grad if name == "jax" else pytest.importorskip("torch").func.grad
    ones = array(np.ones(3))

    def value(variances):
        law = Gaussian.from_covariance(
            stx.diag(variances, stx.positive_definite), mean=ones * 2
        ).factor()
        if read == "mean":
            return law.mean().sum()
        if read == "log_prob":
            return law.log_prob(ones)
        outer = stx.diag(ones, stx.positive_definite)
        return Gaussian.from_covariance(outer, mean=law.mean.results()).mean().sum()

    good = np.array([1.0, 2.0, 4.0])
    slope = (1 / good**2 - 1 / good) / 2 if read == "log_prob" else np.zeros(3)
    with stx.use_backend(name):
        np.testing.assert_allclose(np.asarray(grad(value)(array(good))), slope, atol=1e-6)
        assert np.isnan(np.asarray(grad(value)(array(np.array([1.0, -2.0, 4.0]))))).all()


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("method", ["whiten", "unwhiten"])
@pytest.mark.parametrize(
    "batch,axis,roles",
    [
        ((2,), -1, ("batch",)),
        ((3,), -1, ("batch",)),
        ((2,), 0, ("column",)),
        ((3,), 0, ("column",)),
        ((2, 2), -1, ("batch", "batch")),
        ((3, 2), 1, ("batch", "column")),
        ((2, 2), 0, ("batch", "batch")),
        ((3, 2), 0, ("batch", "batch")),
        ((3, 2, 2), 1, ("batch", "batch", "batch")),
    ],
    ids=str,
)
def test_replaced_coordinates_keep_their_observation_axes(name, method, batch, axis, roles):
    array = arrays(name)
    x = np.arange(1.0, 2 * np.prod(batch) + 1).reshape(*batch, 2)
    x[(0,) * len(batch)] = NAN
    with stx.use_backend(name):
        law = Gaussian.from_covariance(
            stx.diag(array(np.array([4.0, 9.0])), stx.positive_definite), event_axis=axis
        )
        r = getattr(law, method).results(array(np.moveaxis(x, -1, axis)))
    assert r.status_axes == roles
    scale = np.array([2.0, 3.0])
    expected = np.moveaxis(x / scale if method == "whiten" else x * scale, -1, axis)

    def read(result):
        return np.asarray(stx.values(result))

    status = np.asarray(r.status).copy()
    assert status.shape == batch and np.count_nonzero(status) == 1
    np.testing.assert_allclose(read(r), expected, rtol=1e-6)
    same = dict(status=array(status.copy())), dict(value=array(np.asarray(r.value).copy()))
    for change in (*same, {**same[0], **same[1]}):
        np.testing.assert_array_equal(read(replace(r, **change)), read(r))
    # A new failure covers one whole observation and leaves the others alone.
    status[(-1,) * len(batch)] = 3
    x[(-1,) * len(batch)] = NAN
    lost = np.moveaxis(x / scale if method == "whiten" else x * scale, -1, axis)
    np.testing.assert_allclose(read(replace(r, status=array(status))), lost, rtol=1e-6)


def test_replaced_coordinates_follow_a_leading_mapped_axis():
    law = Gaussian.from_covariance(stx.diag(jnp.array([4.0, 9.0]), stx.positive_definite))
    x = jnp.arange(1.0, 25.0).reshape(3, 2, 2, 2).at[1, :, 0, 1].set(jnp.nan)
    r = jax.vmap(law.whiten.results)(x)
    assert r.status.shape == (3, 2, 2) and r.status[1, 0, 1] != 0
    again = replace(r, status=r.status + 0)
    np.testing.assert_array_equal(stx.values(again), r.value)
    assert np.isfinite(np.delete(np.asarray(stx.values(again)), 1, axis=0)).all()


def test_recover_selects_row_observations():
    law = Gaussian.from_covariance(
        stx.diag(jnp.array([4.0, 9.0]), stx.positive_definite), event_axis=-1
    )
    good = law.whiten.results(jnp.ones((2, 2)))
    bad = law.whiten.results(jnp.array([[jnp.nan, jnp.nan], [3.0, 4.0]]))
    np.testing.assert_allclose(
        stx.recover(bad, good).unwrap(), [[1 / 2, 1 / 3], [3 / 2, 4 / 3]], rtol=1e-6
    )


def coordinates(name, method, shape, axis):
    """A law, its method, and events of this array shape along `axis`."""
    array = arrays(name)
    size = shape[axis]
    law = Gaussian.from_covariance(
        stx.diag(array(np.arange(1.0, size + 1) ** 2), stx.positive_definite), event_axis=axis
    )
    data = np.arange(1.0, np.prod(shape) + 1).reshape(shape)
    lost = np.zeros(np.delete(shape, axis), dtype=bool)
    lost[0, -1] = True
    return getattr(law, method).results, data, np.expand_dims(lost, axis)


LAYOUTS = [(shape, axis) for shape in ((2, 2, 2), (2, 3, 4)) for axis in (0, 1, -1)]


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("method", ["whiten", "unwhiten"])
@pytest.mark.parametrize("shape,axis", LAYOUTS, ids=str)
@pytest.mark.parametrize("replaced", [False, True])
def test_recover_selects_whole_observations(name, method, shape, axis, replaced):
    array = arrays(name)
    with stx.use_backend(name):
        run, data, lost = coordinates(name, method, shape, axis)
        good = run(array(data))
        bad = run(array(np.where(lost, NAN, data)))
        old = run(array(-data))
    if replaced:
        bad = replace(good, status=array(np.asarray(bad.status).copy()))
        old = replace(old, value=array(np.asarray(old.value).copy()))
    saved = stx.recover(bad, old)
    expected = np.where(lost, np.asarray(old.value), np.asarray(good.value))
    assert np.isfinite(expected).all() and bool(saved.ok)
    np.testing.assert_array_equal(np.asarray(saved.value), expected)
    np.testing.assert_array_equal(np.asarray(stx.values(saved)), expected)
    assert np.asarray(saved.status).shape == np.squeeze(lost, axis).shape
    # The recovered record keeps its layout for a later failure.
    again = replace(saved, status=bad.status)
    np.testing.assert_array_equal(np.asarray(stx.values(again)), np.where(lost, NAN, expected))


@pytest.mark.parametrize("name", ["jax", pytest.param("torch", marks=pytest.mark.torch)])
@pytest.mark.parametrize("method", ["whiten", "unwhiten"])
@pytest.mark.parametrize("shape,axis", LAYOUTS, ids=str)
@pytest.mark.parametrize("replaced", [False, True])
def test_recovered_observations_have_no_gradient(name, method, shape, axis, replaced):
    array = arrays(name)
    grad = jax.grad if name == "jax" else pytest.importorskip("torch").func.grad
    with stx.use_backend(name):
        run, data, lost = coordinates(name, method, shape, axis)
        status = run(array(np.where(lost, NAN, data))).status
        old = run(array(-data))

        def total(x):
            r = run(x)
            return stx.recover(replace(r, status=status) if replaced else r, old).value.sum()

        slopes = np.asarray(grad(lambda x: run(x).value.sum())(array(data)))
        given = data if replaced else np.where(lost, NAN, data)
        actual = np.asarray(grad(total)(array(given)))
    assert (slopes != 0).all()
    np.testing.assert_allclose(actual, np.where(lost, 0, slopes), rtol=1e-6)


# With axis=1 the last status axis is a column, which a composite carry reduces.
@pytest.mark.parametrize("shape,axis", [x for x in LAYOUTS if x[1] != 1], ids=str)
def test_recover_selects_observations_in_a_composite_carry(shape, axis):
    with stx.use_backend("numpy"):
        run, data, lost = coordinates("numpy", "whiten", shape, axis)
        bad, old = run(np.where(lost, NAN, data)), run(-data)
    lanes = np.squeeze(lost, axis)
    extra = np.ones((*lanes.shape, 5))
    saved, kept = stx.recover((bad, extra), (old, -extra))
    np.testing.assert_array_equal(saved.value, np.where(lost, old.value, bad.value))
    np.testing.assert_array_equal(kept, np.where(lanes[..., None], -1, extra))


# Subclasses of a result


@dataclass(frozen=True, repr=False)
class Tagged(stx.Result):
    tag: str = field(default="none", kw_only=True, metadata={"static": True})


@dataclass(frozen=True, repr=False)
class Hooked(Tagged):
    def __post_init__(self):
        super().__post_init__()


@dataclass(frozen=True, repr=False)
class Scaled(Hooked):
    """A hook that edits the value first, for which a mask must come later."""

    def __post_init__(self):
        object.__setattr__(self, "value", self.value * 1)
        super().__post_init__()


@dataclass(frozen=True, repr=False)
class Derived(Tagged):
    extra: object = field(init=False, default=None)

    def __post_init__(self, *arguments):
        super().__post_init__(*arguments)
        object.__setattr__(self, "extra", self.value + 1)


class Custom(Tagged):
    def __init__(self, value, codes, tag):
        super().__init__(value, codes, stx.Diagnostics(), tag=tag)


@dataclass(frozen=True, repr=False)
class Forwarded(stx.Result):
    """Handwritten constructors that accept the fields of v0.8.0 and no later ones."""

    tag = "kept"

    def __init__(
        self, value, status, diagnostics=stx.Diagnostics(), *, _masked=None, status_axes=None
    ):
        super().__init__(value, status, diagnostics, _masked=_masked, status_axes=status_axes)


@dataclass(frozen=True, repr=False)
class Public(stx.Result):
    tag = "kept"

    def __init__(self, value, status, diagnostics=stx.Diagnostics(), status_axes=None):
        super().__init__(value, status, diagnostics, status_axes=status_axes)


@dataclass(frozen=True, repr=False)
class Options(stx.Result):
    tag = "kept"

    def __init__(self, value, status, **options):
        super().__init__(value, status, **{"diagnostics": stx.Diagnostics(), **options})


@dataclass(frozen=True, repr=False)
class Assigned(stx.Result):
    tag = "kept"

    def __init__(
        self, value, status, diagnostics=stx.Diagnostics(), *, _masked=False, status_axes=None
    ):
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "diagnostics", diagnostics)
        object.__setattr__(self, "_masked", _masked)
        object.__setattr__(self, "status_axes", status_axes)
        self.__post_init__()


@dataclass(frozen=True, repr=False)
class Extended(Public):
    """A generated constructor below a handwritten one."""

    note: str = field(default="note", kw_only=True, metadata={"static": True})


@dataclass(frozen=True, repr=False)
class Nested(Public):
    def __init__(self, value, status, diagnostics=stx.Diagnostics(), status_axes=None):
        super().__init__(value, status, diagnostics, status_axes)


@dataclass(frozen=True, repr=False)
class AssignedHooked(Assigned):
    """A constructor that calls a hook which takes no arguments."""

    def __init__(self, value, status, diagnostics=stx.Diagnostics(), status_axes=None):
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "diagnostics", diagnostics)
        object.__setattr__(self, "status_axes", status_axes)
        self.__post_init__()

    def __post_init__(self):
        super().__post_init__()


@dataclass(frozen=True, repr=False)
class PublicHooked(Public):
    def __init__(self, value, status, diagnostics=stx.Diagnostics(), status_axes=None):
        super().__init__(value, status, diagnostics, status_axes)

    def __post_init__(self):
        super().__post_init__()


@dataclass(frozen=True, repr=False)
class NestedAssigned(Assigned):
    """An inner constructor whose own default says that nothing is masked."""

    def __init__(self, value, status, diagnostics=stx.Diagnostics(), status_axes=None):
        super().__init__(value, status, diagnostics, status_axes=status_axes)


HANDWRITTEN = [
    *(Forwarded, Public, Options, Assigned, Extended, Nested),
    *(AssignedHooked, PublicHooked, NestedAssigned),
]
register_kinds(Tagged, Hooked, Scaled, Derived, Custom, *HANDWRITTEN)
GENERATED = [Tagged, Hooked, Scaled, Derived]


def tagged(kind, value, status):
    if kind is Custom:
        return Custom(value, status, "kept")
    if kind in HANDWRITTEN:
        return kind(value, status, diagnostics=stx.Diagnostics())
    return kind(value, status, stx.Diagnostics(), tag="kept")


@pytest.mark.parametrize("kind", [*GENERATED, *HANDWRITTEN])
def test_replace_checks_a_subclass(kind):
    value = np.arange(1.0, 5.0).reshape(2, 2)
    r = tagged(kind, value, codes(0, 0))
    bad = replace(r, status=codes(0, -1))
    assert type(bad) is kind and bad.tag == "kept"
    np.testing.assert_array_equal(stx.values(bad), np.where([False, True], NAN, value))
    fresh = replace(bad, value=value + 1)
    np.testing.assert_array_equal(stx.values(fresh), np.where([False, True], NAN, value + 1))
    trusted = replace(r, status=codes(0, 3), _masked=True)
    np.testing.assert_array_equal(stx.values(trusted), value)
    noted = replace(bad, diagnostics=stx.Diagnostics(origin="later"))
    np.testing.assert_array_equal(noted.value, bad.value)
    assert noted._premasked is True and (kind is Scaled or noted.value is bad.value)
    assert trusted._premasked is True and vars(tagged(kind, 1.0, 0))["_premasked"] is False


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("kind", [*GENERATED, Custom, *HANDWRITTEN])
def test_recover_keeps_a_subclass_and_its_fields(name, kind):
    array = arrays(name)
    value = np.arange(1.0, 5.0).reshape(2, 2)
    bad = tagged(kind, array(value), array(codes(0, 3)))
    old = tagged(kind, array(-value), array(codes(0, 0)))
    saved = stx.recover(bad, old)
    expected = np.where([False, True], -value, value)
    assert type(saved) is kind and saved.tag == "kept" and bool(saved.ok)
    np.testing.assert_array_equal(np.asarray(stx.values(saved)), expected)
    if kind is Derived:
        np.testing.assert_array_equal(
            np.asarray(saved.extra), np.where([False, True], 1 - value, 1 + value)
        )
    if kind not in HANDWRITTEN:
        with pytest.raises(ValueError, match="static metadata"):
            stx.recover(bad, copy_with_tag(old, "other"))


@pytest.mark.parametrize("kind", [Tagged, *HANDWRITTEN])
@pytest.mark.parametrize("masked", [True, False])
def test_subclass_keeps_an_event_axis_before_its_batch_axes(kind, masked):
    # Equal extents make a misplaced mask silent.
    value = np.arange(1.0, 9.0).reshape(2, 2, 2)
    status = codes(0, 3, 0, 0).reshape(2, 2)
    clean = tagged(kind, value, status * 0)
    clean = replace(clean, status_axes=("batch", "batch"), _masked=True, _event_axis=-3)
    assert clean._event_axis == -3
    expected = np.where(status[None] != 0, NAN, value)
    # Without a copied mask, the values are masked when they are read.
    options = {} if masked else {"_masked": None}
    bad = replace(clean, status=status, **options)
    clean = replace(clean, **options)
    assert bad._event_axis == clean._event_axis == -3
    np.testing.assert_array_equal(stx.values(bad), expected)
    saved = stx.recover(bad, clean)
    assert type(saved) is kind and saved._event_axis == -3
    np.testing.assert_array_equal(stx.values(saved), value)
    relabelled = replace(clean, status=status, status_axes=("batch", "column"))
    assert relabelled._event_axis is None


@pytest.mark.parametrize("kind", [stx.Result, Tagged, *HANDWRITTEN])
@pytest.mark.parametrize("shape", [(2, 2, 2), (2, 3, 4)])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("masked", [True, False])
def test_subclass_keeps_the_layout_of_its_event_axis(kind, shape, axis, masked):
    # Equal extents make a misplaced mask silent.
    value = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    event = -3 if axis == 0 else None
    status = np.zeros(np.delete(shape, axis), np.int32)
    clean = kind(value, status, diagnostics=stx.Diagnostics())
    clean = replace(clean, status_axes=("batch", "batch"), _masked=True, _event_axis=event)
    status = status.copy()
    status[0, 1] = 3
    expected = np.where(np.expand_dims(status != 0, axis), NAN, value)
    # Without a copied mask, the values are masked when they are read.
    options = {} if masked else {"_masked": None}
    bad = replace(clean, status=status, **options)
    clean = replace(clean, **options)
    assert bad._event_axis == clean._event_axis == event
    np.testing.assert_array_equal(stx.values(bad), expected)
    saved = stx.recover(bad, replace(clean, value=-value))
    assert type(saved) is kind and saved._event_axis == event
    np.testing.assert_array_equal(stx.values(saved), np.where(np.isnan(expected), -value, value))
    if shape[-1] == shape[-2]:
        relabelled = replace(clean, status=status, status_axes=("batch", "column"))
        assert relabelled._event_axis is None


def test_constructor_may_skip_the_hook():
    class Plain(stx.Result):
        def __init__(self, value, status):
            fields = {"value": value, "status": status, "diagnostics": stx.Diagnostics()}
            for name, item in {**fields, "status_axes": ("column",)}.items():
                object.__setattr__(self, name, item)

    r = Plain(np.array([1.0, 2.0]), codes(0, 3))
    assert r._premasked is False and r._event_axis is None
    np.testing.assert_array_equal(stx.values(r), [1.0, NAN])


def test_explicit_distrust_overrides_a_trusted_mask():
    class Distrusting(stx.Result):
        def __post_init__(self, _masked=None):
            super().__post_init__(_masked=False)

    r = Distrusting(np.array([1.0, 2.0]), codes(0, 3), stx.Diagnostics(), _masked=True)
    np.testing.assert_array_equal(stx.values(r), [1.0, NAN])


def test_computed_status_of_a_subclass_is_never_read():
    class Computed(stx.Result):
        @property
        def status(self):
            pytest.fail("evaluated computed status")

    r = object.__new__(Computed)
    for name, value in {"value": np.ones(2), "diagnostics": stx.Diagnostics()}.items():
        object.__setattr__(r, name, value)
    with pytest.raises(TypeError, match="stored status"):
        stx.recover(r, r)


def test_subclass_hook_receives_only_its_own_arguments():
    @dataclass(frozen=True, repr=False)
    class Initial(stx.Result):
        scale: InitVar[float] = 1.0

        def __post_init__(self, scale):
            object.__setattr__(self, "value", self.value * scale)
            super().__post_init__()

    r = Initial(np.ones((2, 2)), codes(0, 0), stx.Diagnostics(), scale=3.0)
    np.testing.assert_array_equal(stx.values(r), np.full((2, 2), 3.0))
    np.testing.assert_array_equal(
        stx.values(replace(r, status=codes(0, 3), scale=2.0)), [[6.0, NAN]] * 2
    )


def copy_with_tag(r, tag):
    clone = copy.copy(r)
    object.__setattr__(clone, "tag", tag)
    return clone


@pytest.mark.torch
@pytest.mark.parametrize(
    "kind",
    [stx.Result, *GENERATED, Forwarded, Public, Extended, Nested, AssignedHooked, PublicHooked],
)
def test_recover_returns_a_subclass_from_a_full_torch_graph(kind):
    torch = pytest.importorskip("torch")
    # Dynamo keeps at most eight specializations of one code object, which the cases share
    # even though each of them compiles its own closure.
    torch.compiler.reset()

    @torch.compile(backend="eager", fullgraph=True)
    def function(value, code):
        bad = kind(value, code, stx.Diagnostics(), status_axes=("column",))
        old = kind(-value, code * 0, stx.Diagnostics(), status_axes=("column",))
        return stx.recover(bad, old)

    saved = function(torch.ones(2, 2), torch.tensor([0, 3]))
    assert type(saved) is kind
    np.testing.assert_array_equal(saved.value.numpy(), [[1.0, -1.0]] * 2)
