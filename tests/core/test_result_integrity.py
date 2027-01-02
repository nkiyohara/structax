"""A failed status stays visible through reductions, `python -O` and `dataclasses.replace`."""

import copy
import copyreg
import io
import pickle
import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import structax as stx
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
        with pytest.raises(AttributeError, match="constructor argument"):
            object.__setattr__(r, "_masked", True)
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
        ((2, 2), 0, None),
        ((3, 2), 0, None),
        ((3, 2, 2), 1, None),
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
    if roles is not None:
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
