"""Array conversions and numerical assertions shared by backend tests."""

import numpy as np

from structax import Result


def to_backend_array(value, backend_name):
    """Convert array leaves while preserving nested storage tuples and metadata."""
    if isinstance(value, tuple):
        return tuple(to_backend_array(item, backend_name) for item in value)
    if not isinstance(value, (np.ndarray, np.generic, list, bool, int, float, complex)):
        return value
    if backend_name == "torch":
        import torch

        return torch.from_numpy(np.array(value, copy=True))
    if backend_name == "jax":
        import jax.numpy as jnp

        return jnp.asarray(value)
    return np.asarray(value)


def to_host_array(value):
    if hasattr(value, "detach"):
        return value.resolve_conj().resolve_neg().detach().cpu().numpy()
    return np.asarray(value)


def assert_close(actual, expected, *, rtol, atol):
    if isinstance(actual, tuple):
        for item, reference in zip(actual, expected, strict=True):
            assert_close(item, reference, rtol=rtol, atol=atol)
    else:
        np.testing.assert_allclose(
            to_host_array(actual), to_host_array(expected), rtol=rtol, atol=atol
        )


def assert_ok_value(result, expected, *, rtol, atol):
    assert isinstance(result, Result)
    assert np.all(to_host_array(result.ok)), result.status
    assert_close(result.value, expected, rtol=rtol, atol=atol)
