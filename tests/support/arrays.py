import numpy as np


def native(value, backend):
    if isinstance(value, tuple):
        return tuple(native(x, backend) for x in value)
    if not isinstance(value, np.ndarray):
        return value
    if backend == "torch":
        import torch

        return torch.from_numpy(value.copy())
    if backend == "jax":
        import jax.numpy as jnp

        return jnp.asarray(value)
    return value


def host(value):
    if hasattr(value, "detach"):
        return value.detach().numpy()
    return np.asarray(value)
