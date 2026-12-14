"""Backend-aware array construction and traversal for eager provider calls."""


def time_scan(step, initial, arrays, *, reverse=False):
    """One linear-work recurrence, with a compiled loop on JAX."""
    import jax
    from array_api_compat import array_namespace

    from . import backend_of

    if backend_of(initial).name == "jax":
        return jax.lax.scan(step, initial, arrays, reverse=reverse)
    xp = array_namespace(jax.tree.leaves(initial)[0])
    n = arrays[0].shape[0]
    carry, rows = initial, []
    for i in reversed(range(n)) if reverse else range(n):
        carry, row = step(carry, tuple(a[i] for a in arrays))
        rows.append(row)
    if reverse:
        rows.reverse()
    return carry, jax.tree.map(lambda *xs: xp.stack(xs), *rows)


def concrete_seed(key):
    """Convert a concrete backend key to seed material for a host-side sketch."""
    from numbers import Integral

    import numpy as np
    from array_api_compat import is_jax_array, is_torch_array

    from . import canonical_dtype

    if is_jax_array(key):
        import jax

        canonical_dtype(key, key=True)
        if isinstance(key, jax.core.Tracer):
            raise TypeError("sparse_sketch needs a concrete key when the operator is built")
        return np.asarray(jax.random.key_data(key))
    if is_torch_array(key):
        canonical_dtype(key, key=True)
        return int(key) % (1 << 64)
    if isinstance(key, Integral) and not isinstance(key, (bool, np.bool_)):
        return int(key) % (1 << 64)
    if isinstance(key, np.ndarray) and key.shape == () and key.dtype.kind in "iu":
        return int(key) % (1 << 64)
    raise TypeError("sparse_sketch needs an integer seed or a single backend random key")


def place_sketch(backend, key, buckets, signs):
    """Place both arrays on the key's device without narrowing the indices."""
    import numpy as np
    from array_api_compat import is_jax_array

    if backend.name == "jax":
        import jax

        if buckets.dtype == np.int64 and not jax.config.x64_enabled:
            raise ValueError("JAX needs jax_enable_x64 for sketch buckets beyond 32 bits")
        device = key.sharding if is_jax_array(key) else None
        buckets, signs = jax.device_put((buckets, signs), device=device)
    elif backend.name == "torch":
        import torch

        device = getattr(key, "device", None)
        buckets = torch.as_tensor(buckets, device=device)
        signs = torch.as_tensor(signs, device=device)
    return buckets, signs
