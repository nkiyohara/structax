"""Backend implementations of hierarchical contractions."""


def register_hierarchical(backend, dtype_of):
    """Install hierarchical kernels; operations retain native automatic derivatives."""
    kernels = backend.kernels

    def row_product(a, b):
        return kernels["sum"](a * kernels["conj"](b), axis=-1)

    kernels["hierarchical_row_product"] = row_product
