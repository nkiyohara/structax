"""The one assembly point for the installed library."""

from .. import functions, preconditioning
from ..families import (
    banded,
    block,
    block_banded,
    chain,
    dense,
    diagonal,
    displacement,
    fourier,
    hierarchical,
    kronecker,
    low_rank,
    lti_state_space,
    orthonormal,
    permutation,
    selection,
    semiseparable,
    sketch,
    sparse,
    symplectic,
    tensor_network,
    tensor_train,
    tiled,
    toeplitz,
    triangular,
    wavelet,
)
from ..families.graph import family_providers, integration, manifest
from ..generic import catalog
from ..integrations import selected_diagonal
from ..preconditioning import policy
from ..rules.codecs import Codecs
from ..rules.library import Library, Provider


def _provider(name, rules, kernels, codecs):
    spec = manifest()["providers"][name]
    return Provider(
        f"structax.{name}", spec["version"], rules, kernels, codecs, tuple(spec["requires"].items())
    )


generic_provider = _provider("generic", catalog.RULES, catalog.KERNELS, catalog.CODECS)
function_provider = _provider("functions", functions.RULES, functions.KERNELS, functions.CODECS)
providers = family_providers(
    banded,
    block,
    block_banded,
    chain,
    dense,
    diagonal,
    displacement,
    fourier,
    hierarchical,
    kronecker,
    low_rank,
    lti_state_space,
    orthonormal,
    permutation,
    selection,
    semiseparable,
    sketch,
    sparse,
    symplectic,
    tensor_network,
    tensor_train,
    tiled,
    toeplitz,
    triangular,
    wavelet,
)

default_library = Library.compose(
    generic_provider,
    *providers.values(),
    integration(selected_diagonal),
    function_provider,
    _provider(
        "preconditioning",
        (*preconditioning.rules, *policy.AUTOMATIC),
        preconditioning.KERNELS,
        Codecs(),
    ),
)
default_rules = default_library.rules
default_codecs = default_library.codecs


def family_library(*names, integrations=()):
    """Compose the common query vocabulary and the named prerequisite closures."""
    from ..families.graph import closure

    requires = {n: spec["requires"] for n, spec in manifest()["families"].items()}
    return Library.compose(
        generic_provider,
        *(providers[n] for n in closure(requires, *names)),
        *(integration(m) for m in integrations),
    )
