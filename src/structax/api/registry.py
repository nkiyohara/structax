"""Default rule assembly for public planning and execution."""

from ..functions.matrix_functions.chebyshev import (
    KERNELS as chebyshev_kernels,
)
from ..functions.matrix_functions.taylor import KERNELS as taylor_kernels
from ..functions.pencils import KERNELS as pencils_kernels
from ..functions.spectral.definite_pencils import (
    KERNELS as spectral_definite_pencils_kernels,
)
from ..functions.spectral.krylov import KERNELS as spectral_krylov_kernels
from ..kernels import CORE, Kernels
from ..preconditioning import KERNELS as preconditioning_kernels
from ..preconditioning import rules as preconditioning_rules
from ..rule_library import library_rules
from ..rules.shifted_spectral import KERNELS as shifted_spectral_kernels
from ..structures._semiseparable.mimo import KERNELS as semiseparable_mimo_kernels
from ..structures.displacement.algorithms import (
    KERNELS as displacement_algorithms_kernels,
)
from ..structures.hierarchical.algorithms import (
    KERNELS as hierarchical_algorithms_kernels,
)
from ..structures.lti_state_space.algorithms import (
    KERNELS as lti_state_space_algorithms_kernels,
)
from ..structures.lti_state_space.operators import (
    KERNELS as lti_state_space_operators_kernels,
)
from ..structures.sparse_direct.kernels import KERNELS as sparse_direct_kernels
from ..structures.toeplitz.algorithms import KERNELS as toeplitz_algorithms_kernels
from ..structures.toeplitz.convolution import KERNELS as toeplitz_convolution_kernels

default_kernels = Kernels.compose(
    CORE,
    chebyshev_kernels,
    sparse_direct_kernels,
    taylor_kernels,
    spectral_definite_pencils_kernels,
    spectral_krylov_kernels,
    pencils_kernels,
    shifted_spectral_kernels,
    toeplitz_convolution_kernels,
    toeplitz_algorithms_kernels,
    preconditioning_kernels,
    semiseparable_mimo_kernels,
    displacement_algorithms_kernels,
    hierarchical_algorithms_kernels,
    lti_state_space_operators_kernels,
    lti_state_space_algorithms_kernels,
)

default_rules = library_rules(preconditioning_rules).with_kernels(default_kernels)
"""The built-in rules: what `compute`, `plan` and `factor` use when no `rules=` is
given. Extend them with `default_rules.extend(my_rule)`."""

__all__ = ["default_rules"]
