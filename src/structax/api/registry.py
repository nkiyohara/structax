"""Default rule assembly above the rule and structure layers."""

from ..functions import matrix_functions
from ..functions.probing import rules as probing_rules
from ..functions.spectral import rules as spectral_decomposition_rules
from ..preconditioning import rules as preconditioning_rules
from ..rules import core_rules
from ..structures import boundary, semiseparable, tiled
from ..structures.block_banded import rules as block_banded_rules
from ..structures.displacement import rules as displacement_rules
from ..structures.hierarchical import rules as hierarchical_rules
from ..structures.lti_ssm import rules as lti_ssm_rules
from ..structures.sparse_direct import rules as sparse_direct_rules
from ..structures.tensor_train import rules as tensor_train_rules
from ..structures.toeplitz import rules as toeplitz_rules

# Assemble structure-specific extensions above the rules and structure layers.

default_rules = core_rules.extend(
    *semiseparable.rules,
    *block_banded_rules,
    *tensor_train_rules,
    *lti_ssm_rules,
    *hierarchical_rules,
    *sparse_direct_rules,
    *spectral_decomposition_rules,
    *matrix_functions.rules,
    *preconditioning_rules,
    *probing_rules,
    *tiled.rules,
    *boundary.rules,
    *displacement_rules,
    *toeplitz_rules,
)


__all__ = ["default_rules"]
