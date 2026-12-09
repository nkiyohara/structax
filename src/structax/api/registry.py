"""Default rule assembly above the rule and structure layers."""

from ..functions import rules as function_rules
from ..functions.probing import rules as probing_rules
from ..preconditioning import rules as preconditioning_rules
from ..rules import core_rules
from ..rules.network_rewrites import rules as network_rewrites
from ..structures import boundary, tiled
from ..structures.block_bands.rules import rules as block_banded_rules
from ..structures.displacement.rules import rules as displacement_rules
from ..structures.hierarchical.rules import rules as hierarchical_rules
from ..structures.lti_state_space.rules import rules as lti_ssm_rules
from ..structures.semiseparable.rules import rules as semiseparable_rules
from ..structures.sparse_direct import rules as sparse_direct_rules
from ..structures.tensor_ops import rules as tensor_ops_rules
from ..structures.tensor_trains import rules as tensor_train_rules
from ..structures.toeplitz.rules import rules as toeplitz_rules

# Assemble structure-specific extensions above the rules and structure layers.

default_rules = core_rules.extend(
    *network_rewrites,
    *semiseparable_rules,
    *block_banded_rules,
    *tensor_train_rules,
    *tensor_ops_rules,
    *lti_ssm_rules,
    *hierarchical_rules,
    *sparse_direct_rules,
    *function_rules,
    *preconditioning_rules,
    *probing_rules,
    *tiled.rules,
    *boundary.rules,
    *displacement_rules,
    *toeplitz_rules,
)


__all__ = ["default_rules"]
