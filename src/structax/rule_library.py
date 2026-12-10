"""Assemble the built-in operator rules independently of their consumers."""

from functools import lru_cache

from .functions import rules as function_rules
from .functions.probing import rules as probing_rules
from .rules import core_rules
from .rules.tensor_network import rules as tensor_network_rules
from .rules.tensor_network_ad import rules as tensor_network_ad
from .rules.tensor_network_rewrites import rules as tensor_network_rewrites
from .rules.tensor_rhs import rules as tensor_rhs_rules
from .structures import boundary, tiled
from .structures._semiseparable.rules import rules as semiseparable_rules
from .structures.block_bands.rules import rules as block_banded_rules
from .structures.displacement.rules import rules as displacement_rules
from .structures.hierarchical.rules import rules as hierarchical_rules
from .structures.lti_state_space.rules import rules as lti_ssm_rules
from .structures.sparse_direct import rules as sparse_direct_rules
from .structures.tensor_ops import rules as tensor_ops_rules
from .structures.tensor_trains import rules as tensor_train_rules
from .structures.toeplitz.rules import rules as toeplitz_rules


@lru_cache(maxsize=1)
def library_rules(preconditioning_rules):
    """Share one immutable library with eager builders and the planner."""
    return core_rules.extend(
        *tensor_network_rules,
        *tensor_network_rewrites,
        *tensor_network_ad,
        *tensor_rhs_rules,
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
