"""Symplectic provider."""

from ...kernels import Kernels
from ...operators import SymplecticForm as SymplecticForm
from ...operators import symplectic_form as symplectic_form
from ...rules.codecs import Codecs
from . import laws

RULES = laws.rules
KERNELS = Kernels()
CODECS = Codecs(builtin=(SymplecticForm,), plan_types=())
