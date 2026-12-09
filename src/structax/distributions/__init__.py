"""Multivariate distributions built from Structax operators.

`Gaussian` holds a mean and a covariance or precision operator, or an explicit
affine support, and answers densities, draws, conditioning, marginals,
pushforwards, KL divergences and squared 2-Wasserstein distances through planned
queries. `StudentT` does the same for a scale or inverse-scale operator. Pass
`return_result=True` to a computation to retain its status and diagnostics.

    import structax.distributions as dist

    prior = dist.Gaussian.from_covariance(stx.diag(d, stx.positive_definite))
    posterior = prior.condition(stx.dense(H), y, noise=stx.diag(r, stx.positive_definite))
    log_p = posterior.log_prob(x)
"""

from ..backends import register_kinds
from ._checks import _replace as _replace
from .gaussian import Gaussian
from .student_t import StudentT

__all__ = ["Gaussian", "StudentT"]

register_kinds(Gaussian, StudentT)
