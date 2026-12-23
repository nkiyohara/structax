"""Independent mathematical providers, composed by the public library."""

# Initialize rules before any provider takes the rules.codecs import lock.
# The rules package itself needs codecs to define Library and Provider.
from .. import rules as _rules  # noqa: F401
