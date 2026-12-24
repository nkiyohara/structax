"""Public checkpoint contracts and the installed library's selected records."""

from ..rules.codecs import Codec as Codec
from ..rules.codecs import Codecs as Codecs
from ..rules.codecs import codec as codec
from ..rules.codecs import qualified_name as qualified_name


def selected_codecs(rules) -> Codecs:
    """Bare rules inherit installed records. Explicit provider selections stay closed."""
    if rules is not None and rules.codecs is not None:
        return rules.codecs
    from ..api.defaults import default_rules

    assert default_rules.codecs is not None
    return default_rules.codecs
