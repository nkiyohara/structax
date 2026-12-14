"""Public checkpoint contracts and the installed library's selected records."""

from ..api.defaults import default_codecs as default_codecs
from ..rules.codecs import Codec as Codec
from ..rules.codecs import Codecs as Codecs
from ..rules.codecs import codec as codec
from ..rules.codecs import qualified_name as qualified_name


def operator_records():
    return default_codecs.records
