"""Lean source fragments shared by the checked program emitters."""

from collections.abc import Callable

from ...ir import Value

AUDIT_IMPORTS = "import Structax\n"


def checked_imports(*modules: str) -> str:
    imports = "".join(f"import Structax.{module}\n" for module in modules)
    return (
        imports
        + """import Lean

run_cmd IO.println s!"ready with Lean {Lean.versionString}"
"""
    )


def let_body(lines: list[str], result: str) -> str:
    return "\n".join([*lines, f"  {result}"])


def status_reader(lines: list[str], lower: Callable[[Value], str]) -> Callable[[Value], str]:
    """Bind each SSA status once, after its dependencies. The caller validates each term."""
    names: dict[Value, str] = {}

    def read(value: Value) -> str:
        if value not in names:
            term = lower(value)
            name = names[value] = f"s{len(names)}"
            lines.append(f"  let {name} : ℕ := {term}")
        return names[value]

    return read
