"""Compatibility access to individual update rules during provider migration."""


def __getattr__(name):
    # compat(v0.4)
    if name.startswith("_"):
        raise AttributeError(name)
    from ..provider_rules import legacy, updates

    return updates if name == "rules" else legacy(updates, name)
