"""Compatibility registry for selection, low-rank and norm rules."""

from . import lowrank, norms, selection

rules = selection.rules + lowrank.rules + norms.rules
