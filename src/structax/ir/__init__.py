"""The program a plan compiles to.

Planning ends in one small data structure, a `Program`: a list of instructions in
static single assignment form, each an operation of `structax.kernels` applied to
earlier values. Everything else about a plan is read from it:

- running it is a short loop that hands each instruction to the backend;
- work shared by several queries appears once, because equal instructions are one
  instruction;
- its cost is the sum of the costs of its instructions;
- `explain`, `stx.factor` and Lean proofs walk the same list.

A rule body is ordinary code written with kernels. The planner calls it once, on
symbolic values, and what it does is recorded as instructions. It is never called
again, so there is nothing to replay and no state outside the program.
"""

from .diagram import Diagram, format_diagram, render_diagram
from .optimize import optimize_program
from .pretty import ProgramText, format_program
from .program import Instruction, Output, Program, Region, Value
from .runtime import run
from .trace import (
    Builder,
    hold,
)
from .trace import ask as ask
from .trace import guard as guard
from .trace import measure as measure
from .trace import norm_witness as norm_witness
from .trace import require as require
from .trace import verify_promise as verify_promise

__all__ = [
    "Diagram",
    "format_diagram",
    "render_diagram",
    "Builder",
    "Instruction",
    "Output",
    "Program",
    "ProgramText",
    "Region",
    "Value",
    "format_program",
    "optimize_program",
    "hold",
    "run",
]
