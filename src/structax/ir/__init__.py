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

from .optimize import optimize_program
from .pretty import format_program
from .program import Instruction, Output, Program, Region, Value
from .runtime import run
from .trace import Builder, ask, guard, hold, measure, norm_witness, require, verify_promise

__all__ = [
    "Builder",
    "Instruction",
    "Output",
    "Program",
    "Region",
    "Value",
    "ask",
    "format_program",
    "optimize_program",
    "require",
    "guard",
    "hold",
    "measure",
    "norm_witness",
    "run",
    "verify_promise",
]
