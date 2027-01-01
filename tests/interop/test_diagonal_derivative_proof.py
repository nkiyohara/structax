from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.interop import lean

ROOT = Path(__file__).resolve().parents[2] / "lean"


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_checked_diagonal_solve_only_claims_forward_values(mode):
    d = np.array([2.0, 3.0])
    with stx.use_backend("numpy"):
        query = stx.solve(stx.diag(d), np.ones((2, 1)))
        plan = stx.plan(query, optimize="joint", wrt=(d,))
        assert plan.objective.mask == (0,)
        assert plan._derivative_program(mode).body
        with pytest.raises(TypeError, match="derivative"):
            lean.check(plan, lean_root=ROOT, derivative=mode)
        with pytest.raises(TypeError, match="derivative"):
            lean.plan(query, lean_root=ROOT, derivative=mode)
