from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import structax as stx
from structax.calculus.tangents import apply_tangent
from structax.interop import lean
from structax.ir import format_program

ROOT = Path(__file__).resolve().parents[2] / "lean"


def _action(rules=stx.api.default_rules):
    d = np.array([2.0, 3.0])
    return stx.plan(stx.diag(d) @ np.ones(2), optimize="joint", wrt=(d,), rules=rules)


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_audit_records_actual_inputs(mode):
    with stx.use_backend("numpy"):
        plan = _action()
        proof = lean.prove(plan, derivative=mode)
        audit = proof.derivative
        assert audit.mode == mode
        assert "HasFDerivAt" in proof.source
        assert audit.active_slots == (0, 1)
        assert audit.priced_slots == (0,)
        assert audit.program == format_program(plan._derivative_program(mode), show_checks=True)
        assert audit.agreement == (f"plan_certificate_0_{mode}",)
        assert audit.differentiability == "Structax.Diagonal.action_derivative"
        assert audit.premises
        with pytest.raises(stx.Unsupported, match="differentiability"):
            lean.prove(plan).check_derivative(ROOT)
        with pytest.raises(stx.Unsupported, match="second-order"):
            lean.prove(plan, derivative="hvp")


@pytest.mark.slow
def test_diagonal_derivative_rejects_wrong_tangent():
    def doubled(query, value, d):
        return 2 * apply_tangent.body(query, value, d)

    changed = replace(apply_tangent, body=doubled)
    rules = stx.api.default_rules.without(changed.name).extend(changed)
    with stx.use_backend("numpy"):
        good = _action()
        bad = _action(rules)
        for mode in ("forward", "reverse"):
            assert lean.prove(good, derivative=mode).check_derivative(ROOT).mode == mode
        assert lean.prove(bad).check(ROOT) == {0: "plan_certificate_0"}
        wrong = lean.prove(bad, derivative="forward")
        exported = lean.prove(good, derivative="forward")
        with pytest.raises(ValueError, match="exported program"):
            replace(exported, derivative=wrong.derivative).check_derivative(ROOT)
        graft = replace(exported.derivative, agreement=())
        with pytest.raises(ValueError, match="program agreement"):
            replace(lean.prove(good), derivative=graft).check_derivative(ROOT)
        assert wrong.derivative.agreement == ("plan_certificate_0_forward",)
        with pytest.raises(ValueError, match="unsolved goals"):
            wrong.check_derivative(ROOT)
