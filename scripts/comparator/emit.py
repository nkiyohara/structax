"""Emit the actual candidate in a separate process from the comparator driver."""

from pathlib import Path

import numpy as np

import structax as stx
from structax.interop import lean

ROOT = Path("lean")


def source() -> str:
    with stx.use_backend("numpy"):
        d = stx.diag(np.array([3.0, 7.0]))
        e = stx.diag(np.array([5.0, 8.0]))
        b = np.array([[2.0, 3.0], [4.0, 5.0]])
        queries = stx.solve(d, b), stx.diagonal(stx.inv(d @ e))
        checked = lean.check(stx.plan(queries), lean_root=ROOT, require="bound")
        # Distinct storage and arbitrary entries in the emitted theorems.
        dense = stx.apply(stx.dense(np.eye(2)) @ stx.dense(np.eye(2)), np.ones(2))
        symbolic = stx.apply(stx.dense(np.eye(20)), np.ones(20))
        actions = stx.plan((dense, symbolic))
        typed = lean.check(actions, lean_root=ROOT, require="exact")
        base = stx.diag(np.arange(1.0, 9.0))
        u = stx.dense(np.arange(16.0).reshape(8, 2))
        w = stx.dense(np.arange(16.0).reshape(2, 8))
        update = stx.solve(base + u @ w, np.ones((8, 3)))
        selected = stx.plan(update, limits=stx.Limits(max_dense_entries=4))
        woodbury = lean.check(selected, lean_root=ROOT, require="exact")
        rhs = np.ones((8, 3))
        right = stx.dense(np.arange(16.0).reshape(8, 2).T.copy())
        full = stx.assume(base + u @ right, stx.positive_definite)
        gram = stx.assume(base, stx.positive_definite) + stx.low_rank(np.arange(16.0).reshape(8, 2))

        def pair(a):
            queries = stx.solve(a, rhs), stx.logdet(a)
            selected = stx.plan(queries, limits=stx.Limits(max_dense_entries=4))
            checked = lean.check(selected, lean_root=ROOT, require="exact")
            return checked.source.removeprefix("import Structax.IR.Joint\nimport Lean\n")

        lu_pair = pair(full)
        gram_pair = pair(gram)
    # Project each raw register equality from the same checked two-output program.
    projections = """
theorem composed_action {K : Type} [RCLike K] (A B : Matrix (Fin 2) (Fin 2) K)
    (x : Matrix (Fin 2) (Fin 1) K) : A * (B * x) = A * B * x := by
  let ρ : Env (Val K) inputs :=
    Env.bind (Env.bind (Env.bind (Env.bind (Env.bind (fun r => nomatch r) 0) 0) x) B) A
  exact (checked ρ (fun _ _ => true)).1

theorem symbolic_action {K : Type} [RCLike K] (ρ : Env (Val K) inputs) :
    let M : Matrix (Fin 20) (Fin 20) K := ρ (reg inputs 3)
    let y : Matrix (Fin 20) (Fin 1) K := ρ (reg inputs 4)
    program.run ρ (reg scope 0) = M * y :=
  (checked ρ (fun _ _ => true)).2.2.1
"""
    return (
        "import Structax\n"
        + checked.source
        + "\nnamespace Typed\n"
        + typed.source.removeprefix("import Structax.IR\nimport Lean\n")
        + projections
        + "\nend Typed\n"
        + "\nnamespace Update\n"
        + woodbury.source.removeprefix("import Structax.IR.Woodbury\nimport Lean\n")
        + "\nend Update\n"
        + "\nnamespace LUPair\n"
        + lu_pair
        + "\nend LUPair\n"
        + "\nnamespace GramPair\n"
        + gram_pair
        + "\nend GramPair\n"
    )


if __name__ == "__main__":
    print(source())
