# Lean proofs

Every rule in Structax states one identity of linear algebra, and every one of the 797
default rules cites a theorem in [Lean 4](https://lean-lang.org) for it: 782 cite one of
the 529 theorems in the Structax library under `lean/`, and 15 cite a lemma of Mathlib
directly. The library is built on Mathlib, covers real and complex matrices, and has no
`sorry`, no `admit` and no new axioms. CI builds it on every change.

- Leonardo de Moura and Sebastian Ullrich, *The Lean 4 Theorem Prover and Programming
  Language*, CADE 2021. [doi:10.1007/978-3-030-79876-5_37](https://doi.org/10.1007/978-3-030-79876-5_37)
- The mathlib Community, *The Lean Mathematical Library*, CPP 2020.
  [doi:10.1145/3372885.3373824](https://doi.org/10.1145/3372885.3373824)

## The library

[`structax.interop.lean.theorems`][structax.interop.lean.theorems] lists the theorems the library declares. The examples
on this page run from a checkout of the repository, where `lean/` is the library.

```python
from pathlib import Path

from structax.interop import lean

print(len(lean.theorems(Path("lean"))))
```

```text
529
```

## The theorems behind a plan

[`plan.rules_used`][structax.api.Plan.rules_used] gives each rule of a plan with its theorem and its published source.
[`stx.explain`][structax.explain] prints the same names under the rule tree.

```python
import jax
import jax.numpy as jnp
import numpy as np

import structax as stx

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(2)
a = rng.standard_normal((4, 4))
K = stx.dense(jnp.asarray(a @ a.T + np.eye(4)), stx.positive_definite)

plan = stx.plan((stx.solve(K, jnp.ones(4)), stx.logdet(K)))
for rule in plan.rules_used:
    print(f"{rule.name:18} {rule.proof:34} {rule.reference or ''}".rstrip())
```

```text
through_a_form     Structax.Closure.through_a_form
cholesky           Structax.Dense.cholesky            Golub & Van Loan, Matrix Computations, 4th ed., §4.2
apply_product      Structax.Closure.mul_mulVec
solve_triangular   Structax.Closure.solve_triangular  Golub & Van Loan, §3.1
logdet_congruent   Structax.Closure.inertia
logabsdet_leaf     Structax.Closure.logabsdet_leaf
```

## A plan as Lean source

[`lean.proof(plan, Path("lean"))`][structax.interop.lean.proof] writes Lean source for a plan. It has a `#check` for
each library theorem that the plan's rules cite. For the rewrites it supports, which are
Woodbury, block LDU and the algebraic simplifications, it also states the identity for
the matrices and shapes of your problem and proves it from the library theorem.

```python
from pathlib import Path

import jax.numpy as jnp

import structax as stx
from structax.interop import lean

d, U = jnp.arange(1.0, 7.0), jnp.arange(12.0).reshape(6, 2) / 12
K = stx.diag(d, stx.positive_definite) + stx.low_rank(U)
plan = stx.plan((stx.solve(K, jnp.ones(6)), stx.logdet(K)))
proof = lean.proof(plan, Path("lean"))
print(len(proof.theorems), "theorems cited")
print(proof.source.split("open scoped Matrix\n\n")[1].split(" :=")[0])
```

```text
16 theorems cited
theorem woodbury_step_1 {𝕜 : Type} [RCLike 𝕜] (x0 : Fin 6 → 𝕜) (x1 : Matrix (Fin 6) (Fin 2) 𝕜)
    (hA : IsUnit (Matrix.diagonal x0))
    (hcore : IsUnit (1 + (Matrix.conjTranspose x1) * (Matrix.diagonal x0)⁻¹ * x1 * (1 : Matrix (Fin 2) (Fin 2) 𝕜))) :
    (((Matrix.diagonal x0) + (x1 * (Matrix.conjTranspose x1)))⁻¹) =
      (((Matrix.diagonal x0)⁻¹) + ((-1 : 𝕜) • (((Matrix.diagonal x0)⁻¹) * x1 * (((1 : Matrix (Fin 2) (Fin 2) 𝕜) + ((Matrix.conjTranspose x1) * ((Matrix.diagonal x0)⁻¹) * x1))⁻¹) * (Matrix.conjTranspose x1) * ((Matrix.diagonal x0)⁻¹))))
```

`woodbury_step_1` is the Woodbury identity for this K: `x0` is the diagonal of length 6
and `x1` the 6 × 2 factor. Its hypotheses `hA` and `hcore` say that the diagonal and the
2 × 2 core are invertible. Save `proof.source` in a file and check it from the `lean/`
directory with `lake env lean FILE`.

The other fields of the result say what the source leaves out.

| Field | Contents |
|---|---|
| `theorems` | The library theorems the plan's rules cite |
| `missing` | The rules of the plan whose theorem is not in the library |
| `validations` | Each instantiated theorem, with its hypotheses and the run-time check that supports each one |
| `unvalidated` | The rules of the plan with no instantiated theorem |
| `trusted` | What the result still rests on: the Python translation of operators and the numerical kernels |

```python
from pathlib import Path

import jax.numpy as jnp

import structax as stx
from structax.interop import lean

K = stx.diag(jnp.arange(1.0, 7.0)) + stx.low_rank(jnp.arange(12.0).reshape(6, 2) / 12)
plan = stx.plan((stx.solve(K, jnp.ones(6)), stx.slogdet(K)), limits=stx.Limits(form=4))
proof = lean.proof(plan, Path("lean"))
for validation in proof.validations:
    print(validation.declaration, [premise.name for premise in validation.premises])
print(proof.missing)
```

```text
woodbury_step_1 ['hA', 'hcore']
()
```

## What is not proved yet

A theorem for each rule says that each step is a true identity. A proof of a whole plan,
composed from the theorems of its rules, is not done yet, and the numerical kernels and
the translation from Python operators to Lean matrices are trusted rather than proved.
