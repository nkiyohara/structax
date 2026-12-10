module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.FieldSimp

public section

/-! # Balanced diagonal scaling and the anchored marginal Jacobian -/

variable {m n : Type*}

/-- Reciprocal changes of scale cancel entrywise and hence preserve both marginals. -/
theorem Structax.MatrixScaling.gauge {α : ℝ} (hα : α ≠ 0)
    (u : m → ℝ) (K : m → n → ℝ) (v : n → ℝ) (i : m) (j : n) :
    (α * u i) * K i j * (α⁻¹ * v j) = u i * K i j * v j := by
  field_simp

/-- With one column potential anchored, the two linearized marginal actions
have a strictly positive joint quadratic form on every nonzero direction. -/
theorem Structax.MatrixScaling.anchored_posDef [Fintype m] [Nonempty m] [Fintype n]
    (P : m → n → ℝ) (hP : ∀ i j, 0 < P i j)
    (f : m → ℝ) (g : n → ℝ) (anchor : n) (hg : g anchor = 0)
    (h : f ≠ 0 ∨ g ≠ 0) :
    0 < (∑ i, f i * ∑ j, P i j * (f i + g j)) +
        (∑ j, g j * ∑ i, P i j * (f i + g j)) := by
  classical
  have hex : ∃ i j, f i + g j ≠ 0 := by
    by_contra! hz
    have hf : f = 0 := funext fun i ↦ by simpa [hg] using hz i anchor
    have hzero : g = 0 := funext fun j ↦ by
      simpa [hf] using hz (Classical.arbitrary m) j
    exact h.elim (· hf) (· hzero)
  obtain ⟨i, j, hij⟩ := hex
  have hn (a : m) (b : n) : 0 ≤ P a b * (f a + g b)^2 :=
    mul_nonneg (hP a b).le (sq_nonneg _)
  have hp : 0 < ∑ a, ∑ b, P a b * (f a + g b)^2 := by
    refine Finset.sum_pos' (fun a _ ↦ Finset.sum_nonneg fun b _ ↦ hn a b) ?_
    refine ⟨i, Finset.mem_univ _, Finset.sum_pos' (fun b _ ↦ hn i b) ?_⟩
    exact ⟨j, Finset.mem_univ _, mul_pos (hP i j) (sq_pos_of_ne_zero hij)⟩
  convert hp using 1
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm (f := fun j i ↦ g j * (P i j * (f i + g j))),
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro a _
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro b _
  ring

/-- The homogeneous marginal equations have only the zero anchored solution. -/
theorem Structax.MatrixScaling.anchored_injective [Fintype m] [Nonempty m] [Fintype n]
    (P : m → n → ℝ) (hP : ∀ i j, 0 < P i j)
    (f : m → ℝ) (g : n → ℝ) (anchor : n) (hg : g anchor = 0)
    (hr : ∀ i, ∑ j, P i j * (f i + g j) = 0)
    (hc : ∀ j, j ≠ anchor → ∑ i, P i j * (f i + g j) = 0) :
    f = 0 ∧ g = 0 := by
  by_contra! h
  have hn : f ≠ 0 ∨ g ≠ 0 := by
    by_cases hf : f = 0
    · exact Or.inr (h hf)
    · exact Or.inl hf
  have hp := Structax.MatrixScaling.anchored_posDef P hP f g anchor hg hn
  have hz (j : n) : g j * ∑ i, P i j * (f i + g j) = 0 := by
    by_cases hj : j = anchor
    · simp [hj, hg]
    · simp [hc j hj]
  simp [hr, hz] at hp
