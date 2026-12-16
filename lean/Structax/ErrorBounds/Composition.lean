module

public import Structax.CheckedProduct
public import Structax.ErrorBounds.TwoSided
import all Structax.CheckedProduct

@[expose] public section

/-!
# Budgets of composite operators

A `Budget` collects what a rule needs to know about an exact operator and the
approximation that a program observed: `NormBounds` of the exact operator and both sides
of the error. Stability evidence stays in its own argument. Each rule consumes budgets of
its operands and returns one for the result. A tree of rule applications is therefore
a tree of these definitions, with no separate syntax to interpret.

`CheckedProduct.Budget` keeps its meaning. `comp_extends_product` proves that the rule
for products returns the same two numbers.
-/

namespace Structax.ErrorBounds.Composition

open Stability
open scoped InnerProduct

section Operators

variable {𝕜 E F G : Type*} [RCLike 𝕜]
variable [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
variable [NormedAddCommGroup F] [InnerProductSpace 𝕜 F]
variable [NormedAddCommGroup G] [InnerProductSpace 𝕜 G]

/-- Both sides of the distance between an exact operator and its approximation. -/
structure ErrorEnclosure (A a : E →L[𝕜] F) where
  lower : ℝ
  upper : ℝ
  lower_le : lower ≤ ‖a - A‖
  le_upper : ‖a - A‖ ≤ upper

structure Budget (A a : E →L[𝕜] F) where
  norm : NormBounds A
  error : ErrorEnclosure A a

/-- The error of an operation against its observed operands adds to what they carry.
The lower side is the part that neither of the two errors can cancel. -/
def ErrorEnclosure.observe {A a out : E →L[𝕜] F} (e : ErrorEnclosure A a)
    (l : ErrorEnclosure a out) : ErrorEnclosure A out where
  lower := max (l.lower - e.upper) (e.lower - l.upper)
  upper := l.upper + e.upper
  lower_le := by
    have hl : ‖out - a‖ ≤ ‖out - A‖ + ‖a - A‖ := by
      rw [← sub_sub_sub_cancel_right out a A]; exact norm_sub_le _ _
    have he : ‖a - A‖ ≤ ‖out - A‖ + ‖out - a‖ := by
      rw [← sub_sub_sub_cancel_left A a out]
      exact norm_sub_le _ _
    exact max_le (by linarith [l.lower_le, e.le_upper]) (by linarith [e.lower_le, l.le_upper])
  le_upper := (norm_sub_le_norm_sub_add_norm_sub _ a _).trans (add_le_add l.le_upper e.le_upper)

def Budget.observe {A a out : E →L[𝕜] F} (p : Budget A a) (l : ErrorEnclosure a out) :
    Budget A out := ⟨p.norm, p.error.observe l⟩

/-- `ErrorBounds.product` for operators between different spaces. -/
theorem comp_error {A a : F →L[𝕜] G} {B b : E →L[𝕜] F} {u v e f : ℝ} (hu : ‖A‖ ≤ u)
    (hv : ‖B‖ ≤ v) (he : ‖a - A‖ ≤ e) (hf : ‖b - B‖ ≤ f) :
    ‖a ∘L b - A ∘L B‖ ≤ e * v + u * f + e * f := by
  have hb : ‖b‖ ≤ v + f := by simpa using (norm_add_le B (b - B)).trans (add_le_add hv hf)
  have split : a ∘L b - A ∘L B = (a - A) ∘L b + A ∘L (b - B) := by
    rw [ContinuousLinearMap.sub_comp, ContinuousLinearMap.comp_sub, sub_add_sub_cancel]
  rw [split]
  calc ‖(a - A) ∘L b + A ∘L (b - B)‖ ≤ ‖a - A‖ * ‖b‖ + ‖A‖ * ‖b - B‖ :=
        (norm_add_le _ _).trans (add_le_add (ContinuousLinearMap.opNorm_comp_le _ _)
          (ContinuousLinearMap.opNorm_comp_le _ _))
    _ ≤ e * (v + f) + u * f := add_le_add
        (mul_le_mul he hb (norm_nonneg _) ((norm_nonneg _).trans he))
        (mul_le_mul hu hf (norm_nonneg _) ((norm_nonneg _).trans hu))
    _ = _ := by ring

/-- The lower norm bound needs stability evidence for the left factor. The trivial
evidence with `lower = 0` is always available and gives the lower bound zero. -/
def Budget.comp {A a : F →L[𝕜] G} {B b : E →L[𝕜] F} (p : Budget A a) (S : MinSingular A)
    (q : Budget B b) : Budget (A ∘L B) (a ∘L b) where
  norm := {
    lower := S.lower * q.norm.lower
    upper := p.norm.upper * q.norm.upper
    nonneg := mul_nonneg S.nonneg q.norm.nonneg
    lower_le := comp_norm_ge S.nonneg S.bound q.norm.lower_le
    le_upper := (ContinuousLinearMap.opNorm_comp_le _ _).trans
      (mul_le_mul p.norm.le_upper q.norm.le_upper (norm_nonneg _) p.norm.upper_nonneg) }
  error := {
    lower := 0
    upper := p.error.upper * q.norm.upper + p.norm.upper * q.error.upper +
      p.error.upper * q.error.upper
    lower_le := norm_nonneg _
    le_upper := comp_error p.norm.le_upper q.norm.le_upper p.error.le_upper q.error.le_upper }

/-- The frozen rule for an observed product is the upper half of this one. -/
theorem comp_extends_product {A a B b out : E →L[𝕜] E} (p : Budget A a) (S : MinSingular A)
    (q : Budget B b) (l : ErrorEnclosure (a ∘L b) out) :
    (⟨((p.comp S q).observe l).norm.upper, ((p.comp S q).observe l).error.upper⟩ :
        CheckedProduct.Budget) =
      CheckedProduct.Budget.mul ⟨p.norm.upper, p.error.upper⟩ ⟨q.norm.upper, q.error.upper⟩
        l.upper := by
  unfold CheckedProduct.Budget.mul
  rfl

/-- The stability of `D` is the lower norm bound of the update as well. -/
noncomputable def Budget.lowRank [CompleteSpace E] [CompleteSpace F] [Nontrivial E]
    {D d : E →L[𝕜] E} {U u : F →L[𝕜] E} (p : Budget D d) (C : Coercivity D) (q : Budget U u) :
    Budget (D + U ∘L U†) (d + u ∘L u†) where
  norm := {
    lower := max 0 C.lower
    upper := p.norm.upper + q.norm.upper * q.norm.upper
    nonneg := le_max_left _ _
    lower_le := max_le (norm_nonneg _)
      (stable_le_norm (coercive_stable (lowrank_coercive C.bound U)))
    le_upper := lowrank_norm_le p.norm.le_upper q.norm.le_upper }
  error := {
    lower := 0
    upper := p.error.upper + (q.error.upper * q.norm.upper + q.norm.upper * q.error.upper +
      q.error.upper * q.error.upper)
    lower_le := norm_nonneg _
    le_upper := by
      have hU : ‖U†‖ ≤ q.norm.upper := by
        rw [LinearIsometryEquiv.norm_map]; exact q.norm.le_upper
      have hu : ‖u† - U†‖ ≤ q.error.upper := by
        rw [← map_sub, LinearIsometryEquiv.norm_map]; exact q.error.le_upper
      rw [add_sub_add_comm]
      exact (norm_add_le _ _).trans
        (add_le_add p.error.le_upper (comp_error q.norm.le_upper hU q.error.le_upper hu)) }

end Operators

/-! ## Stability evidence -/

section Stable

variable {𝕜 E F G : Type*} [RCLike 𝕜]
variable [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
variable [NormedAddCommGroup F] [InnerProductSpace 𝕜 F]
variable [NormedAddCommGroup G] [InnerProductSpace 𝕜 G]

def coercivityToStability {A : E →L[𝕜] E} (C : Coercivity A) (h : 0 ≤ C.lower) :
    MinSingular A := ⟨C.lower, h, coercive_stable C.bound⟩

def compStability {A : F →L[𝕜] G} {B : E →L[𝕜] F} (S : MinSingular A) (T : MinSingular B) :
    MinSingular (A ∘L B) :=
  ⟨S.lower * T.lower, mul_nonneg S.nonneg T.nonneg, comp_stable S.nonneg S.bound T.bound⟩

def lowRankCoercivity [CompleteSpace E] [CompleteSpace F] {D : E →L[𝕜] E} (C : Coercivity D)
    (U : F →L[𝕜] E) : Coercivity (D + U ∘L U†) := ⟨C.lower, lowrank_coercive C.bound U⟩

end Stable

/-! ## Blocks and Kronecker products -/

section Matrices

open Matrix
open scoped Kronecker

variable {𝕜 : Type*} [RCLike 𝕜]
variable {m n p q : Type*} [Fintype m] [Fintype n] [Fintype p] [Fintype q]
variable [DecidableEq m] [DecidableEq n] [DecidableEq p] [DecidableEq q]

section Block

variable {o : Type*} [Fintype o] [DecidableEq o] [Nonempty o] {r c : o → Type*}
variable [∀ k, Fintype (r k)] [∀ k, Fintype (c k)] [∀ k, DecidableEq (c k)]

/-- The largest lower side and the largest upper side bound the largest of the norms. -/
theorem block_enclosure {A : ∀ k, Matrix (r k) (c k) 𝕜} {lo hi : o → ℝ}
    (h : ∀ k, ‖op (A k)‖ ∈ Set.Icc (lo k) (hi k)) :
    ‖op (blockDiagonal' A)‖ ∈ Set.Icc (Finset.univ.sup' Finset.univ_nonempty lo)
      (Finset.univ.sup' Finset.univ_nonempty hi) := by
  have top (k : o) : ‖op (A k)‖ ≤ Finset.univ.sup' Finset.univ_nonempty hi :=
    (h k).2.trans (Finset.le_sup' hi (Finset.mem_univ k))
  exact ⟨Finset.sup'_le _ _ fun k _ => (h k).1.trans (block_norm_ge A k),
    block_norm_le ((norm_nonneg _).trans (top (Classical.arbitrary o))) top⟩

noncomputable def Budget.block {A a : ∀ k, Matrix (r k) (c k) 𝕜}
    (P : ∀ k, Budget (op (A k)) (op (a k))) :
    Budget (op (blockDiagonal' A)) (op (blockDiagonal' a)) where
  norm := {
    lower := Finset.univ.sup' Finset.univ_nonempty fun k => (P k).norm.lower
    upper := Finset.univ.sup' Finset.univ_nonempty fun k => (P k).norm.upper
    nonneg := (P (Classical.arbitrary o)).norm.nonneg.trans
      (Finset.le_sup' (fun k => (P k).norm.lower) (Finset.mem_univ _))
    lower_le := (block_enclosure fun k => ⟨(P k).norm.lower_le, (P k).norm.le_upper⟩).1
    le_upper := (block_enclosure fun k => ⟨(P k).norm.lower_le, (P k).norm.le_upper⟩).2 }
  error := by
    have h := block_enclosure (A := fun k => a k - A k) (lo := fun k => (P k).error.lower)
      (hi := fun k => (P k).error.upper) fun k => by
        rw [op_sub]; exact ⟨(P k).error.lower_le, (P k).error.le_upper⟩
    have e : op (blockDiagonal' fun k => a k - A k) =
        op (blockDiagonal' a) - op (blockDiagonal' A) := by
      rw [← op_sub, ← blockDiagonal'_sub]; rfl
    rw [e] at h
    exact ⟨_, _, h.1, h.2⟩

noncomputable def blockStability {A : ∀ k, Matrix (r k) (c k) 𝕜}
    (S : ∀ k, MinSingular (op (A k))) : MinSingular (op (blockDiagonal' A)) := by
  have h : 0 ≤ Finset.univ.inf' Finset.univ_nonempty fun k => (S k).lower :=
    Finset.le_inf' _ _ fun k _ => (S k).nonneg
  exact ⟨_, h, block_stable h fun k z => (mul_le_mul_of_nonneg_right
    (Finset.inf'_le _ (Finset.mem_univ k)) (norm_nonneg _)).trans ((S k).bound z)⟩

noncomputable def blockCoercivity {A : ∀ k, Matrix (c k) (c k) 𝕜}
    (C : ∀ k, Coercivity (op (A k))) : Coercivity (op (blockDiagonal' A)) :=
  ⟨Finset.univ.inf' Finset.univ_nonempty fun k => (C k).lower,
    block_coercive fun k z => (mul_le_mul_of_nonneg_right
      (Finset.inf'_le _ (Finset.mem_univ k)) (by positivity)).trans ((C k).bound z)⟩

end Block

noncomputable def Budget.kron {A a : Matrix m n 𝕜} {B b : Matrix p q 𝕜}
    (P : Budget (op A) (op a)) (Q : Budget (op B) (op b)) :
    Budget (op (A ⊗ₖ B)) (op (a ⊗ₖ b)) where
  norm := {
    lower := P.norm.lower * Q.norm.lower
    upper := P.norm.upper * Q.norm.upper
    nonneg := mul_nonneg P.norm.nonneg Q.norm.nonneg
    lower_le := by
      rw [kron_norm]
      exact mul_le_mul P.norm.lower_le Q.norm.lower_le Q.norm.nonneg (norm_nonneg _)
    le_upper := by
      rw [kron_norm]
      exact mul_le_mul P.norm.le_upper Q.norm.le_upper (norm_nonneg _) P.norm.upper_nonneg }
  error := {
    lower := 0
    upper := P.error.upper * Q.norm.upper + P.norm.upper * Q.error.upper +
      P.error.upper * Q.error.upper
    lower_le := norm_nonneg _
    le_upper := by
      have split : a ⊗ₖ b - A ⊗ₖ B = (a - A) ⊗ₖ b + A ⊗ₖ (b - B) := by
        ext ⟨i, j⟩ ⟨k, l⟩
        simp only [Matrix.sub_apply, Matrix.add_apply, kronecker_apply]
        ring
      have hb : ‖op b‖ ≤ Q.norm.upper + Q.error.upper := by
        simpa using (norm_add_le (op B) (op b - op B)).trans
          (add_le_add Q.norm.le_upper Q.error.le_upper)
      have he := P.error.le_upper
      have hf := Q.error.le_upper
      rw [← op_sub] at he hf
      rw [← op_sub, split, op_add]
      calc ‖op ((a - A) ⊗ₖ b) + op (A ⊗ₖ (b - B))‖
          ≤ ‖op (a - A)‖ * ‖op b‖ + ‖op A‖ * ‖op (b - B)‖ := by
            rw [← kron_norm, ← kron_norm]; exact norm_add_le _ _
        _ ≤ P.error.upper * (Q.norm.upper + Q.error.upper) + P.norm.upper * Q.error.upper :=
          add_le_add (mul_le_mul he hb (norm_nonneg _) ((norm_nonneg _).trans he))
            (mul_le_mul P.norm.le_upper hf (norm_nonneg _) P.norm.upper_nonneg)
        _ = _ := by ring }

def kronStability {A : Matrix m n 𝕜} {B : Matrix p q 𝕜} (S : MinSingular (op A))
    (T : MinSingular (op B)) : MinSingular (op (A ⊗ₖ B)) :=
  ⟨S.lower * T.lower, mul_nonneg S.nonneg T.nonneg, kron_stable S.nonneg T.nonneg S.bound T.bound⟩

def kronCoercivity {A : Matrix n n 𝕜} {B : Matrix q q 𝕜} (hA : A.IsHermitian)
    (hB : B.IsHermitian) (C : Coercivity (op A)) (D : Coercivity (op B)) (hC : 0 ≤ C.lower)
    (hD : 0 ≤ D.lower) : Coercivity (op (A ⊗ₖ B)) :=
  ⟨C.lower * D.lower, kron_coercive hA hB hC hD C.bound D.bound⟩

/-- A Kronecker sum. -/
abbrev kronSum (A : Matrix n n 𝕜) (B : Matrix q q 𝕜) : Matrix (n × q) (n × q) 𝕜 :=
  A ⊗ₖ (1 : Matrix q q 𝕜) + (1 : Matrix n n 𝕜) ⊗ₖ B

def kronSumCoercivity {A : Matrix n n 𝕜} {B : Matrix q q 𝕜} (C : Coercivity (op A))
    (D : Coercivity (op B)) : Coercivity (op (kronSum A B)) :=
  ⟨C.lower + D.lower, kron_sum_coercive C.bound D.bound⟩

noncomputable def Budget.kronSum [Nonempty n] [Nonempty q] {A a : Matrix n n 𝕜}
    {B b : Matrix q q 𝕜} (P : Budget (op A) (op a)) (Q : Budget (op B) (op b))
    (C : Coercivity (op (Composition.kronSum A B))) :
    Budget (op (Composition.kronSum A B)) (op (Composition.kronSum a b)) where
  norm := {
    lower := max 0 C.lower
    upper := P.norm.upper + Q.norm.upper
    nonneg := le_max_left _ _
    lower_le := max_le (norm_nonneg _) (stable_le_norm (coercive_stable C.bound))
    le_upper := kron_sum_norm_le P.norm.le_upper Q.norm.le_upper }
  error := {
    lower := 0
    upper := P.error.upper + Q.error.upper
    lower_le := norm_nonneg _
    le_upper := by
      have he := P.error.le_upper
      have hf := Q.error.le_upper
      rw [← op_sub] at he hf
      have split : Composition.kronSum a b - Composition.kronSum A B =
          Composition.kronSum (a - A) (b - B) := by
        ext ⟨i, j⟩ ⟨k, l⟩
        simp only [Composition.kronSum, Matrix.sub_apply, Matrix.add_apply, kronecker_apply]
        ring
      rw [← op_sub, split]
      exact kron_sum_norm_le he hf }

end Matrices

end Structax.ErrorBounds.Composition
