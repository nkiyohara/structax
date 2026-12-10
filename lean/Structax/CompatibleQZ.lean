module

public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.LinearAlgebra.Matrix.PosDef
public import Mathlib.Tactic

public section

open scoped Matrix
open Matrix

namespace Structax.CompatibleQZ

variable {𝕜 n r : Type*} [Field 𝕜] [StarRing 𝕜] [Fintype n] [Fintype r]

/-- The bordered equations, the kernel shift and the two original constraints agree.
Completeness of the orthonormal kernel basis makes the representative unique. -/
theorem compatible [DecidableEq r] (A : Matrix n n 𝕜) (N : Matrix n r 𝕜)
    (hA : Aᴴ = A) (hAN : A * N = 0) (hN : Nᴴ * N = 1)
    (complete : ∀ u, A *ᵥ u = 0 → ∃ c, N *ᵥ c = u)
    (α : 𝕜) (hα : α ≠ 0) (b x : n → 𝕜) (hb : Nᴴ *ᵥ b = 0) :
    ((fromBlocks A N Nᴴ 0 *ᵥ Sum.elim x 0 = Sum.elim b 0) ↔
      (A *ᵥ x = b ∧ Nᴴ *ᵥ x = 0)) ∧
    (((A + α • (N * Nᴴ)) *ᵥ x = b) ↔ (A *ᵥ x = b ∧ Nᴴ *ᵥ x = 0)) ∧
    (∀ y, A *ᵥ x = b → Nᴴ *ᵥ x = 0 → A *ᵥ y = b → Nᴴ *ᵥ y = 0 → x = y) := by
  have hNA : Nᴴ * A = 0 := by
    simpa [Matrix.conjTranspose_mul, hA] using congrArg Matrix.conjTranspose hAN
  refine ⟨?_, ⟨?_, ?_⟩⟩
  · simp [fromBlocks_mulVec, Sum.elim_eq_iff]
  · rw [Matrix.add_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec]
    constructor
    · intro h
      have hz := congrArg (fun u ↦ Nᴴ *ᵥ u) h
      simp only [Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_mulVec, hNA,
        zero_mulVec, zero_add, hb, ← Matrix.mul_assoc, hN, Matrix.one_mul] at hz
      have hg : Nᴴ *ᵥ x = 0 := (smul_eq_zero.mp hz).resolve_left hα
      exact ⟨by simpa [hg] using h, hg⟩
    · rintro ⟨hx, hg⟩
      simp [hg, hx]
  · intro y hx gx hy gy
    obtain ⟨c, hc⟩ := complete (x - y) (by simp [Matrix.mulVec_sub, hx, hy])
    have hc0 := congrArg (fun u ↦ Nᴴ *ᵥ u) hc
    simp only [Matrix.mulVec_mulVec, hN, one_mulVec, Matrix.mulVec_sub, gx, gy,
      sub_self] at hc0
    exact sub_eq_zero.mp (by simpa [hc0] using hc.symm)

/-- The kernel shift is nonsingular, and every compatible right-hand side has one
representative orthogonal to the kernel. -/
theorem full_rank [DecidableEq r] [DecidableEq n] (A : Matrix n n 𝕜) (N : Matrix n r 𝕜)
    (hA : Aᴴ = A) (hAN : A * N = 0) (hN : Nᴴ * N = 1)
    (complete : ∀ u, A *ᵥ u = 0 → ∃ c, N *ᵥ c = u)
    (α : 𝕜) (hα : α ≠ 0) :
    IsUnit (A + α • (N * Nᴴ)) ∧
      ∀ b, Nᴴ *ᵥ b = 0 → ∃! x, A *ᵥ x = b ∧ Nᴴ *ᵥ x = 0 := by
  have equiv := compatible A N hA hAN hN complete α hα
  have inj : Function.Injective (A + α • (N * Nᴴ)).mulVec := by
    intro x y hxy
    have h := equiv 0 (x - y) (mulVec_zero _)
    have hz := h.2.1.mp (by rw [mulVec_sub, hxy, sub_self])
    exact sub_eq_zero.mp (h.2.2 0 hz.1 hz.2 (mulVec_zero _) (mulVec_zero _))
  have hu := Matrix.mulVec_injective_iff_isUnit.mp inj
  refine ⟨hu, fun b hb ↦ ?_⟩
  obtain ⟨x, hx⟩ := Matrix.mulVec_surjective_iff_isUnit.mpr hu b
  exact ⟨x, (equiv b x hb).2.1.mp hx, fun y hy ↦ inj (((equiv b y hb).2.1.mpr hy).trans hx.symm)⟩

omit [Fintype n] in
/-- A real shift of an orthogonal kernel projector preserves Hermiticity. -/
theorem hermitian_shift (A : Matrix n n 𝕜) (N : Matrix n r 𝕜)
    (hA : A.IsHermitian) (α : 𝕜) (hα : IsSelfAdjoint α) :
    (A + α • (N * Nᴴ)).IsHermitian :=
  hA.add ((Matrix.isHermitian_mul_conjTranspose_self N).smul hα)

/-- A positive kernel shift turns a positive semidefinite coefficient into a
positive definite one when the shifted system is nonsingular. -/
theorem definite_shift [DecidableEq n] [PartialOrder 𝕜] [StarOrderedRing 𝕜]
    [IsOrderedRing 𝕜] (A : Matrix n n 𝕜) (N : Matrix n r 𝕜) (hA : A.PosSemidef)
    (α : 𝕜) (hα : 0 ≤ α) (hu : IsUnit (A + α • (N * Nᴴ))) :
    (A + α • (N * Nᴴ)).PosDef :=
  (hA.add ((Matrix.posSemidef_self_mul_conjTranspose N).smul hα)).posDef_iff_isUnit.mpr hu

/-- The two block rows of the bordered sensitivity equation at a compatible solution. -/
theorem sensitivity (A dA : Matrix n n 𝕜) (N dN : Matrix n r 𝕜) (x dx db : n → 𝕜)
    (dμ : r → 𝕜) :
    (fromBlocks A N Nᴴ 0 *ᵥ Sum.elim dx dμ =
      Sum.elim db 0 - fromBlocks dA dN dNᴴ 0 *ᵥ Sum.elim x 0) ↔
    (A *ᵥ dx + N *ᵥ dμ = db - dA *ᵥ x ∧ Nᴴ *ᵥ dx = -(dNᴴ *ᵥ x)) := by
  simp [fromBlocks_mulVec, ← Sum.elim_sub_sub, Sum.elim_eq_iff]

/-- A square invertible metric factor whitens a pencil with arbitrary coefficient. -/
theorem metric [DecidableEq n] (A L : Matrix n n 𝕜) (hL : IsUnit L.det)
    (v : n → 𝕜) (c : 𝕜) :
    A *ᵥ v = c • ((L * Lᴴ) *ᵥ v) ↔
      (L⁻¹ * A * Lᴴ⁻¹) *ᵥ (Lᴴ *ᵥ v) = c • (Lᴴ *ᵥ v) := by
  have hH : IsUnit Lᴴ.det := by simpa only [Matrix.det_conjTranspose] using hL.star
  rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.mul_assoc,
      Matrix.nonsing_inv_mul _ hH, mul_one, ← Matrix.mulVec_mulVec,
      ← Matrix.mulVec_mulVec]
  constructor
  · intro h
    rw [h, Matrix.mulVec_smul, Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hL, one_mulVec]
  · intro h
    simpa only [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hL, one_mul,
      Matrix.mulVec_smul] using congrArg (fun u ↦ L *ᵥ u) h

/-- The diagonal QZ construction uses a diagonal unitary phase to put the
second diagonal in its chosen real magnitude convention. -/
theorem diagonal_qz [DecidableEq n] (a b phase magnitude : n → 𝕜)
    (hu : ∀ i, star (phase i) * phase i = 1) (hb : ∀ i, phase i * magnitude i = b i) :
    let Q := diagonal phase
    let S := diagonal (fun i ↦ star (phase i) * a i)
    let T := diagonal magnitude
    Qᴴ * Q = 1 ∧ Q * S = diagonal a ∧ Q * T = diagonal b := by
  dsimp only
  simp only [diagonal_conjTranspose, diagonal_mul_diagonal, ← diagonal_one]
  refine ⟨congrArg diagonal (funext hu), ?_, congrArg diagonal (funext hb)⟩
  congr 1
  funext i
  rw [← mul_assoc, mul_comm (phase i), hu, one_mul]

/-- Verifying the transformed action in a unitary right basis is equivalent
to verifying the QZ reconstruction on each original pencil member. -/
theorem qz_reconstruction [DecidableEq n] (A B S T Q Z : Matrix n n 𝕜)
    (hZ : Zᴴ * Z = 1) :
    (A * Z = Q * S ∧ B * Z = Q * T) ↔
      (A = Q * S * Zᴴ ∧ B = Q * T * Zᴴ) := by
  constructor
  · rintro ⟨hA, hB⟩
    have hZ' : Z * Zᴴ = 1 := mul_eq_one_comm.mp hZ
    constructor
    · rw [← hA, mul_assoc, hZ', mul_one]
    · rw [← hB, mul_assoc, hZ', mul_one]
  · rintro ⟨hA, hB⟩
    constructor
    · rw [hA, mul_assoc (Q * S), hZ, mul_one]
    · rw [hB, mul_assoc (Q * T), hZ, mul_one]

omit [StarRing 𝕜] in
/-- The coordinate vectors are homogeneous eigenvectors of the diagonal pair. -/
theorem diagonal_eigenpairs [DecidableEq n] (a b : n → 𝕜) (i : n) :
    b i • (diagonal a *ᵥ Pi.single i (1 : 𝕜)) =
      a i • (diagonal b *ᵥ Pi.single i (1 : 𝕜)) := by
  funext j
  by_cases h : j = i
  · subst j
    simp [mul_comm]
  · simp [Pi.single_eq_of_ne h]

/-- Unitary left equivalence cancels in homogeneous coordinates, including β = 0.
Setting β = 1 gives the usual affine eigenvalue equivalence. -/
theorem pencil [DecidableEq n] (Q S T Z : Matrix n n 𝕜) (hQ : Qᴴ * Q = 1)
    (α β : 𝕜) (v : n → 𝕜) :
    β • ((Q * S * Zᴴ) *ᵥ v) = α • ((Q * T * Zᴴ) *ᵥ v) ↔
      β • (S *ᵥ (Zᴴ *ᵥ v)) = α • (T *ᵥ (Zᴴ *ᵥ v)) := by
  simp only [← Matrix.mulVec_mulVec]
  constructor
  · intro h
    simpa only [Matrix.mulVec_smul, Matrix.mulVec_mulVec, ← mul_assoc, hQ, one_mul] using
      congrArg (fun u ↦ Qᴴ *ᵥ u) h
  · intro h
    simpa only [Matrix.mulVec_smul] using congrArg (fun u ↦ Q *ᵥ u) h

end Structax.CompatibleQZ
