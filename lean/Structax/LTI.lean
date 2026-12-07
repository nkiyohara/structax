module

public import Structax.Structured
public import Mathlib.Algebra.Ring.GeomSum

public section

open scoped Matrix BigOperators

variable {R n r : Type*} [CommRing R] [Fintype n]

@[expose] def state (A : Matrix n n R) (b : n → R) (u : ℕ → R) : ℕ → n → R
  | 0 => u 0 • b
  | t + 1 => A *ᵥ state A b u t + u (t + 1) • b

private theorem state_sum (A : Matrix n n R) (b : n → R) (u : ℕ → R)
    [DecidableEq n] (t : ℕ) :
    state A b u t = ∑ j ∈ Finset.range (t + 1), u (t - j) • ((A ^ j) *ᵥ b) := by
  induction t with
  | zero => simp [state]
  | succ t ih =>
    rw [state, Finset.sum_range_succ', ih]
    simp only [Nat.sub_zero, pow_zero, Matrix.one_mulVec]
    rw [Matrix.mulVec_sum, add_left_inj]
    apply Finset.sum_congr rfl
    intro j _
    rw [Matrix.mulVec_smul, pow_succ', Matrix.mulVec_mulVec]
    simp

/-- The finite state recurrence is convolution with the Markov parameters. -/
theorem Structax.LTI.recurrence_toeplitz (A : Matrix n n R) (b c : n → R) (u : ℕ → R)
    [DecidableEq n] (d : R) (t : ℕ) :
    c ⬝ᵥ state A b u t + d * u t =
      d * u t + ∑ j ∈ Finset.range (t + 1), (c ⬝ᵥ ((A ^ j) *ᵥ b)) * u (t - j) := by
  rw [state_sum, add_comm, dotProduct_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [dotProduct_smul, smul_eq_mul, mul_comm]

/-- At a root of unity the numerator of the finite transfer function is independent
of the frequency. The scalar quotient is its restriction to a diagonal entry. -/
theorem Structax.LTI.diagonal_transfer_fft {K S : Type*} [Field K] [Ring S] [Algebra K S]
    (ω : K) (A : S) (lam : K) (L : ℕ) (hω : ω ^ L = 1) :
    (∑ j ∈ Finset.range L, (ω • A) ^ j) * (1 - ω • A) = 1 - A ^ L ∧
    (1 - ω * lam ≠ 0 →
      ∑ j ∈ Finset.range L, (ω * lam) ^ j = (1 - lam ^ L) / (1 - ω * lam)) := by
  constructor
  · have h := geom_sum_mul (ω • A) L
    rw [smul_pow, hω, one_smul] at h
    rw [← neg_sub, mul_neg, h, neg_sub]
  · intro h
    apply (eq_div_iff h).2
    have e := geom_sum_mul (ω * lam) L
    rw [mul_pow, hω, one_mul] at e
    rw [← neg_sub, mul_neg, e, neg_sub]

/-- A Woodbury correction uses only the inverse of the diagonal part and the
inverse of the small core. The argument W can include the weight and frequency. -/
theorem Structax.LTI.dplr_resolvent_woodbury [DecidableEq n] [Fintype r] [DecidableEq r]
    (B R₀ : Matrix n n R) (U : Matrix n r R) (W : Matrix r n R) (S : Matrix r r R)
    (hR : B * R₀ = 1) (hS : (1 - W * R₀ * U) * S = 1) :
    (B - U * W) * (R₀ + R₀ * U * S * W * R₀) = 1 := by
  have h : S - W * R₀ * U * S = 1 := by simpa [sub_mul] using hS
  rw [mul_add, sub_mul, hR, sub_mul]
  have h₁ : B * (R₀ * U * S * W * R₀) = U * S * W * R₀ := by
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc B R₀, hR, Matrix.one_mul]
  have h₂ : U * S * W * R₀ - (U * W) * (R₀ * U * S * W * R₀) = U * W * R₀ := by
    simpa only [Matrix.mul_assoc, Matrix.one_mul, Matrix.mul_sub, Matrix.sub_mul] using congrArg (fun X : Matrix r r R ↦ U * (X * (W * R₀))) h
  rw [h₁, h₂]
  abel

@[expose] def causal (kernel : ℕ → R) (L : ℕ) : Matrix (Fin L) (Fin L) R :=
  Matrix.of fun i j ↦ if j ≤ i then kernel (i.val - j.val) else 0

/-- Each lower diagonal is constant, with the zeroth parameter on the main diagonal. -/
theorem Structax.LTI.diagonal_constant (kernel : ℕ → R) (L : ℕ) :
    (causal kernel L).diag = (fun _ ↦ kernel 0) ∧
      (∀ (i j : Fin L) (lag : ℕ), i.val = j.val + lag → causal kernel L i j = kernel lag) ∧
      (∀ i j : Fin L, i < j → causal kernel L i j = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · funext i
    simp [causal, Matrix.diag]
  · intro i j lag h
    have hle : j ≤ i := by
      change j.val ≤ i.val
      omega
    have hd : i.val - j.val = lag := by omega
    simp [causal, hle, hd]
  · intro i j h
    simp [causal, not_le.mpr h]

/-- The trace is the zeroth Markov parameter repeated for every time step. -/
theorem Structax.LTI.trace_constant (kernel : ℕ → R) (L : ℕ) :
    (causal kernel L).trace = L • kernel 0 := by
  rw [Matrix.trace, (Structax.LTI.diagonal_constant kernel L).1]
  simp

/-- A causal Toeplitz matrix is triangular and its determinant uses only its diagonal. -/
theorem Structax.LTI.triangular_det (kernel : ℕ → R) (L : ℕ) :
    (causal kernel L).det = kernel 0 ^ L := by
  have h : (causal kernel L).IsLowerTriangular := by
    intro i j hij
    change i < j at hij
    simp [causal, not_le.mpr hij]
  rw [Matrix.det_of_isLowerTriangular _ h]
  simp [causal]
