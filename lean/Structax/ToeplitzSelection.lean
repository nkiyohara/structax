module

public import Structax.BlockToeplitz

public section

/-!
# Short stencils, strided selections and inverse lags of Toeplitz matrices

A Toeplitz matrix with few stored lags acts as a stencil. Evenly spaced rows and columns
of a Toeplitz matrix form the Toeplitz matrix of evenly spaced lags. The first and last
columns of a Toeplitz inverse determine each of its entries by a sum along one diagonal.
One triangular factor per frequency of a block circulant matrix gives its inverse, its
determinant and the variation of its inverse.
-/

open scoped Matrix BigOperators

namespace Structax.ToeplitzSelection

/-- A Toeplitz action sums over the stored lags; the other lags are zero. -/
theorem stencil_action {R : Type*} [NonUnitalNonAssocSemiring R] {n : ℕ} (c : ℤ → R)
    (stored : Finset ℤ) (hc : ∀ lag ∉ stored, c lag = 0) (x : ℤ → R) (i : Fin n) :
    (Structax.toeplitzMatrix c n *ᵥ fun j ↦ x j.val) i =
      ∑ lag ∈ stored, c lag *
        (if 0 ≤ (i.val : ℤ) - lag ∧ (i.val : ℤ) - lag < n then x ((i.val : ℤ) - lag) else 0) := by
  classical
  have hsplit : ∀ j : Fin n, c ((i.val : ℤ) - j.val) * x j.val =
      ∑ lag ∈ stored, if (i.val : ℤ) - lag = j.val then c lag * x ((i.val : ℤ) - lag) else 0 := by
    intro j
    by_cases h : (i.val : ℤ) - j.val ∈ stored
    · rw [Finset.sum_eq_single ((i.val : ℤ) - j.val)]
      · simp
      · intro lag _ hne
        rw [ite_eq_right]
        omega
      · exact fun hn ↦ absurd h hn
    · rw [hc _ h, zero_mul, Finset.sum_eq_zero]
      intro lag hlag
      rw [ite_eq_right]
      intro heq
      apply h
      have : (i.val : ℤ) - j.val = lag := by omega
      rwa [this]
  change ∑ j : Fin n, c ((i.val : ℤ) - j.val) * x j.val = _
  simp_rw [hsplit]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro lag _
  by_cases h : 0 ≤ (i.val : ℤ) - lag ∧ (i.val : ℤ) - lag < n
  · rw [ite_eq_left h, Finset.sum_eq_single ⟨((i.val : ℤ) - lag).toNat, by omega⟩]
    · rw [ite_eq_left]
      simp only
      omega
    · intro j _ hne
      rw [ite_eq_right]
      intro heq
      apply hne
      ext
      simp only
      omega
    · simp
  · rw [ite_eq_right h, mul_zero, Finset.sum_eq_zero]
    intro j _
    rw [ite_eq_right]
    have := j.isLt
    omega

/-- Evenly spaced rows and columns of a Toeplitz matrix form the Toeplitz matrix of
every `step`-th lag. -/
theorem strided_toeplitz {R : Type*} (c : ℤ → R) (n m start step : ℕ)
    (pick : Fin m → Fin n) (hpick : ∀ i, (pick i).val = start + step * i.val) :
    (Structax.toeplitzMatrix c n).submatrix pick pick =
      Structax.toeplitzMatrix (fun lag ↦ c (step * lag)) m := by
  ext i j
  change c (((pick i).val : ℤ) - (pick j).val) = c (step * ((i.val : ℤ) - j.val))
  rw [hpick, hpick]
  congr 1
  push_cast
  ring

/-- A stored diagonal meets evenly spaced positions only when the step divides its offset,
and it then becomes the diagonal at the quotient. -/
theorem strided_bands (start step offset i j : ℤ) (hstep : step ≠ 0) :
    (start + step * j) - (start + step * i) = offset ↔
      step ∣ offset ∧ j - i = offset / step := by
  have hdiff : (start + step * j) - (start + step * i) = step * (j - i) := by ring
  rw [hdiff]
  constructor
  · rintro rfl
    exact ⟨dvd_mul_right _ _, (Int.mul_ediv_cancel_left _ hstep).symm⟩
  · rintro ⟨hdvd, hq⟩
    rw [hq, Int.mul_ediv_cancel' hdvd]

section Inverse

variable {R : Type*} [Field R] {n : ℕ}

/-- A Toeplitz inverse is symmetric about its antidiagonal. -/
theorem inverse_persymmetric (c : ℤ → R) (i j : Fin n) :
    (Structax.toeplitzMatrix c n)⁻¹ i j = (Structax.toeplitzMatrix c n)⁻¹ j.rev i.rev := by
  have h : (Structax.toeplitzMatrix c n)ᵀ.submatrix Fin.revPerm Fin.revPerm =
      Structax.toeplitzMatrix c n := by
    ext a b
    change c (((Fin.rev b).val : ℤ) - (Fin.rev a).val) = c ((a.val : ℤ) - b.val)
    congr 1
    have ha := a.isLt
    have hb := b.isLt
    simp only [Fin.val_rev]
    omega
  have hinv := congrArg (fun M : Matrix (Fin n) (Fin n) R ↦ M⁻¹ i j) h
  simp only [Matrix.inv_submatrix_equiv] at hinv
  rw [← hinv, Matrix.submatrix_apply, ← Matrix.transpose_nonsing_inv, Matrix.transpose_apply]
  rfl

/-- Along a diagonal of a Toeplitz inverse, neighbours differ by two products of entries of
its first and last columns. Both sides are Schur complements of the same inner block. -/
theorem inverse_lag_step (c : ℤ → R)
    (hT : IsUnit (Structax.toeplitzMatrix c (n + 1)))
    (hpivot : (Structax.toeplitzMatrix c (n + 1))⁻¹ 0 0 ≠ 0) (i j : Fin n) :
    let X := (Structax.toeplitzMatrix c (n + 1))⁻¹
    X 0 0 * (X i.succ j.succ - X i.castSucc j.castSucc) =
      X i.succ 0 * X j.succ.rev (Fin.last n) -
        X i.castSucc (Fin.last n) * X j.castSucc.rev 0 := by
  intro X
  let T := Structax.toeplitzMatrix c (n + 1)
  have hTX : T * X = 1 := T.mul_nonsing_inv (T.isUnit_iff_isUnit_det.mp hT)
  have hXT : X * T = 1 := T.nonsing_inv_mul (T.isUnit_iff_isUnit_det.mp hT)
  have hrow : X 0 j.succ = X j.succ.rev (Fin.last n) := by
    have h := inverse_persymmetric (n := n + 1) c 0 j.succ
    rwa [Fin.rev_zero] at h
  have hlast : X (Fin.last n) j.castSucc = X j.castSucc.rev 0 := by
    have h := inverse_persymmetric (n := n + 1) c (Fin.last n) j.castSucc
    rwa [Fin.rev_last] at h
  have hcorner : X (Fin.last n) (Fin.last n) = X 0 0 := by
    have h := inverse_persymmetric (n := n + 1) c (Fin.last n) (Fin.last n)
    rwa [Fin.rev_last] at h
  let S : Matrix (Fin n) (Fin n) R := Structax.toeplitzMatrix c n
  let A : Matrix (Fin n) (Fin n) R := fun a b ↦
    X 0 0 * X a.succ b.succ - X a.succ 0 * X 0 b.succ
  let B : Matrix (Fin n) (Fin n) R := fun a b ↦
    X 0 0 * X a.castSucc b.castSucc - X a.castSucc (Fin.last n) * X (Fin.last n) b.castSucc
  have hSucc (a b : Fin n) : S a b = T a.succ b.succ := by
    change c ((a.val : ℤ) - b.val) = c ((a.succ.val : ℤ) - b.succ.val)
    congr 1
    simp
  have hCast (a b : Fin n) : S a b = T a.castSucc b.castSucc := rfl
  have hA : S * A = X 0 0 • (1 : Matrix (Fin n) (Fin n) R) := by
    ext a b
    have h1 := congrFun (congrFun hTX a.succ) b.succ
    have h0 := congrFun (congrFun hTX a.succ) 0
    rw [Matrix.mul_apply, Fin.sum_univ_succ] at h1 h0
    rw [Matrix.one_apply_ne (Fin.succ_ne_zero a)] at h0
    have hone : (1 : Matrix (Fin (n + 1)) (Fin (n + 1)) R) a.succ b.succ =
        (1 : Matrix (Fin n) (Fin n) R) a b := by
      simp [Matrix.one_apply, Fin.succ_inj]
    rw [hone] at h1
    rw [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul]
    have hsum : ∑ k, S a k * A k b =
        X 0 0 * (∑ k : Fin n, T a.succ k.succ * X k.succ b.succ) -
          (∑ k : Fin n, T a.succ k.succ * X k.succ 0) * X 0 b.succ := by
      rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro k _
      rw [hSucc]
      simp only [A]
      ring
    rw [hsum]
    linear_combination X 0 0 * h1 - X 0 b.succ * h0
  have hB : B * S = X 0 0 • (1 : Matrix (Fin n) (Fin n) R) := by
    ext a b
    have h1 := congrFun (congrFun hXT a.castSucc) b.castSucc
    have h0 := congrFun (congrFun hXT (Fin.last n)) b.castSucc
    rw [Matrix.mul_apply, Fin.sum_univ_castSucc] at h1 h0
    rw [Matrix.one_apply_ne (Fin.castSucc_lt_last b).ne', hcorner] at h0
    have hone : (1 : Matrix (Fin (n + 1)) (Fin (n + 1)) R) a.castSucc b.castSucc =
        (1 : Matrix (Fin n) (Fin n) R) a b := by
      simp [Matrix.one_apply, Fin.castSucc_inj]
    rw [hone] at h1
    rw [Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul]
    have hsum : ∑ k, B a k * S k b =
        X 0 0 * (∑ k : Fin n, X a.castSucc k.castSucc * T k.castSucc b.castSucc) -
          X a.castSucc (Fin.last n) *
            (∑ k : Fin n, X (Fin.last n) k.castSucc * T k.castSucc b.castSucc) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro k _
      rw [hCast]
      simp only [B]
      ring
    rw [hsum]
    linear_combination X 0 0 * h1 - X a.castSucc (Fin.last n) * h0
  have hAB : X 0 0 • A = X 0 0 • B := by
    calc
      X 0 0 • A = B * S * A := by rw [hB]; simp
      _ = B * (S * A) := Matrix.mul_assoc _ _ _
      _ = X 0 0 • B := by rw [hA]; simp
  have hentry := congrFun (congrFun hAB i) j
  simp only [Matrix.smul_apply, smul_eq_mul] at hentry
  have hentry := mul_left_cancel₀ hpivot hentry
  simp only [A, B] at hentry
  rw [hrow, hlast] at hentry
  linear_combination hentry

/-- Summing the steps along a diagonal gives each inverse entry from the first column `x`
and the last column `y`. One of `below` and `above` is zero: the offset of the diagonal. -/
theorem inverse_entry (c : ℤ → R)
    (hT : IsUnit (Structax.toeplitzMatrix c (n + 1))) (x y : ℕ → R)
    (hx : ∀ i : Fin (n + 1), (Structax.toeplitzMatrix c (n + 1))⁻¹ i 0 = x i.val)
    (hy : ∀ i : Fin (n + 1), (Structax.toeplitzMatrix c (n + 1))⁻¹ i (Fin.last n) = y i.val)
    (hpivot : x 0 ≠ 0) (below above : ℕ) (hzero : below = 0 ∨ above = 0) (k : ℕ)
    (hi : below + k < n + 1) (hj : above + k < n + 1) :
    x 0 * (Structax.toeplitzMatrix c (n + 1))⁻¹ ⟨below + k, hi⟩ ⟨above + k, hj⟩ =
      (∑ l ∈ Finset.range (k + 1), x (below + l) * y (n - above - l)) -
        ∑ l ∈ Finset.range k, y (below + l) * x (n - above - l) := by
  have h00 := hx 0
  have hrow (j : Fin (n + 1)) :
      (Structax.toeplitzMatrix c (n + 1))⁻¹ 0 j = y (n - j.val) := by
    have h := inverse_persymmetric (n := n + 1) c 0 j
    rw [Fin.rev_zero, hy] at h
    rw [h, Fin.val_rev]
    congr 1
    omega
  induction k with
  | zero =>
    simp only [Finset.range_zero, Finset.sum_empty, sub_zero, zero_add, Finset.sum_range_one,
      Nat.add_zero, Nat.sub_zero]
    rcases hzero with rfl | rfl
    · rw [show (⟨0, by omega⟩ : Fin (n + 1)) = 0 from rfl, hrow]
    · have h := hx ⟨below, by omega⟩
      have hc := hrow 0
      rw [h00] at hc
      rw [show (⟨0, by omega⟩ : Fin (n + 1)) = 0 from rfl, h]
      simp only [Fin.val_zero, Nat.sub_zero] at hc ⊢
      rw [← hc, mul_comm]
  | succ k ih =>
    have hprev := ih (by omega) (by omega)
    have hstep := inverse_lag_step c hT (by rw [h00]; exact hpivot)
      ⟨below + k, by omega⟩ ⟨above + k, by omega⟩
    simp only [Fin.succ_mk, Fin.castSucc_mk] at hstep
    rw [hx, hx, hx, hy, hy] at hstep
    simp only [Fin.val_rev, Fin.val_zero] at hstep
    have e1 : n + 1 - (above + k + 1 + 1) = n - above - (k + 1) := by omega
    have e2 : n + 1 - (above + k + 1) = n - above - k := by omega
    rw [e1, e2] at hstep
    rw [Finset.sum_range_succ _ (k + 1),
      Finset.sum_range_succ (fun l ↦ y (below + l) * x (n - above - l)) k]
    have e3 : below + (k + 1) = below + k + 1 := by omega
    have e4 : above + (k + 1) = above + k + 1 := by omega
    simp only [e3, e4]
    linear_combination hstep + hprev

end Inverse

section Frequency

variable {R n : Type*} [Field R] [StarRing R] [Fintype n] [DecidableEq n]

/-- One factor of the frequency blocks gives the inverse: both triangular sweeps act
between a single transform and its adjoint. -/
theorem frequency_solve (F L : Matrix n n R) (hF : Fᴴ * F = 1) (hL : IsUnit L) :
    (Fᴴ * (L * Lᴴ) * F)⁻¹ = Fᴴ * (L⁻¹ᴴ * L⁻¹) * F := by
  have hdet : IsUnit L.det := L.isUnit_iff_isUnit_det.mp hL
  have hD : IsUnit (L * Lᴴ) := by
    rw [Matrix.isUnit_iff_isUnit_det, Matrix.det_mul, Matrix.det_conjTranspose]
    exact hdet.mul hdet.star
  apply Matrix.inv_eq_right_inv
  rw [Matrix.conjTranspose_nonsing_inv, ← Matrix.mul_inv_rev]
  exact Structax.BlockToeplitz.fourier_solve F (L * Lᴴ) hF hD

/-- The determinant of triangular frequency blocks is the product of their pivots. -/
theorem frequency_logdet {S k b : Type*} [CommRing S] [Fintype k] [DecidableEq k] [Fintype b]
    [DecidableEq b] [LinearOrder b] (L : k → Matrix b b S)
    (hL : ∀ g, (L g).IsLowerTriangular) :
    (Matrix.blockDiagonal L).det = ∏ g, ∏ i, L g i i := by
  rw [Matrix.det_blockDiagonal]
  exact Finset.prod_congr rfl fun g _ ↦ Matrix.det_of_isLowerTriangular (L g) (hL g)

/-- A variation that shares the transform keeps `A⁻¹ H A⁻¹` block diagonal in frequency. -/
theorem inverse_variation (F P H : Matrix n n R) (hF : Fᴴ * F = 1) :
    (Fᴴ * P * F) * (Fᴴ * H * F) * (Fᴴ * P * F) = Fᴴ * (P * H * P) * F := by
  rw [Structax.BlockToeplitz.fourier_product F P H hF,
    Structax.BlockToeplitz.fourier_product F (P * H) P hF]

/-- For a Hermitian block circulant `V`, the trace of `V B` pairs equal lags, each
repeated once at every grid point. -/
theorem inverse_lag_trace {S G b : Type*} [CommSemiring S] [StarRing S] [AddCommGroup G]
    [Fintype G] [Fintype b] (V B : G → Matrix b b S) (hV : ∀ g, V (-g) = (V g)ᴴ) :
    ((Matrix.of fun i j : G × b ↦ V (i.1 - j.1) i.2 j.2) *
      (Matrix.of fun i j : G × b ↦ B (i.1 - j.1) i.2 j.2)).trace =
      Fintype.card G • ∑ g, ∑ i, ∑ j, star (V g i j) * B g i j := by
  have hinner : ∀ a : G, ∑ i, ∑ d : G, ∑ j, V (a - d) i j * B (d - a) j i =
      ∑ g, ∑ i, ∑ j, star (V g i j) * B g i j := by
    intro a
    rw [Finset.sum_comm, ← Equiv.sum_comp (Equiv.addRight a)]
    apply Finset.sum_congr rfl
    intro g _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    have hn : a - (Equiv.addRight a) g = -g := by simp
    have hp : (Equiv.addRight a) g - a = g := by simp
    rw [hn, hp, hV, Matrix.conjTranspose_apply]
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.of_apply,
    Fintype.sum_prod_type]
  rw [Finset.sum_congr rfl fun a _ ↦ hinner a]
  simp

end Frequency

end Structax.ToeplitzSelection
