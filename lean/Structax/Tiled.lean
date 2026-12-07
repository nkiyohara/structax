module

public import Structax.Structured
public import Mathlib.LinearAlgebra.Matrix.Hadamard

public section

/-! # Entrywise kernels -/

open scoped Matrix BigOperators

variable {R X Y m n p q : Type*}

/-- An offset diagonal evaluates the kernel at paired row and column picks. -/
theorem Structax.Tiled.diagonal_kernel (kernel : X → Y → R)
    (x : m → X) (y : n → Y) (row : p → m) (col : p → n) :
    ((Matrix.of fun i j ↦ kernel (x i) (y j)).submatrix row col).diag =
      fun i ↦ kernel (x (row i)) (y (col i)) :=
  rfl

/-- The trace is the sum of kernel evaluations on paired points. -/
theorem Structax.Tiled.trace_kernel [AddCommMonoid R] [Fintype n]
    (kernel : X → Y → R) (x : n → X) (y : n → Y) :
    (Matrix.of fun i j ↦ kernel (x i) (y j)).trace = ∑ i, kernel (x i) (y i) :=
  rfl

/-- Selection on either side gathers the corresponding points, even when
picks repeat. -/
theorem Structax.Tiled.select_kernel [Semiring R]
    [Fintype m] [DecidableEq m] [Fintype n] [DecidableEq n]
    (kernel : X → Y → R) (x : m → X) (y : n → Y) (row : p → m) (col : q → n) :
    Structax.selectionMatrix (R := R) row * (Matrix.of fun i j ↦ kernel (x i) (y j)) *
      (Structax.selectionMatrix (R := R) col)ᵀ =
    Matrix.of fun i j ↦ kernel (x (row i)) (y (col j)) := by
  ext i j
  simp [Matrix.mul_apply, Structax.selectionMatrix]

/-- Sparse Hadamard multiplication scales each stored contribution at its
coordinate before duplicates are summed. -/
theorem Structax.Tiled.sparse_hadamard_kernel [Semiring R]
    [DecidableEq m] [DecidableEq n] [Fintype p]
    (kernel : X → Y → R) (x : m → X) (y : n → Y)
    (row : p → m) (col : p → n) (v : p → R) :
    Matrix.hadamard (Matrix.of fun i j ↦ kernel (x i) (y j))
      (∑ k, Matrix.single (row k) (col k) (v k)) =
    ∑ k, Matrix.single (row k) (col k) (kernel (x (row k)) (y (col k)) * v k) := by
  classical
  ext i j
  simp only [Matrix.hadamard_apply, Matrix.of_apply, Matrix.sum_apply, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  by_cases hi : row a = i <;> by_cases hj : col a = j <;>
    simp [Matrix.single, hi, hj]

/-- A paired entry of a Fourier sandwich is the first column at the
cyclic displacement of its indices. -/
theorem Structax.Tiled.diagonal_fourier_sandwich (N : ℕ) [NeZero N]
    (c : ZMod N → ℂ) (i j : ZMod N) :
    ((Structax.fourierMatrix N)ᴴ * Matrix.diagonal (ZMod.dft c) *
      Structax.fourierMatrix N) i j = c (i - j) := by
  rw [← Structax.Structured.circulant]
  rfl
