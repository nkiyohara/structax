module

public import Structax.Algebra
public import Structax.Updates
public meta import Structax.Normalization.Attributes

/-!
# Normal forms for certificates

Each collection is opt-in. The product and Kronecker rules distribute
over sums. Inverse normalization preserves the bracketing of block
pivots until their invertibility hypotheses have been discharged.
-/

public section

-- Ordering summands compares entire expressions. Request it only when
-- another summand can intervene between the two being factored.
attribute [structax_sum] add_assoc add_comm add_left_comm

attribute [structax_product] Structax.Algebra.mul_add Matrix.mul_assoc Matrix.mul_smul
  Matrix.smul_mul Matrix.one_mul Matrix.mul_one smul_add smul_smul
attribute [structax_ldu] Matrix.reindexLinearEquiv_mul Matrix.mul_assoc Matrix.one_mul
  Matrix.mul_one Matrix.mul_zero Matrix.zero_mul neg_zero add_zero add_assoc
  Matrix.fromBlocks_one Matrix.reindexLinearEquiv_one inv_one sub_eq_add_neg
  neg_smul one_smul neg_one_smul Matrix.mul_smul Matrix.smul_mul
attribute [structax_kron_add] Matrix.kronecker Structax.Algebra.kron_add
  Matrix.kronecker_smul Matrix.smul_kronecker map_add map_smul
  smul_add smul_smul
attribute [structax_kron_mul] Matrix.kronecker Matrix.reindexLinearEquiv_mul
  Structax.Algebra.kron_mul_kron Matrix.mul_assoc Matrix.one_mul Matrix.mul_one
attribute [structax_unit_block] Matrix.coe_reindexLinearEquiv Matrix.inv_reindex
  Structax.Updates.inv_unit_block neg_one_smul neg_add_rev neg_neg neg_zero
  add_assoc add_comm add_left_comm
attribute [structax_unit_block ←] neg_div neg_mul neg_smul
attribute [structax_inverse] Matrix.mul_inv_rev Matrix.coe_reindexLinearEquiv Matrix.inv_reindex
  Matrix.kronecker inv_one Matrix.one_mul Matrix.mul_one
  Matrix.zero_mul Matrix.mul_zero neg_zero
