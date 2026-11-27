-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitCore

/-! The tensor of local Z operators is the parity matrix, and the native basis
change converts its exponential into the stated arbitrary Pauli exponential. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.ThermalDriftAlgebra

lemma localZ_entry (row column : Bit) :
    PauliLetter.z.op row column = if row = column then sign row else 0 := by
  rcases bit_eq_zero_or_one row with rfl | rfl <;>
    rcases bit_eq_zero_or_one column with rfl | rfl <;>
    norm_num [PauliLetter.letter_op_apply, sign] <;> rfl

lemma systemPauliMatrix_allZ (k : ℕ) :
    ThermalDriftNative.systemPauliMatrix (fun _ : Fin (k+1) => .z) = parityZ k := by
  classical
  ext row column
  erw [ThermalDriftNative.systemPauliMatrix_apply]
  by_cases heq : row = column
  · subst column
    simp only [localZ_entry, if_true, parityZ, Matrix.diagonal_apply_eq]
    rw [Fin.prod_univ_castSucc]
    simp only [ThermalDriftNative.wordCoordinates_symm_castSucc,
      ThermalDriftNative.wordCoordinates_symm_last, ← sign_sum, ← sign_add]
    simp [wordParity, parity, add_comm]
  · rw [parityZ, Matrix.diagonal_apply_ne _ heq]
    have hne : ∃ i : Fin (k+1), (ThermalDriftNative.wordCoordinates k).symm row i ≠
        (ThermalDriftNative.wordCoordinates k).symm column i := by
      by_contra! h
      exact heq ((ThermalDriftNative.wordCoordinates k).symm.injective (funext h))
    obtain ⟨i, hi⟩ := hne
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by erw [localZ_entry]; simp [hi])

def basisUnits {k : ℕ} (P : PauliString (k+1)) : (Matrix (Word k) (Word k) ℂ)ˣ where
  val := basisMatrix P
  inv := (basisMatrix P).conjTranspose
  val_inv := basisMatrix_mul_conjTranspose P
  inv_val := basisMatrix_conjTranspose_mul P

lemma basisMatrix_parityZ {k : ℕ} (P : PauliString (k+1)) (hP : ∀ i, P i ≠ .i) :
    basisMatrix P * parityZ k * (basisMatrix P).conjTranspose =
      ThermalDriftNative.systemPauliMatrix P := by
  have h := ThermalDriftNative.systemBasisMatrix_conjugates P hP
  erw [systemPauliMatrix_allZ] at h
  exact h

lemma nativeThermalFilter_eq {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (hP : ∀ i, P i ≠ .i) (d : Bit) :
    basisMatrix P * thermalDiagonal τ d *
      (basisMatrix P).conjTranspose =
      NormedSpace.exp ((((-τ/2 : ℝ) : ℂ) * sign d) •
        ThermalDriftNative.systemPauliMatrix P) := by
  rw [thermalDiagonal_eq_exp]
  have h := Matrix.exp_units_conj (basisUnits P)
    ((((-τ/2 : ℝ) : ℂ) * sign d) • parityZ k)
  change NormedSpace.exp (basisMatrix P *
      ((((-τ/2 : ℝ) : ℂ) * sign d) • parityZ k) *
      (basisMatrix P).conjTranspose) = _ at h
  rw [Matrix.mul_smul, Matrix.smul_mul, basisMatrix_parityZ P hP] at h
  exact h.symm

lemma nativeSuccessBranch_ite {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (hP : ∀ i, P i ≠ .i) (d : Bit) (ρ : Matrix (Word k) (Word k) ℂ) :
    nativeSuccessBranch τ P d ρ =
      ((1 - ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
        (((1 / (2 * Real.cosh τ) : ℝ) : ℂ) •
          sandwich (NormedSpace.exp ((((-τ/2 : ℝ) : ℂ) * sign d) •
            ThermalDriftNative.systemPauliMatrix P)) ρ) := by
  rw [nativeSuccessBranch_diagonal, nativeThermalFilter_eq τ P hP, smul_smul]
  congr 1
  norm_cast
  simpa only [div_eq_mul_inv, one_mul] using (ThermalDriftCircuit.successful_branch_scale τ).symm

end STS.ThermalDriftAlgebra
