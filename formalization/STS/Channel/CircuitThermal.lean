-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitBranches
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.SpecialFunctions.Exponential

/-! Identification of the computed diagonal filters with actual matrix ITE. -/

noncomputable section

namespace STS.ThermalDriftAlgebra

def parityZ (k : ℕ) : Matrix (Word k) (Word k) ℂ :=
  Matrix.diagonal fun row => sign (wordParity row)

lemma parityZ_square (k : ℕ) : parityZ k * parityZ k = 1 := by
  rw [parityZ, Matrix.diagonal_mul_diagonal]
  simp only [sign_square, Matrix.diagonal_one]

lemma parityZ_isHermitian (k : ℕ) : (parityZ k).IsHermitian := by
  ext row column
  by_cases h : row = column
  · subst column
    simp [parityZ, Matrix.conjTranspose_apply, Matrix.diagonal_apply]
  · simp [parityZ, Matrix.conjTranspose_apply, Matrix.diagonal_apply, h, Ne.symm h]

lemma exp_sign (t : ℝ) (bit : Bit) :
    NormedSpace.exp ((t : ℂ) * sign bit) =
      if bit = 0 then (Real.exp t : ℂ) else (Real.exp (-t) : ℂ) := by
  rw [← Complex.exp_eq_exp_ℂ]
  rcases bit_eq_zero_or_one bit with rfl | rfl
  · simp [sign, ← Complex.ofReal_exp]
  · simp only [sign_one, mul_neg_one, one_ne_zero, if_false]
    simpa only [Complex.ofReal_neg] using (Complex.ofReal_exp (-t)).symm

lemma thermalDiagonal_eq_exp {k : ℕ} (τ : ℝ) (direction : Bit) :
    thermalDiagonal (k := k) τ direction =
      NormedSpace.exp (((( -τ / 2 : ℝ) : ℂ) * sign direction) • parityZ k) := by
  rw [parityZ, ← Matrix.diagonal_smul, Matrix.exp_diagonal]
  ext row column
  simp only [thermalDiagonal, Matrix.diagonal_apply]
  by_cases h : row = column
  · subst column
    simp only [if_true, Pi.coe_exp, Pi.smul_apply, smul_eq_mul]
    have hmul : ((-τ / 2 : ℝ) : ℂ) * sign direction * sign (wordParity row) =
        ((-τ / 2 : ℝ) : ℂ) * sign (wordParity row + direction) := by
      rw [sign_add]
      ring
    rw [hmul, exp_sign]
    simp only [neg_div, neg_neg]
  · simp [h]

lemma circuit_successBranch_ite {k : ℕ} (τ : ℝ) (direction : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    successBranch (hadamardScale k)
      (Real.cos (ThermalDriftCircuit.rotationAngle τ))
      (Real.sin (ThermalDriftCircuit.rotationAngle τ)) direction ρ =
      ((1 / (4 * Real.cosh (τ / 2)^2) : ℝ) : ℂ) •
        sandwich (NormedSpace.exp ((((-τ / 2 : ℝ) : ℂ) * sign direction) • parityZ k)) ρ := by
  rw [circuit_successBranch, thermalDiagonal_eq_exp]

end STS.ThermalDriftAlgebra
