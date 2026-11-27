-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Model.Gibbs
import STS.Sampler.Path
import STS.Util.ExpInvolution
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Tactic.Module

/-! The ideal two-outcome thermal-drift instrument on arbitrary input matrices. -/

noncomputable section

open QuantumAlg
open scoped ComplexOrder

namespace STS

lemma traceMass_real_smul {n : ℕ} (r : ℝ) (A : Operator n) :
    traceMass ((r : ℂ) • A) = r * traceMass A := by
  simp [traceMass, Matrix.trace_smul]

lemma traceMass_add {n : ℕ} (A B : Operator n) :
    traceMass (A + B) = traceMass A + traceMass B := by
  simp [traceMass]

lemma traceMass_nonneg {n : ℕ} (A : Operator n) (hA : A.PosSemidef) :
    0 ≤ traceMass A :=
  (Complex.nonneg_iff.mp hA.trace_nonneg).1

lemma traceMass_sandwich {n : ℕ} (K A : Operator n) :
    traceMass (K * A * K) = traceMass (K * K * A) := by
  unfold traceMass
  rw [Matrix.trace_mul_cycle]

lemma normalizeMatrix_real_smul {n : ℕ} (r : ℝ) (hr : r ≠ 0) (A : Operator n) :
    normalizeMatrix ((r : ℂ) • A) = normalizeMatrix A := by
  unfold normalizeMatrix
  rw [traceMass_real_smul, Complex.ofReal_mul, mul_inv_rev, smul_smul]
  congr 1
  simp [mul_assoc, ← Complex.ofReal_mul, hr]

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- Imaginary-time evolution for one selected Pauli operator. -/
def pauliExp (j : Fin L) (t : ℝ) : Operator n :=
  NormedSpace.exp ((t : ℂ) • F.operator j)

lemma pauliExp_isHermitian (j : Fin L) (t : ℝ) :
    (F.pauliExp j t).IsHermitian :=
  ((F.operator_isHermitian j).smul (Hamiltonian.isSelfAdjoint_ofReal t)).exp

lemma pauliExp_posDef (j : Fin L) (t : ℝ) :
    (F.pauliExp j t).PosDef :=
  exp_posDef _ ((F.operator_isHermitian j).smul (Hamiltonian.isSelfAdjoint_ofReal t))

lemma pauliExp_closedForm (j : Fin L) (t : ℝ) :
    F.pauliExp j t = (Real.cosh t : ℂ) • (1 : Operator n) +
      (Real.sinh t : ℂ) • F.operator j := by
  open scoped Matrix.Norms.L2Operator in
    simpa only [pauliExp, Complex.ofReal_cosh, Complex.ofReal_sinh] using
      (exp_smul_involution (t : ℂ) (F.operator_mul_self j))

lemma pauliExp_add (j : Fin L) (s t : ℝ) :
    F.pauliExp j (s + t) = F.pauliExp j s * F.pauliExp j t := by
  unfold pauliExp
  rw [Complex.ofReal_add, add_smul]
  exact Matrix.exp_add_of_commute _ _
    (((Commute.refl (F.operator j)).smul_left (s : ℂ)).smul_right (t : ℂ))

lemma pauliExp_sum_neg (j : Fin L) (t : ℝ) :
    F.pauliExp j t + F.pauliExp j (-t) =
      ((2 * Real.cosh t : ℝ) : ℂ) • (1 : Operator n) := by
  rw [F.pauliExp_closedForm, F.pauliExp_closedForm]
  simp only [Real.cosh_neg, Real.sinh_neg, Complex.ofReal_neg,
    Complex.ofReal_mul, Complex.ofReal_ofNat]
  module

/-- The unnormalized filter for one recorded measurement direction. -/
def driftFilter (τ : ℝ) (j : Fin L) (m : Bool) : Operator n :=
  F.pauliExp j (-signReal m * τ / 2)

lemma driftFilter_isHermitian (τ : ℝ) (j : Fin L) (m : Bool) :
    (F.driftFilter τ j m).IsHermitian :=
  F.pauliExp_isHermitian j _

lemma driftFilter_square (τ : ℝ) (j : Fin L) (m : Bool) :
    F.driftFilter τ j m * F.driftFilter τ j m =
      F.pauliExp j (-signReal m * τ) := by
  unfold driftFilter
  rw [← F.pauliExp_add]
  congr 1
  ring

lemma driftFilter_completeness (τ : ℝ) (j : Fin L) :
    F.driftFilter τ j true * F.driftFilter τ j true +
      F.driftFilter τ j false * F.driftFilter τ j false =
        ((2 * Real.cosh τ : ℝ) : ℂ) • (1 : Operator n) := by
  rw [F.driftFilter_square, F.driftFilter_square]
  simp only [signReal_true, signReal_false, neg_one_mul, neg_neg, one_mul]
  rw [add_comm]
  exact F.pauliExp_sum_neg j τ

/-- Each outcome retains its physical probability in the trace of this matrix. -/
def driftBranch (τ : ℝ) (j : Fin L) (m : Bool) (A : Operator n) : Operator n :=
  (((2 * Real.cosh τ)⁻¹ : ℝ) : ℂ) •
    (F.driftFilter τ j m * A * F.driftFilter τ j m)

lemma driftBranch_posSemidef (τ : ℝ) (j : Fin L) (m : Bool)
    (A : Operator n) (hA : A.PosSemidef) : (F.driftBranch τ j m A).PosSemidef := by
  have h := hA.mul_mul_conjTranspose_same (F.driftFilter τ j m)
  rw [F.driftFilter_isHermitian] at h
  apply h.smul
  exact_mod_cast (inv_pos.mpr (mul_pos (by norm_num) (Real.cosh_pos τ))).le

lemma driftBranch_trace_sum (τ : ℝ) (j : Fin L) (A : Operator n) :
    traceMass (F.driftBranch τ j true A) +
      traceMass (F.driftBranch τ j false A) = traceMass A := by
  unfold driftBranch
  rw [traceMass_real_smul, traceMass_real_smul, ← mul_add,
    traceMass_sandwich, traceMass_sandwich, ← traceMass_add,
    ← Matrix.add_mul, F.driftFilter_completeness, Matrix.smul_mul,
    Matrix.one_mul, traceMass_real_smul]
  have h : 2 * Real.cosh τ ≠ 0 := ne_of_gt (mul_pos (by norm_num) (Real.cosh_pos τ))
  field_simp

lemma driftBranch_trace (τ : ℝ) (j : Fin L) (m : Bool) (A : Operator n) :
    traceMass (F.driftBranch τ j m A) =
      (traceMass A - signReal m * Real.tanh τ * traceMass (F.operator j * A)) / 2 := by
  have hc : Real.cosh τ ≠ 0 := (Real.cosh_pos τ).ne'
  unfold driftBranch
  rw [traceMass_real_smul, traceMass_sandwich, F.driftFilter_square,
    F.pauliExp_closedForm, Matrix.add_mul, Matrix.smul_mul, Matrix.smul_mul,
    Matrix.one_mul, traceMass_add, traceMass_real_smul, traceMass_real_smul]
  cases m <;> simp only [signReal_false, signReal_true, neg_neg,
    one_mul, neg_one_mul, Real.cosh_neg, Real.sinh_neg]
  all_goals rw [Real.tanh_eq_sinh_div_cosh]; field_simp; ring

lemma normalize_driftBranch (τ : ℝ) (j : Fin L) (m : Bool) (A : Operator n) :
    normalizeMatrix (F.driftBranch τ j m A) =
      normalizeMatrix (F.driftFilter τ j m * A * F.driftFilter τ j m) := by
  apply normalizeMatrix_real_smul
  exact inv_ne_zero (ne_of_gt (mul_pos (by norm_num) (Real.cosh_pos τ)))

end PauliFamily

end STS
