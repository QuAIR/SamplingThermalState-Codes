-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.Evolution

/-! The sampler starts in the maximally mixed state and returns its actual label. -/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder

namespace STS

def maximallyMixed (n : ℕ) : Operator n :=
  ((((2 : ℝ) ^ n)⁻¹ : ℝ) : ℂ) • 1

lemma maximallyMixed_traceMass (n : ℕ) : traceMass (maximallyMixed n) = 1 := by
  have hp : ((2 : ℂ) ^ n).re = (2 : ℝ) ^ n := by
    change (((2 : ℝ) : ℂ) ^ n).re = _
    rw [← Complex.ofReal_pow, Complex.ofReal_re]
  rw [maximallyMixed, traceMass_real_smul]
  simp [traceMass, Qubits, hp]

lemma maximallyMixed_posDef (n : ℕ) : (maximallyMixed n).PosDef := by
  apply Matrix.PosDef.one.smul
  exact_mod_cast (inv_pos.mpr (by positivity : 0 < (2 : ℝ) ^ n))

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

lemma driftBranch_posDef (τ : ℝ) (j : Fin L) (m : Bool)
    (A : Operator n) (hA : A.PosDef) : (F.driftBranch τ j m A).PosDef := by
  have hi : IsUnit (F.driftFilter τ j m) := Matrix.isUnit_exp _
  have h := hA.conjTranspose_mul_mul_same (Matrix.mulVec_injective_of_isUnit hi)
  rw [F.driftFilter_isHermitian] at h
  apply h.smul
  exact_mod_cast (inv_pos.mpr (mul_pos (by norm_num) (Real.cosh_pos τ)))

lemma jointBranch_posDef (τ : ℝ) (s : Step L) (A : Operator n)
    (hA : A.PosDef) : (F.jointBranch τ s A).PosDef := by
  apply (F.driftBranch_posDef τ s.1 s.2 A hA).smul
  exact_mod_cast F.axisProbability_pos s.1

lemma runPath_posDef (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n)
    (hA : A.PosDef) : (F.runPath τ w A).PosDef := by
  induction N generalizing A with
  | zero => exact hA
  | succ N ih => exact ih (Fin.tail w) _ (F.jointBranch_posDef τ _ A hA)

lemma pathProbability_pos (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n)
    (hA : A.PosDef) : 0 < F.pathProbability τ w A :=
  traceMass_pos_of_posDef _ (F.runPath_posDef τ w A hA)

lemma runPath_real_smul (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n) (r : ℝ) :
    F.runPath τ w ((r : ℂ) • A) = (r : ℂ) • F.runPath τ w A := by
  rw [F.runPath_eq_filter, F.runPath_eq_filter]
  rw [Matrix.mul_smul, Matrix.smul_mul, smul_smul, smul_smul]
  congr 1
  exact mul_comm _ _

lemma pathProbability_mixed_eq (τ : ℝ) {N : ℕ} (w : Path L N) :
    F.pathProbability τ w (maximallyMixed n) =
      F.referencePathProbability w / ((2 : ℝ) ^ n * Real.cosh τ ^ N) *
        traceMass (F.pathFilter τ w * (F.pathFilter τ w).conjTranspose) := by
  rw [F.pathProbability_eq_filter]
  rw [maximallyMixed, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul,
    traceMass_real_smul (n := n)]
  ring

/-- The state delivered by a complete physical record. -/
def outputMatrix (τ : ℝ) {N : ℕ} (w : Path L N) : Operator n :=
  normalizeMatrix (F.runPath τ w (maximallyMixed n))

lemma outputMatrix_normalized (τ : ℝ) {N : ℕ} (w : Path L N) :
    traceMass (F.outputMatrix τ w) = 1 :=
  normalizeMatrix_traceMass _ (F.pathProbability_pos τ w _ (maximallyMixed_posDef n)).ne'

lemma outputMatrix_eq_filter (τ : ℝ) {N : ℕ} (w : Path L N) :
    F.outputMatrix τ w =
      normalizeMatrix (F.pathFilter τ w * (F.pathFilter τ w).conjTranspose) := by
  unfold outputMatrix
  rw [F.runPath_eq_filter, normalizeMatrix_real_smul _
    (div_ne_zero (F.referencePathProbability_pos w).ne'
      (pow_ne_zero _ (Real.cosh_pos τ).ne'))]
  simp only [maximallyMixed, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul]
  exact normalizeMatrix_real_smul _ (inv_ne_zero (by positivity)) _

/-- The exact law of the signed-count label, including unreachable endpoints. -/
def endpointProbability (τ : ℝ) (N : ℕ) (x : Fin L → ℤ) : ℝ :=
  ∑ w : Path L N, if endpoint w = x then F.pathProbability τ w (maximallyMixed n) else 0

lemma endpointProbability_nonneg (τ : ℝ) (N : ℕ) (x : Fin L → ℤ) :
    0 ≤ F.endpointProbability τ N x := by
  apply Finset.sum_nonneg
  intro w _
  split_ifs
  · exact (F.pathProbability_pos τ w _ (maximallyMixed_posDef n)).le
  · rfl

end PauliFamily
end STS
