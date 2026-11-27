-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.Expectation
import STS.Precision.Likelihood
import STS.Precision.TailTransfer
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.Calculus.MeanValue

/-!
The finite likelihood is constructed from the actual quantum branches at
fixed Pauli axes. Its bias bound follows from positivity of the evolving
state, rather than being an extra probabilistic hypothesis.
-/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder

namespace STS.Precision

def assemblePath {L N : ℕ} (axes : Fin N → Fin L) (w : SignWord N) : Path L N :=
  fun k => (axes k, w k)

lemma assemblePath_cons {L N : ℕ} (axes : Fin (N + 1) → Fin L)
    (b : Bool) (w : SignWord N) :
    assemblePath axes (Fin.cons b w) =
      Fin.cons (axes 0, b) (assemblePath (Fin.tail axes) w) := by
  funext k
  refine Fin.cases ?_ (fun i => ?_) k <;> simp [assemblePath, Fin.tail]

lemma rescale_normalizeMatrix {n : ℕ} (A : Operator n) (hA : traceMass A ≠ 0) :
    ((traceMass A : ℝ) : ℂ) • normalizeMatrix A = A := by
  simp [normalizeMatrix, smul_smul, hA]

lemma hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (Real.cosh x ^ 2)⁻¹ x := by
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) (Real.cosh_pos x).ne'
  have hfun : (Real.sinh / Real.cosh : ℝ → ℝ) = Real.tanh := by
    funext y
    exact (Real.tanh_eq_sinh_div_cosh y).symm
  rw [hfun] at h
  simpa only [← pow_two, Real.cosh_sq_sub_sinh_sq, one_div] using h

lemma abs_tanh_le_abs (x : ℝ) : |Real.tanh x| ≤ |x| := by
  have hd : ∀ y ∈ (Set.univ : Set ℝ), DifferentiableAt ℝ Real.tanh y :=
    fun y _ => (hasDerivAt_tanh y).differentiableAt
  have hnorm : ∀ y ∈ (Set.univ : Set ℝ), ‖deriv Real.tanh y‖ ≤ 1 := by
    intro y _
    rw [(hasDerivAt_tanh y).deriv, Real.norm_eq_abs,
      abs_of_nonneg (inv_nonneg.mpr (sq_nonneg _))]
    apply inv_le_one_of_one_le₀
    nlinarith [Real.cosh_sq y, sq_nonneg (Real.sinh y)]
  have h := Convex.norm_image_sub_le_of_norm_deriv_le hd hnorm (convex_univ : Convex ℝ (Set.univ : Set ℝ))
    (Set.mem_univ (0 : ℝ)) (Set.mem_univ x)
  simpa [Real.norm_eq_abs] using h

lemma tanh_sq_le_sq (x : ℝ) : Real.tanh x ^ 2 ≤ x ^ 2 := by
  simpa using pow_le_pow_left₀ (abs_nonneg (Real.tanh x)) (abs_tanh_le_abs x) 2

end STS.Precision

namespace STS.PauliFamily

open STS.Precision

variable {n L : ℕ} (F : STS.PauliFamily n L)

def axisPathMass {N : ℕ} (axes : Fin N → Fin L) : ℝ :=
  ∏ k, F.axisProbability (axes k)

lemma axisPathMass_pos {N : ℕ} (axes : Fin N → Fin L) : 0 < F.axisPathMass axes :=
  Finset.prod_pos fun k _ => F.axisProbability_pos (axes k)

lemma axisPathMass_succ {N : ℕ} (axes : Fin (N + 1) → Fin L) :
    F.axisPathMass axes = F.axisProbability (axes 0) * F.axisPathMass (Fin.tail axes) := by
  simp [axisPathMass, Fin.prod_univ_succ, Fin.tail]

def physicalBias (j : Fin L) (A : Operator n) : ℝ :=
  traceMass (F.operator j * normalizeMatrix A)

lemma physicalBias_le_one (j : Fin L) (A : Operator n) (hA : A.PosDef) :
    |F.physicalBias j A| ≤ 1 := F.normalized_pauliExpectation_le_one j A hA

def nextMatrix (τ : ℝ) (j : Fin L) (b : Bool) (A : Operator n) : Operator n :=
  F.driftBranch τ j b (normalizeMatrix A)

lemma nextMatrix_posDef (τ : ℝ) (j : Fin L) (b : Bool) (A : Operator n)
    (hA : A.PosDef) : (F.nextMatrix τ j b A).PosDef :=
  F.driftBranch_posDef τ j b _ (normalizeMatrix_posDef A hA)

lemma stepLikelihood_eq_nextMatrix_trace (τ : ℝ) (j : Fin L) (b : Bool)
    (A : Operator n) (hA : A.PosDef) :
    stepLikelihood (-Real.tanh τ) (F.physicalBias j A) b =
      2 * traceMass (F.nextMatrix τ j b A) := by
  rw [nextMatrix, F.normalized_driftBranch_trace τ j b A hA]
  unfold stepLikelihood physicalBias
  ring

def physicalLikelihood (τ : ℝ) : (N : ℕ) → (Fin N → Fin L) →
    Operator n → SignWord N → ℝ
  | 0, _, _, _ => 1
  | N + 1, axes, A, w =>
      stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) (w 0) *
        physicalLikelihood τ N (Fin.tail axes)
          (F.nextMatrix τ (axes 0) (w 0) A) (Fin.tail w)

@[simp] lemma physicalLikelihood_zero (τ : ℝ) (axes : Fin 0 → Fin L)
    (A : Operator n) (w : SignWord 0) : F.physicalLikelihood τ 0 axes A w = 1 := rfl

@[simp] lemma physicalLikelihood_cons (τ : ℝ) {N : ℕ}
    (axes : Fin (N + 1) → Fin L) (A : Operator n) (b : Bool) (w : SignWord N) :
    F.physicalLikelihood τ (N + 1) axes A (Fin.cons b w) =
      stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) b *
        F.physicalLikelihood τ N (Fin.tail axes)
          (F.nextMatrix τ (axes 0) b A) w := by
  simp [physicalLikelihood]

lemma physicalLikelihood_pos (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L)
    (A : Operator n) (hA : A.PosDef) (w : SignWord N) :
    0 < F.physicalLikelihood τ N axes A w := by
  induction N generalizing A with
  | zero => exact zero_lt_one
  | succ N ih =>
      rw [physicalLikelihood, F.stepLikelihood_eq_nextMatrix_trace τ _ _ A hA]
      exact mul_pos (mul_pos (by norm_num)
        (traceMass_pos_of_posDef _ (F.nextMatrix_posDef τ _ _ A hA)))
        (ih _ _ (F.nextMatrix_posDef τ _ _ A hA) _)

lemma uniformAverage_physicalLikelihood (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L)
    (A : Operator n) : uniformAverage N (F.physicalLikelihood τ N axes A) = 1 := by
  induction N generalizing A with
  | zero => simp [physicalLikelihood]
  | succ N ih =>
      rw [uniformAverage_succ]
      simp only [physicalLikelihood_cons, uniformAverage_mul_left, ih, mul_one]
      exact stepLikelihood_mean _ _

lemma pathProbability_real_smul (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n) (r : ℝ) :
    F.pathProbability τ w ((r : ℂ) • A) = r * F.pathProbability τ w A := by
  unfold STS.PauliFamily.pathProbability
  rw [F.runPath_real_smul, traceMass_real_smul]

lemma pathProbability_eq_mass_mul_normalized (τ : ℝ) {N : ℕ} (w : Path L N)
    (A : Operator n) (hA : A.PosDef) :
    F.pathProbability τ w A = traceMass A * F.pathProbability τ w (normalizeMatrix A) := by
  nth_rw 1 [← rescale_normalizeMatrix A (traceMass_pos_of_posDef A hA).ne']
  exact F.pathProbability_real_smul τ w _ _

/-- The complete path probability splits into the axis law, the fair-sign
mass, and the likelihood derived from the physical branches. -/
lemma pathProbability_assemble_eq_likelihood (τ : ℝ) (N : ℕ)
    (axes : Fin N → Fin L) (A : Operator n) (hA : A.PosDef) (w : SignWord N) :
    F.pathProbability τ (assemblePath axes w) (normalizeMatrix A) =
      F.axisPathMass axes * F.physicalLikelihood τ N axes A w / (2 : ℝ) ^ N := by
  induction N generalizing A with
  | zero =>
      simp [STS.PauliFamily.pathProbability, axisPathMass,
        normalizeMatrix_traceMass A (traceMass_pos_of_posDef A hA).ne']
  | succ N ih =>
      rw [show w = Fin.cons (w 0) (Fin.tail w) from (Fin.cons_self_tail w).symm]
      rw [assemblePath_cons]
      change traceMass (F.runPath τ (assemblePath (Fin.tail axes) (Fin.tail w))
        ((F.axisProbability (axes 0) : ℂ) • F.nextMatrix τ (axes 0) (w 0) A)) = _
      rw [F.runPath_real_smul, traceMass_real_smul]
      change F.axisProbability (axes 0) * F.pathProbability τ
        (assemblePath (Fin.tail axes) (Fin.tail w)) (F.nextMatrix τ (axes 0) (w 0) A) = _
      rw [F.pathProbability_eq_mass_mul_normalized τ _ _ (F.nextMatrix_posDef τ _ _ A hA),
        ih _ _ (F.nextMatrix_posDef τ _ _ A hA), F.physicalLikelihood_cons,
        F.axisPathMass_succ, F.stepLikelihood_eq_nextMatrix_trace τ _ _ A hA, pow_succ]
      ring

lemma pathProbability_mixed_assemble_eq_likelihood (τ : ℝ) (N : ℕ)
    (axes : Fin N → Fin L) (w : SignWord N) :
    F.pathProbability τ (assemblePath axes w) (maximallyMixed n) =
      F.axisPathMass axes * F.physicalLikelihood τ N axes (maximallyMixed n) w / (2 : ℝ) ^ N := by
  have h := F.pathProbability_assemble_eq_likelihood τ N axes (maximallyMixed n)
    (maximallyMixed_posDef n) w
  simpa only [normalizeMatrix, maximallyMixed_traceMass, inv_one, Complex.ofReal_one, one_smul] using h

/-- The physical likelihood has the same dimension-free second moment as
an adapted fair-coin likelihood, since each true state bias is at most one. -/
lemma physicalLikelihood_secondMoment_le (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L)
    (A : Operator n) (hA : A.PosDef) :
    uniformAverage N (fun w => F.physicalLikelihood τ N axes A w ^ 2) ≤
      (1 + Real.tanh τ ^ 2) ^ N := by
  induction N generalizing A with
  | zero => simp
  | succ N ih =>
      rw [uniformAverage_succ]
      simp only [physicalLikelihood_cons, mul_pow, uniformAverage_mul_left]
      have ht := mul_le_mul_of_nonneg_left
        (ih (Fin.tail axes) _ (F.nextMatrix_posDef τ (axes 0) true A hA))
        (sq_nonneg (stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) true))
      have hf := mul_le_mul_of_nonneg_left
        (ih (Fin.tail axes) _ (F.nextMatrix_posDef τ (axes 0) false A hA))
        (sq_nonneg (stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) false))
      have hb : F.physicalBias (axes 0) A ^ 2 ≤ 1 :=
        (sq_le_one_iff_abs_le_one _).mpr (F.physicalBias_le_one (axes 0) A hA)
      have hab : (-Real.tanh τ * F.physicalBias (axes 0) A) ^ 2 ≤ Real.tanh τ ^ 2 := by
        nlinarith [mul_le_mul_of_nonneg_left hb (sq_nonneg (Real.tanh τ))]
      calc
        _ ≤ (stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) true ^ 2 *
              (1 + Real.tanh τ ^ 2) ^ N +
            stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) false ^ 2 *
              (1 + Real.tanh τ ^ 2) ^ N) / 2 := by linarith
        _ = ((stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) true ^ 2 +
              stepLikelihood (-Real.tanh τ) (F.physicalBias (axes 0) A) false ^ 2) / 2) *
            (1 + Real.tanh τ ^ 2) ^ N := by ring
        _ = (1 + (-Real.tanh τ * F.physicalBias (axes 0) A) ^ 2) *
            (1 + Real.tanh τ ^ 2) ^ N := by rw [stepLikelihood_secondMoment]
        _ ≤ (1 + Real.tanh τ ^ 2) * (1 + Real.tanh τ ^ 2) ^ N :=
          mul_le_mul_of_nonneg_right (by linarith) (by positivity)
        _ = (1 + Real.tanh τ ^ 2) ^ (N + 1) := by rw [pow_succ]; ring

lemma physicalLikelihood_secondMoment_le_exp (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L)
    (A : Operator n) (hA : A.PosDef) :
    uniformAverage N (fun w => F.physicalLikelihood τ N axes A w ^ 2) ≤
      Real.exp ((N : ℝ) * Real.tanh τ ^ 2) := by
  calc
    _ ≤ (1 + Real.tanh τ ^ 2) ^ N := F.physicalLikelihood_secondMoment_le τ N axes A hA
    _ ≤ Real.exp (Real.tanh τ ^ 2) ^ N :=
      pow_le_pow_left₀ (by positivity)
        (by simpa [add_comm] using Real.add_one_le_exp (Real.tanh τ ^ 2)) N
    _ = _ := (Real.exp_nat_mul (Real.tanh τ ^ 2) N).symm

def physicalEventMass (τ : ℝ) {N : ℕ} (axes : Fin N → Fin L)
    (A : Operator n) (event : Finset (SignWord N)) : ℝ :=
  uniformAverage N fun w => if w ∈ event then F.physicalLikelihood τ N axes A w else 0

lemma physicalEventMass_nonneg (τ : ℝ) {N : ℕ} (axes : Fin N → Fin L)
    (A : Operator n) (hA : A.PosDef) (event : Finset (SignWord N)) :
    0 ≤ F.physicalEventMass τ axes A event := by
  apply uniformAverage_nonneg
  intro w
  split_ifs
  · exact (F.physicalLikelihood_pos τ N axes A hA w).le
  · exact le_rfl

@[simp] lemma physicalEventMass_univ (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L) (A : Operator n) :
    F.physicalEventMass τ axes A (Finset.univ : Finset (SignWord N)) = 1 := by
  simp [physicalEventMass, F.uniformAverage_physicalLikelihood]

lemma physicalEventMass_le_one (τ : ℝ) {N : ℕ} (axes : Fin N → Fin L)
    (A : Operator n) (hA : A.PosDef) (event : Finset (SignWord N)) :
    F.physicalEventMass τ axes A event ≤ 1 := by
  rw [← F.uniformAverage_physicalLikelihood τ N axes A]
  apply Finset.expect_le_expect
  intro w _
  split_ifs
  · exact le_rfl
  · exact (F.physicalLikelihood_pos τ N axes A hA w).le

lemma sum_pathProbability_assemble_event (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L)
    (A : Operator n) (hA : A.PosDef) (event : Finset (SignWord N)) :
    (∑ w : SignWord N, if w ∈ event then
      F.pathProbability τ (assemblePath axes w) (normalizeMatrix A) else 0) =
      F.axisPathMass axes * F.physicalEventMass τ axes A event := by
  rw [physicalEventMass, uniformAverage_eq_sum, ← mul_div_assoc, Finset.mul_sum, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro w _
  rw [F.pathProbability_assemble_eq_likelihood τ N axes A hA]
  split_ifs <;> simp

lemma sum_pathProbability_mixed_assemble_event (τ : ℝ) (N : ℕ) (axes : Fin N → Fin L)
    (event : Finset (SignWord N)) :
    (∑ w : SignWord N, if w ∈ event then
      F.pathProbability τ (assemblePath axes w) (maximallyMixed n) else 0) =
      F.axisPathMass axes * F.physicalEventMass τ axes (maximallyMixed n) event := by
  have h := F.sum_pathProbability_assemble_event τ N axes (maximallyMixed n)
    (maximallyMixed_posDef n) event
  simpa only [normalizeMatrix, maximallyMixed_traceMass, inv_one, Complex.ofReal_one, one_smul] using h

lemma physicalEventMass_sq_le (τ : ℝ) {N : ℕ} (axes : Fin N → Fin L)
    (A : Operator n) (event : Finset (SignWord N)) :
    F.physicalEventMass τ axes A event ^ 2 ≤
      uniformAverage N (fun w => F.physicalLikelihood τ N axes A w ^ 2) *
        referenceEventMass event := by
  classical
  have h := Finset.expect_mul_sq_le_sq_mul_sq (Finset.univ : Finset (SignWord N))
    (F.physicalLikelihood τ N axes A) (fun w => if w ∈ event then (1 : ℝ) else 0)
  simpa [physicalEventMass, referenceEventMass, uniformAverage, mul_ite] using h

/-- The fair-sign event estimate transfers to the actual quantum process
with no assumed martingale or moment condition. -/
lemma physicalEventMass_le_delta_of_reference (τ : ℝ) {N : ℕ}
    (axes : Fin N → Fin L) (A : Operator n) (hA : A.PosDef)
    (event : Finset (SignWord N)) {δ : ℝ} (hδ : 0 ≤ δ)
    (hsmall : (N : ℝ) * Real.tanh τ ^ 2 ≤ 1 / 4)
    (hevent : referenceEventMass event ≤ Real.exp (-1) * δ ^ 2) :
    F.physicalEventMass τ axes A event ≤ δ := by
  apply le_of_sq_le_sq _ hδ
  calc
    F.physicalEventMass τ axes A event ^ 2 ≤
        Real.exp ((N : ℝ) * Real.tanh τ ^ 2) * referenceEventMass event :=
      (F.physicalEventMass_sq_le τ axes A event).trans
        (mul_le_mul_of_nonneg_right (F.physicalLikelihood_secondMoment_le_exp τ N axes A hA)
          (referenceEventMass_nonneg event))
    _ ≤ Real.exp (1 / 4) * (Real.exp (-1) * δ ^ 2) :=
      mul_le_mul (Real.exp_le_exp.mpr hsmall) hevent
        (referenceEventMass_nonneg event) (Real.exp_nonneg _)
    _ = Real.exp (-(3 / 4 : ℝ)) * δ ^ 2 := by
      rw [← mul_assoc, ← Real.exp_add]
      norm_num
    _ ≤ δ ^ 2 := by
      have he : Real.exp (-(3 / 4 : ℝ)) ≤ 1 := by
        simpa using Real.exp_le_exp.mpr (by norm_num : -(3 / 4 : ℝ) ≤ 0)
      simpa using mul_le_mul_of_nonneg_right he (sq_nonneg δ)

lemma physicalEventMass_le_delta_of_reference_tau (τ : ℝ) {N : ℕ}
    (axes : Fin N → Fin L) (A : Operator n) (hA : A.PosDef)
    (event : Finset (SignWord N)) {δ : ℝ} (hδ : 0 ≤ δ)
    (hsmall : (N : ℝ) * τ ^ 2 ≤ 1 / 4)
    (hevent : referenceEventMass event ≤ Real.exp (-1) * δ ^ 2) :
    F.physicalEventMass τ axes A event ≤ δ :=
  F.physicalEventMass_le_delta_of_reference τ axes A hA event hδ
    ((mul_le_mul_of_nonneg_left (tanh_sq_le_sq τ) (Nat.cast_nonneg N)).trans hsmall) hevent

end STS.PauliFamily
