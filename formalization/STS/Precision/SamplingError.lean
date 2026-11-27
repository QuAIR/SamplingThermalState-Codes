-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.Reversal
import STS.Precision.ThermalTrace
import STS.Precision.PhysicalLikelihood
import STS.Model.Label
import STS.Sampler.AxisMixture

/-! From the analytic matrix remainder to the actual sampler's error probability. -/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder Matrix.Norms.L2Operator ENNReal

namespace STS.PauliFamily

open STS.Precision

variable {n L : ℕ} (F : PauliFamily n L)

def centeredTargetExponent (τ : ℝ) {N : ℕ} (w : Path L N) : Operator n :=
  (-(τ : ℂ)) • ∑ k, (signReal (w k).2 : ℂ) • F.centeredOperator (w k).1

lemma centeredTargetExponent_isHermitian (τ : ℝ) {N : ℕ} (w : Path L N) :
    (F.centeredTargetExponent τ w).IsHermitian := by
  exact (signedMatrixSum_isHermitian (fun k => F.centeredOperator (w k).1)
    (fun k => F.centeredOperator_isHermitian (w k).1) (fun k => (w k).2)).smul
      (by simpa using Hamiltonian.isSelfAdjoint_ofReal (-τ))

lemma centeredTargetExponent_trace (τ : ℝ) {N : ℕ} (w : Path L N) :
    (F.centeredTargetExponent τ w).trace = 0 := by
  simp [centeredTargetExponent, Matrix.trace_smul, Matrix.trace_sum,
    F.centeredOperator_trace]

lemma gibbsMatrix_label_eq_centered {N : ℕ} (β : ℝ) (w : Path L N) :
    gibbsMatrix β (F.label w) =
      normalizeMatrix (NormedSpace.exp
        (F.centeredTargetExponent (β * F.totalWeight / N) w)) := by
  rw [gibbsMatrix, F.thermalOperator_label_eq]
  exact F.normalize_exp_signed_sum_eq_centered _ w

lemma output_traceDistance_le_gram_error {N : ℕ} (β : ℝ) (w : Path L N) :
    traceDistance (F.outputMatrix (β * F.totalWeight / N) w) (gibbsMatrix β (F.label w)) ≤
      ‖F.centeredPathFilter (β * F.totalWeight / N) w *
          (F.centeredPathFilter (β * F.totalWeight / N) w).conjTranspose -
        NormedSpace.exp (F.centeredTargetExponent (β * F.totalWeight / N) w)‖ := by
  rw [F.outputMatrix_eq_centered, F.gibbsMatrix_label_eq_centered]
  exact traceDistance_normalize_le_opNorm _ _
    (F.centeredPathFilter_gram_posDef _ w).posSemidef
    (traceMass_pos_of_posDef _ (F.centeredPathFilter_gram_posDef _ w))
    (dim_le_exp_trace_of_traceless _ (F.centeredTargetExponent_isHermitian _ w)
      (F.centeredTargetExponent_trace _ w))

lemma output_traceDistance_le_one {N : ℕ} (β : ℝ) (w : Path L N) :
    traceDistance (F.outputMatrix (β * F.totalWeight / N) w) (gibbsMatrix β (F.label w)) ≤ 1 := by
  rw [F.outputMatrix_eq_centered, gibbsMatrix]
  exact traceDistance_normalize_le_one _ _
    (F.centeredPathFilter_gram_posDef _ w).posSemidef
    (thermalOperator_posDef β (F.label w)).posSemidef
    (traceMass_pos_of_posDef _ (F.centeredPathFilter_gram_posDef _ w))
    (partitionFunction_pos β (F.label w))

def samplingErrorEvent (β threshold : ℝ) (N : ℕ) : Finset (Path L N) := by
  classical
  exact Finset.univ.filter fun w => threshold <
    traceDistance (F.outputMatrix (β * F.totalWeight / N) w) (gibbsMatrix β (F.label w))

def fixedAxesErrorEvent (β threshold : ℝ) {N : ℕ} (axes : Fin N → Fin L) :
    Finset (SignWord N) := by
  classical
  exact Finset.univ.filter fun w => assemblePath axes w ∈ F.samplingErrorEvent β threshold N

lemma fixedAxesErrorEvent_subset_gramTail (β threshold : ℝ) {N : ℕ}
    (axes : Fin N → Fin L) :
    F.fixedAxesErrorEvent β threshold axes ⊆
      gramTail (fun k => F.centeredOperator (axes k)) (-(β * F.totalWeight / N)) threshold := by
  classical
  intro w hw
  have he := (Finset.mem_filter.mp (Finset.mem_filter.mp hw).2).2
  have hb := F.output_traceDistance_le_gram_error β (assemblePath axes w)
  apply Finset.mem_filter.mpr
  refine ⟨Finset.mem_univ _, ?_⟩
  simpa only [centeredPathFilter, centeredTargetExponent, assemblePath,
    signedMatrixSum, Complex.ofReal_neg] using he.trans_le hb

lemma reference_fixedAxesError_le {N : ℕ} (hN : 0 < N) {β : ℝ} (hβ : 0 < β)
    (axes : Fin N → Fin L) (p : ℕ) [Fact (1 ≤ (p : ℝ≥0∞))] (hp : 1 ≤ p)
    (hsmall : (β * F.totalWeight / N) * Real.sqrt ((N : ℝ) * (p : ℝ)) ≤ 1 / 2) :
    referenceEventMass (F.fixedAxesErrorEvent β
      (2 * Real.exp (3 / 2) * ((β * F.totalWeight / N) *
        Real.sqrt ((N : ℝ) * (p : ℝ))) ^ 3) axes) ≤
      (2 : ℝ) ^ n * Real.exp (-(p : ℝ)) := by
  classical
  have hτ : 0 < β * F.totalWeight / N :=
    div_pos (mul_pos hβ F.totalWeight_pos) (Nat.cast_pos.mpr hN)
  have h := reference_gramTail_le N hN (fun k => F.centeredOperator (axes k))
    (fun k => F.centeredOperator_isHermitian (axes k))
    (fun k => F.centeredOperator_zero_or_involution (axes k)) p hp
    (neg_ne_zero.mpr hτ.ne') (by simpa only [abs_neg, abs_of_pos hτ] using hsmall)
  have hs : referenceEventMass (F.fixedAxesErrorEvent β
      (2 * Real.exp (3 / 2) * ((β * F.totalWeight / N) *
        Real.sqrt ((N : ℝ) * (p : ℝ))) ^ 3) axes) ≤
      referenceEventMass (gramTail (fun k => F.centeredOperator (axes k))
        (-(β * F.totalWeight / N))
        (2 * Real.exp (3 / 2) * ((β * F.totalWeight / N) *
          Real.sqrt ((N : ℝ) * (p : ℝ))) ^ 3)) := by
    apply Finset.expect_le_expect
    intro w _
    have hsub := F.fixedAxesErrorEvent_subset_gramTail β
      (2 * Real.exp (3 / 2) * ((β * F.totalWeight / N) *
        Real.sqrt ((N : ℝ) * (p : ℝ))) ^ 3) axes
    split_ifs with hw hg
    · exact le_rfl
    · exact False.elim (hg (hsub hw))
    · norm_num
    · exact le_rfl
  apply hs.trans
  simpa only [abs_neg, abs_of_pos hτ, Qubits, Fintype.card_fin, Nat.cast_pow,
    Nat.cast_ofNat] using h

/-- A fully explicit precision, with logarithmic dependence on confidence. -/
def samplingPrecision (β δ : ℝ) (N : ℕ) : ℝ :=
  2 * Real.exp (3 / 2) * ((β * F.totalWeight / N) *
    Real.sqrt ((N : ℝ) * (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ))) ^ 3

lemma physical_fixedAxesError_le {N : ℕ} (hN : 0 < N) {β δ : ℝ}
    (hβ : 0 < β) (hδ : 0 < δ) (axes : Fin N → Fin L)
    (hsmall : (β * F.totalWeight / N) *
      Real.sqrt ((N : ℝ) * (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ)) ≤ 1 / 2) :
    F.physicalEventMass (β * F.totalWeight / N) axes (maximallyMixed n)
      (F.fixedAxesErrorEvent β (F.samplingPrecision β δ N) axes) ≤ δ := by
  let p := confidenceOrder ((2 : ℝ) ^ n) δ
  have hp : 1 ≤ p := one_le_confidenceOrder _ _
  letI : Fact (1 ≤ (p : ℝ≥0∞)) := ⟨by exact_mod_cast hp⟩
  apply F.physicalEventMass_le_delta_of_reference_tau _ axes _ (maximallyMixed_posDef n) _ hδ.le
  · exact stepVariance_le_of_scaled_step_le hp
      (div_nonneg (mul_pos hβ F.totalWeight_pos).le (Nat.cast_nonneg _)) hsmall
  · exact (F.reference_fixedAxesError_le hN hβ axes p hp hsmall).trans
      (confidenceOrder_failure_bound (by positivity) hδ)

/-- Probability under the sampler's true quantum trajectory law, after
averaging over all randomly selected Pauli axes. -/
lemma samplingError_probability_le {N : ℕ} (hN : 0 < N) {β δ : ℝ}
    (hβ : 0 < β) (hδ : 0 < δ)
    (hsmall : (β * F.totalWeight / N) *
      Real.sqrt ((N : ℝ) * (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ)) ≤ 1 / 2) :
    F.pathEventMass (β * F.totalWeight / N)
      (F.samplingErrorEvent β (F.samplingPrecision β δ N) N) ≤ δ := by
  apply F.pathEventMass_le_of_fixed_axes
  intro axes
  exact F.physical_fixedAxesError_le hN hβ hδ axes hsmall

end STS.PauliFamily

namespace STS.Precision

lemma scaled_step_eq_sqrt_ratio {N p : ℕ} (hN : 0 < N) (b : ℝ) :
    b / N * Real.sqrt ((N : ℝ) * (p : ℝ)) =
      b * Real.sqrt (p : ℝ) / Real.sqrt (N : ℝ) := by
  have hNs : Real.sqrt (N : ℝ) ≠ 0 :=
    (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hN)).ne'
  rw [Real.sqrt_mul (Nat.cast_nonneg N)]
  apply (eq_div_iff hNs).mpr
  calc
    b / N * (Real.sqrt (N : ℝ) * Real.sqrt (p : ℝ)) * Real.sqrt (N : ℝ) =
        b / N * Real.sqrt (N : ℝ) ^ 2 * Real.sqrt (p : ℝ) := by ring
    _ = b * Real.sqrt (p : ℝ) := by
      rw [Real.sq_sqrt (Nat.cast_nonneg N)]
      field_simp

lemma scaled_step_le_of_step_count {N p : ℕ} (hN : 0 < N) {b : ℝ}
    (hlarge : 4 * b ^ 2 * (p : ℝ) ≤ N) :
    b / N * Real.sqrt ((N : ℝ) * (p : ℝ)) ≤ 1 / 2 := by
  rw [scaled_step_eq_sqrt_ratio hN b]
  apply (div_le_iff₀ (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hN))).mpr
  have hsqN := Real.sq_sqrt (Nat.cast_nonneg N : (0 : ℝ) ≤ N)
  have hsqp := Real.sq_sqrt (Nat.cast_nonneg p : (0 : ℝ) ≤ p)
  nlinarith [Real.sqrt_nonneg (N : ℝ), sq_nonneg (b * Real.sqrt (p : ℝ))]

end STS.Precision

namespace STS.PauliFamily

open STS.Precision

variable {n L : ℕ} (F : PauliFamily n L)

lemma samplingError_probability_le_of_step_count {N : ℕ} (hN : 0 < N) {β δ : ℝ}
    (hβ : 0 < β) (hδ : 0 < δ)
    (hlarge : 4 * (β * F.totalWeight) ^ 2 *
      (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ) ≤ N) :
    F.pathEventMass (β * F.totalWeight / N)
      (F.samplingErrorEvent β (F.samplingPrecision β δ N) N) ≤ δ :=
  F.samplingError_probability_le hN hβ hδ (scaled_step_le_of_step_count hN hlarge)

lemma samplingPrecision_eq_cubic_rate {N : ℕ} (hN : 0 < N) (β δ : ℝ) :
    F.samplingPrecision β δ N =
      2 * Real.exp (3 / 2) * (β * F.totalWeight) ^ 3 *
        Real.sqrt (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ) ^ 3 /
          Real.sqrt (N : ℝ) ^ 3 := by
  rw [samplingPrecision, scaled_step_eq_sqrt_ratio hN]
  ring

lemma samplingPrecision_le_qubit_rate {N : ℕ} (hN : 0 < N) (hn : 1 ≤ n)
    {β δ : ℝ} (hβ : 0 ≤ β) (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    F.samplingPrecision β δ N ≤
      2 * Real.exp (3 / 2) * (β * F.totalWeight) ^ 3 *
        (Real.sqrt (n : ℝ) * Real.sqrt (3 + 2 * Real.log (1 / δ))) ^ 3 /
          Real.sqrt (N : ℝ) ^ 3 := by
  rw [F.samplingPrecision_eq_cubic_rate hN]
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply mul_le_mul_of_nonneg_left _ (by have := F.totalWeight_pos; positivity)
  apply pow_le_pow_left₀ (Real.sqrt_nonneg _) _ 3
  rw [← Real.sqrt_mul (Nat.cast_nonneg n)]
  exact Real.sqrt_le_sqrt (confidenceOrder_qubit_le_mul hn hδ hδ1)

end STS.PauliFamily
