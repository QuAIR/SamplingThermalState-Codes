-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.SamplingError
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! The parameter dependence of the precision estimate in the paper's notation. -/

noncomputable section

namespace STS.Precision

lemma sqrt_cube_eq_rpow {x : ℝ} (hx : 0 ≤ x) :
    Real.sqrt x ^ 3 = x ^ (3 / 2 : ℝ) := by
  rw [Real.sqrt_eq_rpow, ← Real.rpow_mul_natCast hx]
  norm_num

/-- All constants and logarithms are explicit; no temperature-dependent
factor is hidden in the prefactor. -/
def precisionRate (n N : ℕ) (weight β δ : ℝ) : ℝ :=
  2 * Real.exp (3 / 2) * (n : ℝ) ^ (3 / 2 : ℝ) * weight ^ 3 * β ^ 3 *
    (N : ℝ) ^ (-(3 / 2 : ℝ)) * (3 + 2 * Real.log (1 / δ)) ^ (3 / 2 : ℝ)

end STS.Precision

namespace STS.PauliFamily

open STS.Precision

variable {n L : ℕ} (F : PauliFamily n L)

lemma samplingPrecision_le_precisionRate {N : ℕ} (hN : 0 < N) (hn : 1 ≤ n)
    {β δ : ℝ} (hβ : 0 ≤ β) (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    F.samplingPrecision β δ N ≤ precisionRate n N F.totalWeight β δ := by
  have hlog : 0 ≤ Real.log (1 / δ) :=
    Real.log_nonneg ((le_div_iff₀ hδ).mpr (by simpa using hδ1))
  have h := F.samplingPrecision_le_qubit_rate hN hn hβ hδ hδ1
  simp only [mul_pow] at h
  rw [sqrt_cube_eq_rpow (Nat.cast_nonneg n),
    sqrt_cube_eq_rpow (by linarith : 0 ≤ 3 + 2 * Real.log (1 / δ)),
    sqrt_cube_eq_rpow (Nat.cast_nonneg N)] at h
  convert h using 1
  rw [precisionRate, Real.rpow_neg (Nat.cast_nonneg N)]
  ring

lemma samplingError_probability_le_precisionRate {N : ℕ} (hN : 0 < N) (hn : 1 ≤ n)
    {β δ : ℝ} (hβ : 0 < β) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hlarge : 4 * (β * F.totalWeight) ^ 2 *
      (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ) ≤ N) :
    F.pathEventMass (β * F.totalWeight / N)
      (F.samplingErrorEvent β (precisionRate n N F.totalWeight β δ) N) ≤ δ := by
  classical
  apply le_trans _ (F.samplingError_probability_le_of_step_count hN hβ hδ hlarge)
  apply Finset.sum_le_sum
  intro w _
  have hp := (F.pathProbability_pos (β * F.totalWeight / N) w _
    (STS.maximallyMixed_posDef n)).le
  have hsub : w ∈ F.samplingErrorEvent β (precisionRate n N F.totalWeight β δ) N →
      w ∈ F.samplingErrorEvent β (F.samplingPrecision β δ N) N := by
    intro hw
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_univ _, ?_⟩
    exact (F.samplingPrecision_le_precisionRate hN hn hβ.le hδ hδ1).trans_lt
      (Finset.mem_filter.mp hw).2
  split_ifs with hleft hright
  · exact le_rfl
  · exact False.elim (hright (hsub hleft))
  · exact hp
  · exact le_rfl

end STS.PauliFamily
