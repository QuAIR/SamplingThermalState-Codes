-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitResources
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse

/-! The concrete angle in Appendix Theorem S6 and its two squared amplitudes. -/

noncomputable section

namespace STS.ThermalDriftCircuit

def rotationAngle (τ : ℝ) : ℝ :=
  Real.arccos (Real.sqrt (Real.exp (-τ / 2) / (2 * Real.cosh (τ / 2))))

lemma exp_weights_sum (τ : ℝ) :
    Real.exp (-τ / 2) / (2 * Real.cosh (τ / 2)) +
      Real.exp (τ / 2) / (2 * Real.cosh (τ / 2)) = 1 := by
  have hh := (Real.cosh_pos (τ / 2)).ne'
  have hsum : Real.exp (-τ / 2) + Real.exp (τ / 2) = 2 * Real.cosh (τ / 2) := by
    rw [Real.cosh_eq]
    rw [show -(τ / 2) = -τ / 2 by ring]
    ring
  rw [← add_div, hsum]
  exact div_self (mul_ne_zero (by norm_num) hh)

lemma exp_weight_mem_Icc (τ : ℝ) :
    Real.exp (-τ / 2) / (2 * Real.cosh (τ / 2)) ∈ Set.Icc (0 : ℝ) 1 := by
  constructor
  · positivity
  · have hsum := exp_weights_sum τ
    have hpos : 0 ≤ Real.exp (τ / 2) / (2 * Real.cosh (τ / 2)) := by positivity
    linarith

lemma rotationAngle_cos_sq (τ : ℝ) :
    Real.cos (rotationAngle τ) ^ 2 =
      Real.exp (-τ / 2) / (2 * Real.cosh (τ / 2)) := by
  have hw := exp_weight_mem_Icc τ
  have hs := Real.sqrt_nonneg (Real.exp (-τ / 2) / (2 * Real.cosh (τ / 2)))
  have hs1 : Real.sqrt (Real.exp (-τ / 2) / (2 * Real.cosh (τ / 2))) ≤ 1 := by
    exact (Real.sqrt_le_one).2 hw.2
  rw [rotationAngle, Real.cos_arccos (by linarith) hs1, Real.sq_sqrt hw.1]

lemma rotationAngle_sin_sq (τ : ℝ) :
    Real.sin (rotationAngle τ) ^ 2 =
      Real.exp (τ / 2) / (2 * Real.cosh (τ / 2)) := by
  have hnorm := Real.sin_sq_add_cos_sq (rotationAngle τ)
  rw [rotationAngle_cos_sq] at hnorm
  linarith [exp_weights_sum τ]

/-- Summing the equal fallback Kraus probabilities gives exactly p. -/
lemma rotationAngle_fallback (τ : ℝ) :
    2 * (Real.cos (rotationAngle τ) * Real.sin (rotationAngle τ)) ^ 2 =
      fallbackProbability τ := by
  rw [mul_pow, rotationAngle_cos_sq, rotationAngle_sin_sq]
  have hp : Real.exp (-τ / 2) * Real.exp (τ / 2) = 1 := by
    rw [← Real.exp_add, show -τ / 2 + τ / 2 = 0 by ring, Real.exp_zero]
  unfold fallbackProbability
  field_simp [(Real.cosh_pos (τ / 2)).ne']
  simpa only [neg_div] using hp

end STS.ThermalDriftCircuit
