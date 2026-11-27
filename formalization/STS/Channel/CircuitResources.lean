-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Algebra.Ring.GeomSum
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Tactic

/-!
Scalar identities for the original three-outcome implementation's retry loop.
These lemmas will be connected to the explicitly computed circuit branches;
they do not assert circuit correctness or an unproved gate-count bound.
-/

noncomputable section

open scoped BigOperators

namespace STS
namespace ThermalDriftCircuit

/-- Failure coefficient in Appendix Theorem S6. -/
def fallbackProbability (τ : ℝ) : ℝ := 1 / (2 * Real.cosh (τ / 2) ^ 2)

lemma fallbackProbability_pos (τ : ℝ) : 0 < fallbackProbability τ := by
  unfold fallbackProbability
  exact div_pos (by norm_num) (mul_pos (by norm_num) (sq_pos_of_pos (Real.cosh_pos _)))

lemma fallbackProbability_le_half (τ : ℝ) : fallbackProbability τ ≤ 1 / 2 := by
  have hden : 0 < 2 * Real.cosh (τ / 2) ^ 2 := by positivity
  have hsq : 1 ≤ Real.cosh (τ / 2) ^ 2 := by
    rw [Real.cosh_sq]
    nlinarith [sq_nonneg (Real.sinh (τ / 2))]
  rw [fallbackProbability, div_le_iff₀ hden]
  nlinarith

lemma fallbackProbability_lt_one (τ : ℝ) : fallbackProbability τ < 1 := by
  have := fallbackProbability_le_half τ
  linarith

/-- The total coefficient of stopping in one of the first `k` attempts. -/
def successCoefficient (τ : ℝ) (k : ℕ) : ℝ :=
  ∑ i ∈ Finset.range k, fallbackProbability τ ^ i * (1 - fallbackProbability τ)

lemma successCoefficient_eq (τ : ℝ) (k : ℕ) :
    successCoefficient τ k = 1 - fallbackProbability τ ^ k := by
  unfold successCoefficient
  rw [← Finset.sum_mul]
  exact geom_sum_mul_neg _ _

/-- Independent of the input state, the fallback coefficient after `k`
iterations is bounded by the corresponding fair-coin tail. -/
lemma fallback_power_le (τ : ℝ) (k : ℕ) :
    fallbackProbability τ ^ k ≤ (1 / 2 : ℝ) ^ k := by
  exact pow_le_pow_left₀ (fallbackProbability_pos τ).le (fallbackProbability_le_half τ) k

lemma successCoefficient_ge (τ : ℝ) (k : ℕ) :
    1 - (1 / 2 : ℝ) ^ k ≤ successCoefficient τ k := by
  rw [successCoefficient_eq]
  linarith [fallback_power_le τ k]

/-- A chosen finite retry cap yields the desired failure tolerance once its
explicit geometric tail fits that tolerance. -/
lemma successCoefficient_ge_of_tail (τ δ : ℝ) (k : ℕ)
    (h : (1 / 2 : ℝ) ^ k ≤ δ) :
    1 - δ ≤ successCoefficient τ k := by
  have := successCoefficient_ge τ k
  linarith

/-- An explicit finite cap, with no asymptotic constant hidden in the choice. -/
def retryCap (δ : ℝ) : ℕ := ⌈Real.logb (1 / 2) δ⌉₊

lemma retryCap_tail {δ : ℝ} (hδ : 0 < δ) :
    (1 / 2 : ℝ) ^ retryCap δ ≤ δ := by
  have h := (Real.logb_le_iff_le_rpow_of_base_lt_one
    (b := (1 / 2 : ℝ)) (by norm_num) (by norm_num) hδ).1
      (Nat.le_ceil (Real.logb (1 / 2) δ))
  simpa only [Real.rpow_natCast, retryCap] using h

lemma retryCap_lt_log_add_one {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    (retryCap δ : ℝ) < Real.log (1 / δ) / Real.log 2 + 1 := by
  have hnonneg : 0 ≤ Real.logb (1 / 2) δ :=
    Real.logb_nonneg_of_base_lt_one (by norm_num) (by norm_num) hδ hδ1
  have h := Nat.ceil_lt_add_one hnonneg
  have heq : Real.logb (1 / 2) δ = Real.log (1 / δ) / Real.log 2 := by
    simp [Real.logb, Real.log_div, div_neg, neg_div]
  simpa only [retryCap, heq] using h

lemma retryCap_success {δ : ℝ} (τ : ℝ) (hδ : 0 < δ) :
    1 - δ ≤ successCoefficient τ (retryCap δ) :=
  successCoefficient_ge_of_tail τ δ (retryCap δ) (retryCap_tail hδ)

/-- Exact coefficient relating the successful approximate branch to the
normalized ideal instrument. -/
lemma successful_branch_scale (τ : ℝ) :
    (1 - fallbackProbability τ) / (2 * Real.cosh τ) =
      1 / (4 * Real.cosh (τ / 2) ^ 2) := by
  have hc : Real.cosh τ ≠ 0 := (Real.cosh_pos τ).ne'
  have hh : Real.cosh (τ / 2) ≠ 0 := (Real.cosh_pos (τ / 2)).ne'
  have hdouble := Real.cosh_two_mul (τ / 2)
  have hsq := Real.cosh_sq_sub_sinh_sq (τ / 2)
  have hcosh : Real.cosh τ = 2 * Real.cosh (τ / 2) ^ 2 - 1 := by
    rw [show 2 * (τ / 2) = τ by ring] at hdouble
    nlinarith
  have hd : 2 * Real.cosh (τ / 2) ^ 2 - 1 ≠ 0 := by
    rw [← hcosh]
    exact hc
  unfold fallbackProbability
  rw [hcosh]
  field_simp [hh, hd]
  <;> ring

end ThermalDriftCircuit
end STS
