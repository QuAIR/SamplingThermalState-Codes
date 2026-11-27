-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.Likelihood
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.Floor.Semiring
import Mathlib.Tactic

/-!
Finite-moment tails and the scalar confidence calculation used to transfer
the fair-sign estimate to the adapted sampler.
-/

noncomputable section

open scoped BigOperators

namespace STS.Precision

/-- Markov's inequality on the finite space of sign words, before division
by the threshold. -/
lemma referenceEventMass_mul_pow_le_moment {N : ℕ} (f : SignWord N → ℝ)
    (hf : ∀ w, 0 ≤ f w) (p : ℕ) {threshold : ℝ} (ht : 0 ≤ threshold)
    (event : Finset (SignWord N)) (hevent : ∀ w ∈ event, threshold ≤ f w) :
    threshold ^ p * referenceEventMass event ≤ uniformAverage N (fun w => f w ^ p) := by
  rw [referenceEventMass, ← uniformAverage_mul_left]
  apply Finset.expect_le_expect
  intro w _
  by_cases hw : w ∈ event
  · simpa [hw] using pow_le_pow_left₀ ht (hevent w hw) p
  · simpa [hw] using pow_nonneg (hf w) p

lemma referenceEventMass_le_moment_div {N : ℕ} (f : SignWord N → ℝ)
    (hf : ∀ w, 0 ≤ f w) (p : ℕ) {threshold : ℝ} (ht : 0 < threshold)
    (event : Finset (SignWord N)) (hevent : ∀ w ∈ event, threshold ≤ f w) :
    referenceEventMass event ≤ uniformAverage N (fun w => f w ^ p) / threshold ^ p := by
  apply (le_div_iff₀ (pow_pos ht p)).mpr
  simpa only [mul_comm] using
    referenceEventMass_mul_pow_le_moment f hf p ht.le event hevent

/-- Choosing `e` times the moment scale gives the exponential tail in the
integer moment order. -/
lemma referenceEventMass_le_exp_of_moment {N : ℕ} (f : SignWord N → ℝ)
    (hf : ∀ w, 0 ≤ f w) (p : ℕ) {scale dimension : ℝ} (hs : 0 < scale)
    (hmoment : uniformAverage N (fun w => f w ^ p) ≤ dimension * scale ^ p)
    (event : Finset (SignWord N))
    (hevent : ∀ w ∈ event, Real.exp 1 * scale ≤ f w) :
    referenceEventMass event ≤ dimension * Real.exp (-(p : ℝ)) := by
  have hpow : Real.exp 1 ^ p = Real.exp (p : ℝ) := by
    simpa using (Real.exp_nat_mul 1 p).symm
  calc
    referenceEventMass event ≤
        uniformAverage N (fun w => f w ^ p) / (Real.exp 1 * scale) ^ p :=
      referenceEventMass_le_moment_div f hf p (mul_pos (Real.exp_pos _) hs) event hevent
    _ ≤ dimension * scale ^ p / (Real.exp 1 * scale) ^ p :=
      div_le_div_of_nonneg_right hmoment (pow_nonneg (mul_pos (Real.exp_pos _) hs).le p)
    _ = dimension * Real.exp (-(p : ℝ)) := by
      rw [mul_pow, hpow, mul_div_mul_right _ _ (pow_ne_zero _ hs.ne'),
        div_eq_mul_inv, ← Real.exp_neg]

/-- The confidence exponent can absorb both the matrix dimension and the
square required by likelihood transfer. -/
lemma dimension_exp_neg_le_failure {dimension δ : ℝ} (hd : 0 < dimension)
    (hδ : 0 < δ) {p : ℕ}
    (hp : Real.log dimension + 2 * Real.log (1 / δ) + 1 ≤ (p : ℝ)) :
    dimension * Real.exp (-(p : ℝ)) ≤ Real.exp (-1) * δ ^ 2 := by
  have hp' : Real.log dimension - 2 * Real.log δ + 1 ≤ (p : ℝ) := by
    simpa only [one_div, Real.log_inv, mul_neg, sub_eq_add_neg] using hp
  calc
    dimension * Real.exp (-(p : ℝ)) = Real.exp (Real.log dimension - (p : ℝ)) := by
      rw [sub_eq_add_neg, Real.exp_add, Real.exp_log hd]
    _ ≤ Real.exp (2 * Real.log δ - 1) := Real.exp_le_exp.mpr (by linarith)
    _ = Real.exp (-1) * Real.exp (Real.log δ + Real.log δ) := by
      rw [← Real.exp_add]
      congr 1
      ring
    _ = Real.exp (-1) * δ ^ 2 := by
      rw [Real.exp_add, Real.exp_log hδ, pow_two]

/-- Under the small-parameter branch, the likelihood second moment costs
less than the reserve built into the fair-sign failure probability. -/
lemma tiltedEventMass_le_delta_of_reference {a δ : ℝ} (bias : List Bool → ℝ)
    (hbias : ∀ history, |bias history| ≤ 1) {N : ℕ}
    (history : List Bool) (event : Finset (SignWord N))
    (hδ : 0 ≤ δ) (ha : (N : ℝ) * a ^ 2 ≤ 1 / 4)
    (hevent : referenceEventMass event ≤ Real.exp (-1) * δ ^ 2) :
    tiltedEventMass a bias history event ≤ δ := by
  apply le_of_sq_le_sq _ hδ
  calc
    tiltedEventMass a bias history event ^ 2 ≤
        Real.exp ((N : ℝ) * a ^ 2) * referenceEventMass event :=
      (tiltedEventMass_sq_le a bias history event).trans
        (mul_le_mul_of_nonneg_right (likelihood_secondMoment_le_exp a bias hbias N history)
          (referenceEventMass_nonneg event))
    _ ≤ Real.exp (1 / 4) * (Real.exp (-1) * δ ^ 2) :=
      mul_le_mul (Real.exp_le_exp.mpr ha) hevent
        (referenceEventMass_nonneg event) (Real.exp_nonneg _)
    _ = Real.exp (-(3 / 4 : ℝ)) * δ ^ 2 := by
      rw [← mul_assoc, ← Real.exp_add]
      norm_num
    _ ≤ δ ^ 2 := by
      have he : Real.exp (-(3 / 4 : ℝ)) ≤ 1 := by
        simpa using Real.exp_le_exp.mpr (by norm_num : -(3 / 4 : ℝ) ≤ 0)
      simpa using mul_le_mul_of_nonneg_right he (sq_nonneg δ)

/-- A canonical integer moment order, with no free concentration parameter
remaining in the final sampling statement. -/
def confidenceOrder (dimension δ : ℝ) : ℕ :=
  max 1 ⌈Real.log dimension + 2 * Real.log (1 / δ) + 1⌉₊

lemma confidenceOrder_pos (dimension δ : ℝ) : 0 < confidenceOrder dimension δ :=
  lt_of_lt_of_le Nat.zero_lt_one (le_max_left _ _)

lemma one_le_confidenceOrder (dimension δ : ℝ) : 1 ≤ confidenceOrder dimension δ :=
  le_max_left _ _

lemma confidenceOrder_lower (dimension δ : ℝ) :
    Real.log dimension + 2 * Real.log (1 / δ) + 1 ≤
      (confidenceOrder dimension δ : ℝ) := by
  apply (Nat.le_ceil _).trans
  exact_mod_cast (le_max_right 1 ⌈Real.log dimension + 2 * Real.log (1 / δ) + 1⌉₊)

lemma confidenceOrder_upper {dimension δ : ℝ} (hd : 1 ≤ dimension)
    (hδ : 0 < δ) (hδ_one : δ ≤ 1) :
    (confidenceOrder dimension δ : ℝ) ≤
      Real.log dimension + 2 * Real.log (1 / δ) + 2 := by
  have hlogd : 0 ≤ Real.log dimension := Real.log_nonneg hd
  have hinv : 1 ≤ 1 / δ := (le_div_iff₀ hδ).mpr (by simpa using hδ_one)
  have hlogδ : 0 ≤ Real.log (1 / δ) := Real.log_nonneg hinv
  have hx : 0 < Real.log dimension + 2 * Real.log (1 / δ) + 1 := by linarith
  have hceil : 1 ≤ ⌈Real.log dimension + 2 * Real.log (1 / δ) + 1⌉₊ :=
    Nat.one_le_ceil_iff.mpr hx
  rw [confidenceOrder, max_eq_right hceil]
  have h := Nat.ceil_lt_add_one hx.le
  linarith

lemma confidenceOrder_qubit_upper (n : ℕ) {δ : ℝ} (hδ : 0 < δ)
    (hδ_one : δ ≤ 1) :
    (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ) ≤
      (n : ℝ) * Real.log 2 + 2 * Real.log (1 / δ) + 2 := by
  simpa only [Real.log_pow] using confidenceOrder_upper
    (one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2) : (1 : ℝ) ≤ 2 ^ n) hδ hδ_one

lemma confidenceOrder_qubit_upper_linear (n : ℕ) {δ : ℝ} (hδ : 0 < δ)
    (hδ_one : δ ≤ 1) :
    (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ) ≤
      (n : ℝ) + 2 * Real.log (1 / δ) + 2 := by
  have hlog : Real.log 2 ≤ 1 := by
    have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 2)
    norm_num at h
    exact h
  apply (confidenceOrder_qubit_upper n hδ hδ_one).trans
  nlinarith [mul_le_mul_of_nonneg_left hlog (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]

/-- In particular, the order grows linearly with the qubit count and only
logarithmically with inverse failure probability. -/
lemma confidenceOrder_qubit_le_mul {n : ℕ} (hn : 1 ≤ n) {δ : ℝ}
    (hδ : 0 < δ) (hδ_one : δ ≤ 1) :
    (confidenceOrder ((2 : ℝ) ^ n) δ : ℝ) ≤
      (n : ℝ) * (3 + 2 * Real.log (1 / δ)) := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hinv : 1 ≤ 1 / δ := (le_div_iff₀ hδ).mpr (by simpa using hδ_one)
  have hlog : 0 ≤ Real.log (1 / δ) := Real.log_nonneg hinv
  have h := mul_le_mul_of_nonneg_right hn'
    (by linarith : 0 ≤ 2 + 2 * Real.log (1 / δ))
  apply (confidenceOrder_qubit_upper_linear n hδ hδ_one).trans
  nlinarith

lemma confidenceOrder_failure_bound {dimension δ : ℝ}
    (hd : 0 < dimension) (hδ : 0 < δ) :
    dimension * Real.exp (-(confidenceOrder dimension δ : ℝ)) ≤
      Real.exp (-1) * δ ^ 2 :=
  dimension_exp_neg_le_failure hd hδ (confidenceOrder_lower dimension δ)

/-- The small cubic-scale branch controls the actual likelihood variance.
Only `p >= 1` is needed; no condition on `N*τ` is introduced. -/
lemma stepVariance_le_of_scaled_step_le {N p : ℕ} (hp : 1 ≤ p) {τ : ℝ}
    (hτ : 0 ≤ τ) (hsmall : τ * Real.sqrt ((N : ℝ) * (p : ℝ)) ≤ 1 / 2) :
    (N : ℝ) * τ ^ 2 ≤ 1 / 4 := by
  have hp' : (1 : ℝ) ≤ p := by exact_mod_cast hp
  have hnonneg : 0 ≤ τ * Real.sqrt ((N : ℝ) * (p : ℝ)) :=
    mul_nonneg hτ (Real.sqrt_nonneg _)
  have hsq := pow_le_pow_left₀ hnonneg hsmall 2
  rw [mul_pow, Real.sq_sqrt (mul_nonneg (Nat.cast_nonneg N) (Nat.cast_nonneg p))] at hsq
  have hmul : (N : ℝ) * τ ^ 2 ≤ ((N : ℝ) * τ ^ 2) * (p : ℝ) :=
    le_mul_of_one_le_right (mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _)) hp'
  nlinarith

end STS.Precision
