-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.Path
import Mathlib.Algebra.Order.BigOperators.Expect
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Tactic

/-!
Finite likelihoods for an adapted binary process. Histories are stored with the
most recent sign first. No conditional-expectation or martingale assumptions
are used: every expectation is a finite uniform average over Boolean words.
-/

noncomputable section

open scoped BigOperators

namespace STS.Precision

/-- The signs of a fixed-length trajectory, with the Pauli indices fixed. -/
abbrev SignWord (N : ℕ) := Fin N → Bool

/-- Expectation under independent uniform signs. -/
def uniformAverage (N : ℕ) (f : SignWord N → ℝ) : ℝ := 𝔼 w, f w

lemma uniformAverage_eq_sum (N : ℕ) (f : SignWord N → ℝ) :
    uniformAverage N f = (∑ w, f w) / (2 : ℝ) ^ N := by
  simp [uniformAverage, Fintype.expect_eq_sum_div_card, SignWord]

@[simp] lemma uniformAverage_const (N : ℕ) (c : ℝ) :
    uniformAverage N (fun _ => c) = c :=
  Fintype.expect_const c

lemma uniformAverage_nonneg {N : ℕ} {f : SignWord N → ℝ}
    (hf : ∀ w, 0 ≤ f w) : 0 ≤ uniformAverage N f :=
  Finset.expect_nonneg fun w _ => hf w

lemma uniformAverage_mul_left (N : ℕ) (c : ℝ) (f : SignWord N → ℝ) :
    uniformAverage N (fun w => c * f w) = c * uniformAverage N f :=
  (Finset.mul_expect Finset.univ f c).symm

private lemma sum_signWord_succ (N : ℕ) (f : SignWord (N + 1) → ℝ) :
    (∑ w, f w) = ∑ b : Bool, ∑ w : SignWord N, f (Fin.cons b w) := by
  calc
    (∑ w, f w) = ∑ bw : Bool × SignWord N, f (Fin.cons bw.1 bw.2) := by
      exact (Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (N + 1) => Bool)) f).symm
    _ = _ := Fintype.sum_prod_type _

lemma uniformAverage_succ (N : ℕ) (f : SignWord (N + 1) → ℝ) :
    uniformAverage (N + 1) f =
      (uniformAverage N (fun w => f (Fin.cons true w)) +
        uniformAverage N (fun w => f (Fin.cons false w))) / 2 := by
  simp only [uniformAverage_eq_sum, sum_signWord_succ, Fintype.sum_bool, pow_succ]
  ring

/-- A one-step likelihood ratio relative to a fair coin. -/
def stepLikelihood (a v : ℝ) (b : Bool) : ℝ := 1 + signReal b * a * v

lemma stepLikelihood_nonneg {a v : ℝ} (ha : |a| ≤ 1) (hv : |v| ≤ 1)
    (b : Bool) : 0 ≤ stepLikelihood a v b := by
  have hav : |a * v| ≤ 1 := by
    rw [abs_mul]
    nlinarith [abs_nonneg a, abs_nonneg v,
      mul_le_mul ha hv (abs_nonneg v) (by norm_num : (0 : ℝ) ≤ 1)]
  have hl := (abs_le.mp hav).1
  have hu := (abs_le.mp hav).2
  cases b <;> simp [stepLikelihood] <;> nlinarith

lemma stepLikelihood_mean (a v : ℝ) :
    (stepLikelihood a v true + stepLikelihood a v false) / 2 = 1 := by
  simp [stepLikelihood]
  ring

lemma stepLikelihood_secondMoment (a v : ℝ) :
    (stepLikelihood a v true ^ 2 + stepLikelihood a v false ^ 2) / 2 =
      1 + (a * v) ^ 2 := by
  simp [stepLikelihood]
  ring

/-- The adapted likelihood of a sign word, starting from an existing history. -/
def likelihood (a : ℝ) (bias : List Bool → ℝ) :
    (N : ℕ) → List Bool → SignWord N → ℝ
  | 0, _, _ => 1
  | N + 1, history, w =>
      stepLikelihood a (bias history) (w 0) *
        likelihood a bias N (w 0 :: history) (Fin.tail w)

@[simp] lemma likelihood_zero (a : ℝ) (bias : List Bool → ℝ)
    (history : List Bool) (w : SignWord 0) : likelihood a bias 0 history w = 1 := rfl

@[simp] lemma likelihood_cons (a : ℝ) (bias : List Bool → ℝ) (N : ℕ)
    (history : List Bool) (b : Bool) (w : SignWord N) :
    likelihood a bias (N + 1) history (Fin.cons b w) =
      stepLikelihood a (bias history) b * likelihood a bias N (b :: history) w := by
  simp [likelihood]

lemma likelihood_nonneg {a : ℝ} {bias : List Bool → ℝ}
    (ha : |a| ≤ 1) (hbias : ∀ history, |bias history| ≤ 1)
    (N : ℕ) (history : List Bool) (w : SignWord N) :
    0 ≤ likelihood a bias N history w := by
  induction N generalizing history with
  | zero => simp
  | succ N ih =>
      exact mul_nonneg (stepLikelihood_nonneg ha (hbias history) (w 0))
        (ih (w 0 :: history) (Fin.tail w))

/-- Adaptation preserves normalization; this does not require a bound on the bias. -/
lemma uniformAverage_likelihood (a : ℝ) (bias : List Bool → ℝ) (N : ℕ)
    (history : List Bool) : uniformAverage N (likelihood a bias N history) = 1 := by
  induction N generalizing history with
  | zero => simp [likelihood]
  | succ N ih =>
      rw [uniformAverage_succ]
      simp only [likelihood_cons, uniformAverage_mul_left, ih, mul_one]
      exact stepLikelihood_mean a (bias history)

/-- The second moment follows from the actual one-step binary kernels. -/
lemma likelihood_secondMoment_le (a : ℝ) (bias : List Bool → ℝ)
    (hbias : ∀ history, |bias history| ≤ 1) (N : ℕ) (history : List Bool) :
    uniformAverage N (fun w => likelihood a bias N history w ^ 2) ≤ (1 + a ^ 2) ^ N := by
  induction N generalizing history with
  | zero => simp [likelihood]
  | succ N ih =>
      rw [uniformAverage_succ]
      simp only [likelihood_cons, mul_pow, uniformAverage_mul_left]
      have ht := mul_le_mul_of_nonneg_left (ih (true :: history))
        (sq_nonneg (stepLikelihood a (bias history) true))
      have hf := mul_le_mul_of_nonneg_left (ih (false :: history))
        (sq_nonneg (stepLikelihood a (bias history) false))
      have hb : bias history ^ 2 ≤ 1 :=
        (sq_le_one_iff_abs_le_one _).2 (hbias history)
      have hab : (a * bias history) ^ 2 ≤ a ^ 2 := by
        nlinarith [mul_le_mul_of_nonneg_left hb (sq_nonneg a)]
      have hp : 0 ≤ (1 + a ^ 2) ^ N := by positivity
      calc
        _ ≤ (stepLikelihood a (bias history) true ^ 2 * (1 + a ^ 2) ^ N +
              stepLikelihood a (bias history) false ^ 2 * (1 + a ^ 2) ^ N) / 2 := by
                linarith
        _ = ((stepLikelihood a (bias history) true ^ 2 +
                stepLikelihood a (bias history) false ^ 2) / 2) * (1 + a ^ 2) ^ N := by ring
        _ = (1 + (a * bias history) ^ 2) * (1 + a ^ 2) ^ N := by
              rw [stepLikelihood_secondMoment]
        _ ≤ (1 + a ^ 2) * (1 + a ^ 2) ^ N :=
              mul_le_mul_of_nonneg_right (by linarith) hp
        _ = (1 + a ^ 2) ^ (N + 1) := by rw [pow_succ]; ring

lemma likelihood_secondMoment_le_exp (a : ℝ) (bias : List Bool → ℝ)
    (hbias : ∀ history, |bias history| ≤ 1) (N : ℕ) (history : List Bool) :
    uniformAverage N (fun w => likelihood a bias N history w ^ 2) ≤
      Real.exp ((N : ℝ) * a ^ 2) := by
  calc
    _ ≤ (1 + a ^ 2) ^ N := likelihood_secondMoment_le a bias hbias N history
    _ ≤ Real.exp (a ^ 2) ^ N :=
      pow_le_pow_left₀ (by positivity)
        (by simpa [add_comm] using Real.add_one_le_exp (a ^ 2)) N
    _ = _ := (Real.exp_nat_mul (a ^ 2) N).symm

/-- Reference probability of an event of sign words. -/
def referenceEventMass {N : ℕ} (event : Finset (SignWord N)) : ℝ :=
  uniformAverage N fun w => if w ∈ event then 1 else 0

/-- Event probability under the adapted likelihood. -/
def tiltedEventMass (a : ℝ) (bias : List Bool → ℝ) {N : ℕ}
    (history : List Bool) (event : Finset (SignWord N)) : ℝ :=
  uniformAverage N fun w => if w ∈ event then likelihood a bias N history w else 0

lemma referenceEventMass_nonneg {N : ℕ} (event : Finset (SignWord N)) :
    0 ≤ referenceEventMass event := by
  apply uniformAverage_nonneg
  intro w
  split_ifs <;> norm_num

lemma tiltedEventMass_nonneg {a : ℝ} {bias : List Bool → ℝ}
    (ha : |a| ≤ 1) (hbias : ∀ history, |bias history| ≤ 1) {N : ℕ}
    (history : List Bool) (event : Finset (SignWord N)) :
    0 ≤ tiltedEventMass a bias history event := by
  apply uniformAverage_nonneg
  intro w
  split_ifs
  · exact likelihood_nonneg ha hbias N history w
  · exact le_rfl

@[simp] lemma tiltedEventMass_univ (a : ℝ) (bias : List Bool → ℝ) (N : ℕ)
    (history : List Bool) :
    tiltedEventMass a bias history (Finset.univ : Finset (SignWord N)) = 1 := by
  simp [tiltedEventMass, uniformAverage_likelihood]

/-- Finite Cauchy--Schwarz, before inserting the proved second-moment bound. -/
lemma tiltedEventMass_sq_le (a : ℝ) (bias : List Bool → ℝ) {N : ℕ}
    (history : List Bool) (event : Finset (SignWord N)) :
    tiltedEventMass a bias history event ^ 2 ≤
      uniformAverage N (fun w => likelihood a bias N history w ^ 2) *
        referenceEventMass event := by
  classical
  have h := Finset.expect_mul_sq_le_sq_mul_sq (Finset.univ : Finset (SignWord N))
    (likelihood a bias N history) (fun w => if w ∈ event then (1 : ℝ) else 0)
  simpa [tiltedEventMass, referenceEventMass, uniformAverage, mul_ite] using h

/-- Event transfer with no assumed moment estimate. -/
lemma tiltedEventMass_le_sqrt (a : ℝ) (bias : List Bool → ℝ)
    (hbias : ∀ history, |bias history| ≤ 1) {N : ℕ}
    (history : List Bool) (event : Finset (SignWord N)) :
    tiltedEventMass a bias history event ≤
      Real.sqrt ((1 + a ^ 2) ^ N * referenceEventMass event) := by
  apply Real.le_sqrt_of_sq_le
  exact (tiltedEventMass_sq_le a bias history event).trans
    (mul_le_mul_of_nonneg_right (likelihood_secondMoment_le a bias hbias N history)
      (referenceEventMass_nonneg event))

/-- The usual likelihood-transfer bound, proved from the binary kernels. -/
lemma tiltedEventMass_le_exp_mul_sqrt (a : ℝ) (bias : List Bool → ℝ)
    (hbias : ∀ history, |bias history| ≤ 1) {N : ℕ}
    (history : List Bool) (event : Finset (SignWord N)) :
    tiltedEventMass a bias history event ≤
      Real.exp ((N : ℝ) * a ^ 2 / 2) * Real.sqrt (referenceEventMass event) := by
  have hsq : tiltedEventMass a bias history event ^ 2 ≤
      Real.exp ((N : ℝ) * a ^ 2) * referenceEventMass event :=
    (tiltedEventMass_sq_le a bias history event).trans
      (mul_le_mul_of_nonneg_right (likelihood_secondMoment_le_exp a bias hbias N history)
        (referenceEventMass_nonneg event))
  have he : Real.exp ((N : ℝ) * a ^ 2) = Real.exp ((N : ℝ) * a ^ 2 / 2) ^ 2 := by
    calc
      _ = Real.exp ((N : ℝ) * a ^ 2 / 2 + (N : ℝ) * a ^ 2 / 2) := by
        congr 1
        ring
      _ = Real.exp ((N : ℝ) * a ^ 2 / 2) * Real.exp ((N : ℝ) * a ^ 2 / 2) :=
        Real.exp_add _ _
      _ = _ := (pow_two _).symm
  have h := Real.le_sqrt_of_sq_le hsq
  rw [Real.sqrt_mul (Real.exp_nonneg _), he, Real.sqrt_sq_eq_abs,
    abs_of_pos (Real.exp_pos _)] at h
  exact h

end STS.Precision
