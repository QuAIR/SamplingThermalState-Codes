-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.AxisMixture
import STS.Channel.CircuitResources
import Mathlib.Algebra.Order.Floor.Semiring

/-!
A global attempt budget for repeat-until-success sampling. The finite mask
model counts all successful attempts together, avoiding a separate failure
allowance for each drift step.
-/

noncomputable section

open scoped BigOperators

namespace STS.Retry

open STS.Precision

/-- `true` is a successful attempt and `false` is a fallback. -/
def successCount {M : ℕ} (w : SignWord M) : ℕ := ∑ k, if w k then 1 else 0

/-- Exact Bernoulli mask mass, with fallback probability `p`. -/
def attemptMass (p : ℝ) {M : ℕ} (w : SignWord M) : ℝ :=
  ∏ k, if w k then 1 - p else p

lemma successCount_cons {M : ℕ} (b : Bool) (w : SignWord M) :
    successCount (Fin.cons b w) = successCount w + if b then 1 else 0 := by
  unfold successCount
  rw [Fin.sum_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ]
  exact Nat.add_comm _ _

lemma attemptMass_cons (p : ℝ) {M : ℕ} (b : Bool) (w : SignWord M) :
    attemptMass p (Fin.cons b w) = (if b then 1 - p else p) * attemptMass p w := by
  simp [attemptMass, Fin.prod_univ_succ]

lemma sum_masks_succ (M : ℕ) (f : SignWord (M + 1) → ℝ) :
    (∑ w, f w) = ∑ b : Bool, ∑ w : SignWord M, f (Fin.cons b w) := by
  calc
    _ = ∑ bw : Bool × SignWord M, f (Fin.cons bw.1 bw.2) :=
      (Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (M + 1) => Bool)) f).symm
    _ = _ := Fintype.sum_prod_type _

lemma attemptMass_nonneg {p : ℝ} (hp : 0 ≤ p) (hpone : p ≤ 1)
    {M : ℕ} (w : SignWord M) : 0 ≤ attemptMass p w := by
  apply Finset.prod_nonneg
  intro k _
  split_ifs
  · linarith
  · exact hp

/-- The probability generating function is computed from finite products. -/
lemma successCount_pgf (p r : ℝ) (M : ℕ) :
    (∑ w : SignWord M, attemptMass p w * r ^ successCount w) =
      (p + (1 - p) * r) ^ M := by
  simp only [attemptMass, successCount, ← Finset.prod_pow_eq_pow_sum,
    ← Finset.prod_mul_distrib]
  let f : Fin M → Bool → ℝ := fun _ b => (if b then 1 - p else p) * r ^ (if b then 1 else 0)
  change (∑ w : Fin M → Bool, ∏ i, f i (w i)) = _
  rw [← Fintype.prod_sum]
  simp [f, Fintype.sum_bool, add_comm]

lemma sum_attemptMass (p : ℝ) (M : ℕ) : (∑ w : SignWord M, attemptMass p w) = 1 := by
  have h := successCount_pgf p 1 M
  have hbase : p + (1 - p) * 1 = 1 := by ring
  rw [hbase] at h
  simpa only [one_pow, mul_one] using h

def budgetFailureMass (p : ℝ) (N M : ℕ) : ℝ :=
  ∑ w : SignWord M, if successCount w < N then attemptMass p w else 0

def completionCoefficient (p : ℝ) (N M : ℕ) : ℝ :=
  ∑ w : SignWord M, if N ≤ successCount w then attemptMass p w else 0

lemma budgetFailureMass_nonneg {p : ℝ} (hp : 0 ≤ p) (hpone : p ≤ 1) (N M : ℕ) :
    0 ≤ budgetFailureMass p N M := by
  apply Finset.sum_nonneg
  intro w _
  split_ifs
  · exact attemptMass_nonneg hp hpone w
  · exact le_rfl

lemma completionCoefficient_nonneg {p : ℝ} (hp : 0 ≤ p) (hpone : p ≤ 1) (N M : ℕ) :
    0 ≤ completionCoefficient p N M := by
  apply Finset.sum_nonneg
  intro w _
  split_ifs
  · exact attemptMass_nonneg hp hpone w
  · exact le_rfl

lemma completion_add_failure (p : ℝ) (N M : ℕ) :
    completionCoefficient p N M + budgetFailureMass p N M = 1 := by
  rw [completionCoefficient, budgetFailureMass, ← Finset.sum_add_distrib]
  convert sum_attemptMass p M using 1
  apply Finset.sum_congr rfl
  intro w _
  by_cases h : N ≤ successCount w
  · simp [h, Nat.not_lt.mpr h]
  · simp [h, Nat.lt_of_not_ge h]

@[simp] lemma completionCoefficient_zero_steps (p : ℝ) (M : ℕ) :
    completionCoefficient p 0 M = 1 := by
  simp [completionCoefficient, sum_attemptMass]

@[simp] lemma completionCoefficient_no_attempts (p : ℝ) (N : ℕ) :
    completionCoefficient p (N + 1) 0 = 0 := by
  simp [completionCoefficient, successCount]

lemma completionCoefficient_succ (p : ℝ) (N M : ℕ) :
    completionCoefficient p (N + 1) (M + 1) =
      p * completionCoefficient p (N + 1) M +
        (1 - p) * completionCoefficient p N M := by
  rw [completionCoefficient, sum_masks_succ]
  simp only [Fintype.sum_bool, successCount_cons, attemptMass_cons,
    ite_true, ite_false, Nat.add_zero, Nat.add_le_add_iff_right]
  rw [add_comm]
  simp only [completionCoefficient, Finset.mul_sum]
  congr 1 <;> apply Finset.sum_congr rfl <;> intro w _ <;>
    split_ifs <;> simp_all

/-- The exponential test function controls the lower tail of the number
of successes using one global budget. -/
lemma budgetFailureMass_le_pgf {p : ℝ} (hp : 0 ≤ p) (hpone : p ≤ 1) (N M : ℕ) :
    budgetFailureMass p N M ≤ (2 : ℝ) ^ N * (p + (1 - p) / 2) ^ M := by
  calc
    budgetFailureMass p N M ≤
        ∑ w : SignWord M, (2 : ℝ) ^ N * (attemptMass p w * (1 / 2 : ℝ) ^ successCount w) := by
      apply Finset.sum_le_sum
      intro w _
      by_cases hw : successCount w < N
      · simp only [if_pos hw]
        have hpow := pow_le_pow_of_le_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
          (by norm_num : (1 / 2 : ℝ) ≤ 1) (Nat.le_of_lt hw)
        have hscale := mul_le_mul_of_nonneg_left hpow (pow_nonneg (by norm_num : (0 : ℝ) ≤ 2) N)
        have hscale' : 1 ≤ (2 : ℝ) ^ N * (1 / 2 : ℝ) ^ successCount w := by
          simpa only [← mul_pow, show (2 : ℝ) * (1 / 2) = 1 by norm_num, one_pow] using hscale
        have h := mul_le_mul_of_nonneg_left hscale' (attemptMass_nonneg hp hpone w)
        nlinarith
      · simp only [if_neg hw]
        exact mul_nonneg (pow_nonneg (by norm_num) _)
          (mul_nonneg (attemptMass_nonneg hp hpone w) (pow_nonneg (by norm_num) _))
    _ = (2 : ℝ) ^ N * (p + (1 - p) / 2) ^ M := by
      rw [← Finset.mul_sum, successCount_pgf]
      congr 2
      ring

lemma budgetFailureMass_le_geometric {p : ℝ} (hp : 0 ≤ p) (hphalf : p ≤ 1 / 2) (N M : ℕ) :
    budgetFailureMass p N M ≤ (2 : ℝ) ^ N * (3 / 4 : ℝ) ^ M := by
  apply (budgetFailureMass_le_pgf hp (by linarith) N M).trans
  apply mul_le_mul_of_nonneg_left _ (pow_nonneg (by norm_num) _)
  apply pow_le_pow_left₀ (by linarith) (by linarith) M

/-- One cap for all drift steps, rather than a separate cap per step. -/
def attemptBudget (N : ℕ) (δ : ℝ) : ℕ :=
  ⌈((N : ℝ) * Real.log 2 + Real.log (1 / δ)) / Real.log (4 / 3)⌉₊

lemma attemptBudget_tail (N : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    (2 : ℝ) ^ N * (3 / 4 : ℝ) ^ attemptBudget N δ ≤ δ := by
  have hlog : 0 < Real.log (4 / 3) := Real.log_pos (by norm_num : (1 : ℝ) < 4 / 3)
  have hb := (div_le_iff₀ hlog).mp (Nat.le_ceil
    (((N : ℝ) * Real.log 2 + Real.log (1 / δ)) / Real.log (4 / 3)))
  change (N : ℝ) * Real.log 2 + Real.log (1 / δ) ≤
    (attemptBudget N δ : ℝ) * Real.log (4 / 3) at hb
  have hlog34 : Real.log (3 / 4) = -Real.log (4 / 3) := by
    rw [show (3 / 4 : ℝ) = (4 / 3 : ℝ)⁻¹ by norm_num, Real.log_inv]
  have h2 : (2 : ℝ) ^ N = Real.exp ((N : ℝ) * Real.log 2) := by
    rw [Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
  have h34 : (3 / 4 : ℝ) ^ attemptBudget N δ =
      Real.exp ((attemptBudget N δ : ℝ) * Real.log (3 / 4)) := by
    rw [Real.exp_nat_mul, Real.exp_log (by norm_num : (0 : ℝ) < 3 / 4)]
  rw [h2, h34, ← Real.exp_add]
  calc
    _ ≤ Real.exp (Real.log δ) := by
      apply Real.exp_le_exp.mpr
      rw [hlog34]
      simp only [one_div, Real.log_inv] at hb
      linarith
    _ = δ := Real.exp_log hδ

lemma budgetFailureMass_attemptBudget_le {p δ : ℝ} (hp : 0 ≤ p)
    (hphalf : p ≤ 1 / 2) (N : ℕ) (hδ : 0 < δ) :
    budgetFailureMass p N (attemptBudget N δ) ≤ δ :=
  (budgetFailureMass_le_geometric hp hphalf N _).trans (attemptBudget_tail N hδ)

lemma attemptBudget_lt_log_bound (N : ℕ) {δ : ℝ}
    (hδ : 0 < δ) (hδ_one : δ ≤ 1) :
    (attemptBudget N δ : ℝ) <
      ((N : ℝ) * Real.log 2 + Real.log (1 / δ)) / Real.log (4 / 3) + 1 := by
  have hinv : 1 ≤ 1 / δ := (le_div_iff₀ hδ).mpr (by simpa using hδ_one)
  have hlogδ : 0 ≤ Real.log (1 / δ) := Real.log_nonneg hinv
  have hlog2 : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num : (1 : ℝ) ≤ 2)
  have hlog43 : 0 < Real.log (4 / 3) := Real.log_pos (by norm_num : (1 : ℝ) < 4 / 3)
  exact Nat.ceil_lt_add_one (div_nonneg
    (add_nonneg (mul_nonneg (Nat.cast_nonneg _) hlog2) hlogδ) hlog43.le)

/-- Explicit linear growth in successful steps plus the confidence logarithm. -/
lemma attemptBudget_le_steps_add_log {N : ℕ} (hN : 1 ≤ N) {δ : ℝ}
    (hδ : 0 < δ) (hδ_one : δ ≤ 1) :
    (attemptBudget N δ : ℝ) ≤ 5 * ((N : ℝ) + Real.log (1 / δ)) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hinv : 1 ≤ 1 / δ := (le_div_iff₀ hδ).mpr (by simpa using hδ_one)
  have hlogδ : 0 ≤ Real.log (1 / δ) := Real.log_nonneg hinv
  have hlog2 : Real.log 2 ≤ 1 := by
    have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 2)
    norm_num at h
    exact h
  have hlog43 : (1 / 4 : ℝ) ≤ Real.log (4 / 3) := by
    have h := Real.one_sub_inv_le_log_of_pos (by norm_num : (0 : ℝ) < 4 / 3)
    norm_num at h
    exact h
  have hden : 0 < Real.log (4 / 3) := by linarith
  have hnum : (N : ℝ) * Real.log 2 + Real.log (1 / δ) ≤
      (N : ℝ) + Real.log (1 / δ) := by
    nlinarith [mul_le_mul_of_nonneg_left hlog2 (Nat.cast_nonneg N : (0 : ℝ) ≤ N)]
  have hquot : ((N : ℝ) * Real.log 2 + Real.log (1 / δ)) / Real.log (4 / 3) ≤
      4 * ((N : ℝ) + Real.log (1 / δ)) := by
    apply (div_le_iff₀ hden).mpr
    have h := mul_le_mul_of_nonneg_left hlog43
      (by positivity : 0 ≤ 4 * ((N : ℝ) + Real.log (1 / δ)))
    nlinarith
  have hcap := attemptBudget_lt_log_bound N hδ hδ_one
  linarith

/-- The looser multiplicative form matches the paper's gate-resource bound. -/
lemma attemptBudget_le_steps_mul_log {N : ℕ} (hN : 1 ≤ N) {δ : ℝ}
    (hδ : 0 < δ) (hδ_one : δ ≤ 1) :
    (attemptBudget N δ : ℝ) ≤ 10 * (N : ℝ) * Real.log (2 / δ) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hinv : 1 ≤ 1 / δ := (le_div_iff₀ hδ).mpr (by simpa using hδ_one)
  have hlogδ : 0 ≤ Real.log (1 / δ) := Real.log_nonneg hinv
  have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by
    have h := Real.one_sub_inv_le_log_of_pos (by norm_num : (0 : ℝ) < 2)
    norm_num at h
    exact h
  have heq : Real.log (2 / δ) = Real.log 2 + Real.log (1 / δ) := by
    rw [Real.log_div (by norm_num) hδ.ne', one_div, Real.log_inv]
    ring
  rw [heq]
  apply (attemptBudget_le_steps_add_log hN hδ hδ_one).trans
  have h1 := mul_le_mul_of_nonneg_right hN' hlogδ
  have h2 := mul_le_mul_of_nonneg_left hlog2 (Nat.cast_nonneg N : (0 : ℝ) ≤ N)
  nlinarith

end STS.Retry

namespace STS.PauliFamily

open QuantumAlg STS.Retry

variable {n L : ℕ} (F : PauliFamily n L)

/-- Sum all completed retry histories within one global budget. A fallback
preserves the current input and the next selected axis; a success advances
the recorded ideal branch. Axis factors can be charged at success because
the fallback coefficient is independent of the selected axis. -/
def budgetedRun (τ : ℝ) : (M N : ℕ) → Path L N → Operator n → Operator n
  | _, 0, _, A => A
  | 0, _ + 1, _, _ => 0
  | M + 1, N + 1, w, A =>
      budgetedRun τ M (N + 1) w
        ((ThermalDriftCircuit.fallbackProbability τ : ℂ) • A) +
      budgetedRun τ M N (Fin.tail w)
        (((1 - ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
          F.jointBranch τ (w 0) A)

/-- Retry completion and the successful record factor exactly. The
independence of these two events is a conclusion of the branch recursion. -/
lemma budgetedRun_eq_completion_smul (τ : ℝ) (M N : ℕ) (w : Path L N) (A : Operator n) :
    F.budgetedRun τ M N w A =
      ((completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M : ℝ) : ℂ) •
        F.runPath τ w A := by
  induction M generalizing N A with
  | zero =>
      cases N <;> simp [budgetedRun]
  | succ M ih =>
      cases N with
      | zero => simp [budgetedRun]
      | succ N =>
          rw [budgetedRun, ih, ih, F.runPath_real_smul, F.runPath_real_smul]
          have hpath : F.runPath τ w A =
              F.runPath τ (Fin.tail w) (F.jointBranch τ (w 0) A) := rfl
          rw [← hpath, smul_smul, smul_smul, ← add_smul, completionCoefficient_succ]
          congr 1
          push_cast
          ring

def budgetedPathProbability (τ : ℝ) (M : ℕ) {N : ℕ} (w : Path L N) (A : Operator n) : ℝ :=
  traceMass (F.budgetedRun τ M N w A)

lemma budgetedPathProbability_eq_completion_mul (τ : ℝ) (M : ℕ) {N : ℕ}
    (w : Path L N) (A : Operator n) :
    F.budgetedPathProbability τ M w A =
      completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M *
        F.pathProbability τ w A := by
  rw [budgetedPathProbability, F.budgetedRun_eq_completion_smul, traceMass_real_smul]
  rfl

lemma sum_budgetedPathProbability (τ : ℝ) (M N : ℕ) (A : Operator n)
    (hA : traceMass A = 1) :
    (∑ w : Path L N, F.budgetedPathProbability τ M w A) =
      completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M := by
  simp only [F.budgetedPathProbability_eq_completion_mul, ← Finset.mul_sum,
    F.sum_pathProbability τ N A hA, mul_one]

/-- Missing mass is precisely the chance of exhausting the attempt budget
before the requested number of successful drift steps. -/
def budgetFailureProbability (τ : ℝ) (N M : ℕ) : ℝ :=
  1 - ∑ w : Path L N, F.budgetedPathProbability τ M w (maximallyMixed n)

lemma budgetFailureProbability_eq_mask (τ : ℝ) (N M : ℕ) :
    F.budgetFailureProbability τ N M =
      budgetFailureMass (ThermalDriftCircuit.fallbackProbability τ) N M := by
  rw [budgetFailureProbability, F.sum_budgetedPathProbability τ M N _ (maximallyMixed_traceMass n)]
  linarith [completion_add_failure (ThermalDriftCircuit.fallbackProbability τ) N M]

lemma budgetFailureProbability_le (τ : ℝ) (N : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    F.budgetFailureProbability τ N (attemptBudget N δ) ≤ δ := by
  rw [F.budgetFailureProbability_eq_mask]
  exact budgetFailureMass_attemptBudget_le (ThermalDriftCircuit.fallbackProbability_pos τ).le
    (ThermalDriftCircuit.fallbackProbability_le_half τ) N hδ

lemma sum_budgetedPathProbability_event (τ : ℝ) (M : ℕ) {N : ℕ}
    (event : Finset (Path L N)) :
    (∑ w : Path L N, if w ∈ event then
      F.budgetedPathProbability τ M w (maximallyMixed n) else 0) =
      completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M *
        F.pathEventMass τ event := by
  rw [pathEventMass, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro w _
  rw [F.budgetedPathProbability_eq_completion_mul]
  split_ifs <;> simp

lemma budgetFailureProbability_nonneg (τ : ℝ) (N M : ℕ) :
    0 ≤ F.budgetFailureProbability τ N M := by
  rw [F.budgetFailureProbability_eq_mask]
  exact budgetFailureMass_nonneg (ThermalDriftCircuit.fallbackProbability_pos τ).le
    (ThermalDriftCircuit.fallbackProbability_lt_one τ).le N M

lemma completionCoefficient_le_one (τ : ℝ) (N M : ℕ) :
    completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M ≤ 1 := by
  have h := budgetFailureMass_nonneg (ThermalDriftCircuit.fallbackProbability_pos τ).le
    (ThermalDriftCircuit.fallbackProbability_lt_one τ).le N M
  linarith [completion_add_failure (ThermalDriftCircuit.fallbackProbability τ) N M]

/-- Circuit-budget failure and a bad successful record use separate global
allowances; there is no union bound over the `N` individual drift steps. -/
lemma budget_or_event_failure_le (τ : ℝ) (M : ℕ) {N : ℕ}
    (event : Finset (Path L N)) {δBudget δEvent : ℝ}
    (hbudget : F.budgetFailureProbability τ N M ≤ δBudget)
    (hevent : F.pathEventMass τ event ≤ δEvent) (hδEvent : 0 ≤ δEvent) :
    F.budgetFailureProbability τ N M +
      (∑ w : Path L N, if w ∈ event then
        F.budgetedPathProbability τ M w (maximallyMixed n) else 0) ≤
      δBudget + δEvent := by
  rw [F.sum_budgetedPathProbability_event]
  apply add_le_add hbudget
  calc
    _ ≤ completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M * δEvent :=
      mul_le_mul_of_nonneg_left hevent
        (completionCoefficient_nonneg (ThermalDriftCircuit.fallbackProbability_pos τ).le
          (ThermalDriftCircuit.fallbackProbability_lt_one τ).le N M)
    _ ≤ δEvent := by
      simpa using mul_le_mul_of_nonneg_right (completionCoefficient_le_one τ N M) hδEvent

end STS.PauliFamily
