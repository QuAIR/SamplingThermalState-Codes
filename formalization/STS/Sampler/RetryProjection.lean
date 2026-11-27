-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.Retry
import Mathlib.Analysis.SpecificLimits.Normed

/-!
The global retry clock is an analysis device. Identity Pauli steps are sampled
classically and execute no quantum circuit. Independent geometric waits may be
inserted for those steps in the analysis and then erased: their complete mass
is one, and the erasure can only reduce the number of physical attempts.
-/

noncomputable section

open Filter
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.Retry

lemma completionCoefficient_mono_steps {p : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1)
    {N K : ℕ} (hNK : N ≤ K) (M : ℕ) :
    completionCoefficient p K M ≤ completionCoefficient p N M := by
  unfold completionCoefficient
  apply Finset.sum_le_sum
  intro w _
  by_cases hK : K ≤ successCount w
  · simp only [if_pos hK, if_pos (hNK.trans hK)]
    exact le_rfl
  · simp only [if_neg hK]
    split_ifs
    · exact attemptMass_nonneg hp hp1 w
    · exact le_rfl

/-- Completion mass with a possibly different fallback probability at each
successful step. Identity steps have fallback probability zero. -/
def variableCompletion : (M N : ℕ) → (Fin N → ℝ) → ℝ
  | _, 0, _ => 1
  | 0, _ + 1, _ => 0
  | M + 1, N + 1, b =>
      b 0 * variableCompletion M (N + 1) b +
        (1 - b 0) * variableCompletion M N (Fin.tail b)

lemma variableCompletion_nonneg (M N : ℕ) (b : Fin N → ℝ)
    (hb : ∀ k, 0 ≤ b k ∧ b k ≤ 1) : 0 ≤ variableCompletion M N b := by
  induction M generalizing N with
  | zero => cases N <;> simp [variableCompletion]
  | succ M ih =>
      cases N with
      | zero => simp [variableCompletion]
      | succ N =>
          exact add_nonneg (mul_nonneg (hb 0).1 (ih _ b hb))
            (mul_nonneg (sub_nonneg.mpr (hb 0).2)
              (ih _ (Fin.tail b) fun k => hb k.succ))

lemma variableCompletion_le_one (M N : ℕ) (b : Fin N → ℝ)
    (hb : ∀ k, 0 ≤ b k ∧ b k ≤ 1) : variableCompletion M N b ≤ 1 := by
  induction M generalizing N with
  | zero => cases N <;> simp [variableCompletion]
  | succ M ih =>
      cases N with
      | zero => simp [variableCompletion]
      | succ N =>
          have hfirst := mul_le_mul_of_nonneg_left (ih _ b hb) (hb 0).1
          have htail := mul_le_mul_of_nonneg_left
            (ih _ (Fin.tail b) fun k => hb k.succ) (sub_nonneg.mpr (hb 0).2)
          dsimp only [variableCompletion]
          nlinarith

/-- Replacing any fallback probability by a smaller one can only increase
the chance of completing the requested successful record by the same clock. -/
lemma completionCoefficient_le_variable {p : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1)
    (M N : ℕ) (b : Fin N → ℝ) (hb : ∀ k, 0 ≤ b k ∧ b k ≤ p) :
    completionCoefficient p N M ≤ variableCompletion M N b := by
  induction M generalizing N with
  | zero => cases N <;> simp [variableCompletion]
  | succ M ih =>
      cases N with
      | zero => simp [variableCompletion]
      | succ N =>
          rw [completionCoefficient_succ, variableCompletion]
          have hmono := completionCoefficient_mono_steps hp hp1 (Nat.le_succ N) M
          have hprod := mul_nonneg (sub_nonneg.mpr (hb 0).2) (sub_nonneg.mpr hmono)
          calc
            p * completionCoefficient p (N + 1) M +
                (1 - p) * completionCoefficient p N M ≤
              b 0 * completionCoefficient p (N + 1) M +
                (1 - b 0) * completionCoefficient p N M := by nlinarith
            _ ≤ b 0 * variableCompletion M (N + 1) b +
                (1 - b 0) * variableCompletion M N (Fin.tail b) :=
              add_le_add (mul_le_mul_of_nonneg_left (ih _ b hb) (hb 0).1)
                (mul_le_mul_of_nonneg_left
                  (ih _ (Fin.tail b) fun k => hb k.succ)
                  (sub_nonneg.mpr ((hb 0).2.trans hp1)))

lemma variableCompletion_tendsto_one {p : ℝ} (hp : 0 ≤ p) (hphalf : p ≤ 1 / 2)
    (N : ℕ) (b : Fin N → ℝ) (hb : ∀ k, 0 ≤ b k ∧ b k ≤ p) :
    Filter.Tendsto (fun M => variableCompletion M N b) Filter.atTop (nhds 1) := by
  have hp1 : p ≤ 1 := by linarith
  have hpow := tendsto_pow_atTop_nhds_zero_of_lt_one
    (by norm_num : (0 : ℝ) ≤ 3 / 4) (by norm_num : (3 / 4 : ℝ) < 1)
  have hlo : Filter.Tendsto (fun M : ℕ => 1 - (2 : ℝ) ^ N * (3 / 4 : ℝ) ^ M)
      Filter.atTop (nhds 1) := by
    simpa using Filter.Tendsto.sub tendsto_const_nhds
      (Filter.Tendsto.mul tendsto_const_nhds hpow)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le hlo tendsto_const_nhds
  · intro M
    have hc := completionCoefficient_le_variable hp hp1 M N b hb
    have ht := budgetFailureMass_le_geometric hp hphalf N M
    have hs := completion_add_failure p N M
    linarith
  · intro M
    exact variableCompletion_le_one M N b fun k => ⟨(hb k).1, (hb k).2.trans hp1⟩

/-- Probability of exactly `r` fallback outcomes before a success. -/
def waitMass (p : ℝ) (r : ℕ) : ℝ := p ^ r * (1 - p)

lemma waitMass_nonneg {p : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1) (r : ℕ) :
    0 ≤ waitMass p r :=
  mul_nonneg (pow_nonneg hp r) (sub_nonneg.mpr hp1)

lemma hasSum_waitMass {p : ℝ} (hp : 0 ≤ p) (hp1 : p < 1) :
    HasSum (waitMass p) 1 := by
  change HasSum (fun r : ℕ => p ^ r * (1 - p)) 1
  have habs : |p| < 1 := by rwa [abs_of_nonneg hp]
  have h := (hasSum_geometric_of_abs_lt_one habs).mul_right (1 - p)
  have hn : 1 - p ≠ 0 := ne_of_gt (sub_pos.mpr hp1)
  simpa only [inv_mul_cancel₀ hn] using h

lemma tsum_waitMass {p : ℝ} (hp : 0 ≤ p) (hp1 : p < 1) :
    (∑' r, waitMass p r) = 1 := (hasSum_waitMass hp hp1).tsum_eq

/-- Delete the virtual waiting time of an inactive (identity) step. -/
def projectWait (active : Bool) (r : ℕ) : ℕ := if active then r else 0

/-- The exact pushforward of the virtual geometric law. -/
lemma waitMass_project {p : ℝ} (hp : 0 ≤ p) (hp1 : p < 1)
    (active : Bool) (s : ℕ) :
    (∑' r : ℕ, if projectWait active r = s then waitMass p r else 0) =
      if active then waitMass p s else if s = 0 then 1 else 0 := by
  cases active with
  | false =>
      by_cases hs : s = 0
      · subst s
        simpa only [projectWait, Bool.false_eq_true, if_false, if_true]
          using tsum_waitMass hp hp1
      · simp [projectWait, hs, Ne.symm hs]
  | true => simp [projectWait]

/-- Coordinatewise projection of the independent virtual waiting times. -/
def projectHistory {N : ℕ} (active : Fin N → Bool) (r : Fin N → ℕ) : Fin N → ℕ :=
  fun k => projectWait (active k) (r k)

/-- Product of the coordinate pushforwards, i.e. the law of the projected
independent waits. Inactive steps have only the zero-wait outcome. -/
lemma historyMass_project {N : ℕ} {p : ℝ} (hp : 0 ≤ p) (hp1 : p < 1)
    (active : Fin N → Bool) (s : Fin N → ℕ) :
    (∏ k, ∑' r : ℕ, if projectWait (active k) r = s k then waitMass p r else 0) =
      ∏ k, if active k then waitMass p (s k) else if s k = 0 then 1 else 0 := by
  apply Finset.prod_congr rfl
  intro k _
  exact waitMass_project hp hp1 (active k) (s k)

/-- The padded clock includes the final success in each step. -/
def paddedAttempts {N : ℕ} (r : Fin N → ℕ) : ℕ := ∑ k : Fin N, (r k + 1)

/-- The physical clock counts only attempts at nonidentity steps. -/
def physicalAttempts {N : ℕ} (active : Fin N → Bool) (r : Fin N → ℕ) : ℕ :=
  ∑ k, if active k then r k + 1 else 0

lemma physicalAttempts_project {N : ℕ} (active : Fin N → Bool) (r : Fin N → ℕ) :
    physicalAttempts active (projectHistory active r) = physicalAttempts active r := by
  apply Finset.sum_congr rfl
  intro k _
  cases h : active k <;> simp [projectHistory, projectWait, h]

lemma physicalAttempts_le_padded {N : ℕ} (active : Fin N → Bool) (r : Fin N → ℕ) :
    physicalAttempts active r ≤ paddedAttempts r := by
  unfold physicalAttempts paddedAttempts
  exact Finset.sum_le_sum (s := Finset.univ)
    (f := fun k : Fin N => if active k then r k + 1 else 0)
    (g := fun k : Fin N => r k + 1) fun k _ => by split_ifs <;> omega

/-- Exact sum of the native costs on an execution history; the caller supplies
the actual outcome-dependent gate count for each attempt. -/
def physicalHistoryGateCount {N : ℕ} (active : Fin N → Bool) (r : Fin N → ℕ)
    (cost : (k : Fin N) → Fin (r k + 1) → ℕ) : ℕ :=
  ∑ k, if active k then ∑ a, cost k a else 0

lemma physicalHistoryGateCount_le {N C : ℕ} (active : Fin N → Bool) (r : Fin N → ℕ)
    (cost : (k : Fin N) → Fin (r k + 1) → ℕ) (hcost : ∀ k a, cost k a ≤ C) :
    physicalHistoryGateCount active r cost ≤ C * physicalAttempts active r := by
  rw [physicalHistoryGateCount, physicalAttempts, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro k _
  cases h : active k with
  | false => simp
  | true =>
      simp only [if_true]
      calc
        (∑ a : Fin (r k + 1), cost k a) ≤ ∑ _a : Fin (r k + 1), C :=
          Finset.sum_le_sum fun a _ => hcost k a
        _ = C * (r k + 1) := by simp [Nat.mul_comm]

lemma physicalHistoryGateCount_le_padded {N C M : ℕ} (active : Fin N → Bool)
    (r : Fin N → ℕ) (cost : (k : Fin N) → Fin (r k + 1) → ℕ)
    (hcost : ∀ k a, cost k a ≤ C) (hclock : paddedAttempts r ≤ M) :
    physicalHistoryGateCount active r cost ≤ C * M :=
  (physicalHistoryGateCount_le active r cost hcost).trans
    (Nat.mul_le_mul_left C ((physicalAttempts_le_padded active r).trans hclock))

end STS.Retry

namespace STS

/-- The explicit global clock gives the main text's deliberately coarser
multiplicative confidence bound. Preparation is included. -/
lemma originalGateBudget_le_log {n N : ℕ} (hN : 0 < N)
    {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) :
    ((n + 21 * n * Retry.attemptBudget N (δ / 2) : ℕ) : ℝ) ≤
      320 * n * N * Real.log (2 / δ) := by
  have hd : 0 < δ / 2 := by positivity
  have hd1 : δ / 2 ≤ 1 := by linarith
  have hM := Retry.attemptBudget_le_steps_add_log hN hd hd1
  have heq : (1 : ℝ) / (δ / 2) = 2 / δ := by field_simp [hδ.ne']
  rw [heq] at hM
  have hhalf : (1 / 2 : ℝ) ≤ Real.log 2 := by
    have h := Real.one_sub_inv_le_log_of_pos (by norm_num : (0 : ℝ) < 2)
    norm_num at h
    exact h
  have hratio : (2 : ℝ) ≤ 2 / δ := (le_div_iff₀ hδ).mpr (by linarith)
  have hlog : (1 / 2 : ℝ) ≤ Real.log (2 / δ) :=
    hhalf.trans (Real.log_le_log (by norm_num) hratio)
  have hlog0 : 0 ≤ Real.log (2 / δ) := by linarith
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hnn : (n : ℝ) ≤ n * N := by nlinarith
  have hnnlog := mul_le_mul_of_nonneg_left hlog
    (by positivity : 0 ≤ 2 * (n : ℝ) * N)
  have hnlog := mul_le_mul_of_nonneg_right hnn hlog0
  have hbudget := mul_le_mul_of_nonneg_left hM
    (by positivity : 0 ≤ 21 * (n : ℝ))
  push_cast
  nlinarith [mul_nonneg (mul_nonneg hn0 (Nat.cast_nonneg N)) hlog0]

end STS
