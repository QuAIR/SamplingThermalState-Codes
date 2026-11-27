-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.OriginalImplementation
import STS.Precision.Rate
import STS.Sampler.Initialization
import STS.Sampler.RetryProjection

/-!
The sampler executed by the original SWAP instrument, repeated until success.
The auxiliary padded clock is used only to certify a runtime tail; it neither
terminates the physical run nor inserts physical attempts at identity axes.
-/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder

set_option backward.isDefEq.respectTransparency false

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- The completed native step instrument, including each classical axis weight.
The completed branch is obtained by summing the original circuit's retries. -/
def nativeRunPath (τ : ℝ) : {N : ℕ} → Path L N → Operator n → Operator n
  | 0, _, ρ => ρ
  | _N + 1, w, ρ => nativeRunPath τ (Fin.tail w)
      ((F.axisProbability (w 0).1 : ℂ) •
        OriginalImplementation.branch (F.pauli (w 0).1) τ (w 0).2 ρ)

lemma nativeRunPath_eq {N : ℕ} (τ : ℝ) (w : Path L N) (ρ : Operator n) :
    F.nativeRunPath τ w ρ = F.runPath τ w ρ := by
  induction N generalizing ρ with
  | zero => rfl
  | succ N ih =>
      simp only [nativeRunPath, OriginalImplementation.branch_eq_driftBranch, runPath,
        jointBranch, ih]

/-- Initialization bits are discarded; the state is conditioned only on the
successful sampling record, not on the number of retry attempts. -/
def nativeOutput {N : ℕ} (τ : ℝ) (w : Path L N) : Operator n :=
  normalizeMatrix (F.nativeRunPath τ w (Initialization.randomizedState n))

lemma nativeOutput_eq {N : ℕ} (τ : ℝ) (w : Path L N) :
    F.nativeOutput τ w = F.outputMatrix τ w := by
  rw [nativeOutput, Initialization.randomizedState_eq_maximallyMixed, F.nativeRunPath_eq]
  rfl

/-- A nonidentity Pauli executes the original circuit. An identity Pauli only
draws its direction classically, and has zero quantum gate cost. -/
def nativeActive {N : ℕ} (w : Path L N) (k : Fin N) : Bool :=
  decide (0 < OriginalImplementation.supportSize (F.pauli (w k).1))

/-- Completion probability along a specified successful record. The clock
counts original attempts and immediate classical identity steps. -/
def nativeCompletion {N : ℕ} (τ : ℝ) (M : ℕ) (w : Path L N) : ℝ :=
  Retry.variableCompletion M N fun k =>
    OriginalImplementation.fallbackScalar (F.pauli (w k).1) τ

lemma nativeCompletion_bounds {N : ℕ} (τ : ℝ) (M : ℕ) (w : Path L N) :
    0 ≤ F.nativeCompletion τ M w ∧ F.nativeCompletion τ M w ≤ 1 := by
  have hb : ∀ k : Fin N,
      0 ≤ OriginalImplementation.fallbackScalar (F.pauli (w k).1) τ ∧
      OriginalImplementation.fallbackScalar (F.pauli (w k).1) τ ≤ 1 := by
    intro k
    exact ⟨OriginalImplementation.fallbackScalar_nonneg _ _,
      (OriginalImplementation.fallbackScalar_le _ _).trans
        (ThermalDriftCircuit.fallbackProbability_lt_one τ).le⟩
  exact ⟨Retry.variableCompletion_nonneg M N _ hb,
    Retry.variableCompletion_le_one M N _ hb⟩

lemma nativeCompletion_ge_padded {N : ℕ} (τ : ℝ) (M : ℕ) (w : Path L N) :
    Retry.completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M ≤
      F.nativeCompletion τ M w := by
  apply Retry.completionCoefficient_le_variable
    (ThermalDriftCircuit.fallbackProbability_pos τ).le
    (ThermalDriftCircuit.fallbackProbability_lt_one τ).le
  intro k
  exact ⟨OriginalImplementation.fallbackScalar_nonneg (F.pauli (w k).1) τ,
    OriginalImplementation.fallbackScalar_le (F.pauli (w k).1) τ⟩

lemma nativeCompletion_tendsto_one {N : ℕ} (τ : ℝ) (w : Path L N) :
    Filter.Tendsto (fun M => F.nativeCompletion τ M w) Filter.atTop (nhds 1) := by
  apply Retry.variableCompletion_tendsto_one
    (ThermalDriftCircuit.fallbackProbability_pos τ).le
    (ThermalDriftCircuit.fallbackProbability_le_half τ)
  intro k
  exact ⟨OriginalImplementation.fallbackScalar_nonneg _ _,
    OriginalImplementation.fallbackScalar_le _ _⟩

/-- Finite completed subensemble of the actual original instrument. `M` is a
clock threshold used to describe an event, not a stopping rule for the sampler.
An identity step immediately takes its classical success branch. -/
def nativeBudgetedRun (τ : ℝ) : (M N : ℕ) → Path L N → Operator n → Operator n
  | _, 0, _, A => A
  | 0, _ + 1, _, _ => 0
  | M + 1, N + 1, w, A =>
      nativeBudgetedRun τ M (N + 1) w
        (OriginalImplementation.actualFallback (F.pauli (w 0).1) τ A) +
      nativeBudgetedRun τ M N (Fin.tail w)
        ((F.axisProbability (w 0).1 : ℂ) •
          OriginalImplementation.actualSuccess (F.pauli (w 0).1) τ (w 0).2 A)

lemma nativeBudgetedRun_eq_completion (τ : ℝ) (M N : ℕ)
    (w : Path L N) (A : Operator n) :
    F.nativeBudgetedRun τ M N w A =
      ((F.nativeCompletion τ M w : ℝ) : ℂ) • F.runPath τ w A := by
  induction M generalizing N A with
  | zero => cases N <;> simp [nativeBudgetedRun, nativeCompletion, Retry.variableCompletion]
  | succ M ih =>
      cases N with
      | zero => simp [nativeBudgetedRun, nativeCompletion, Retry.variableCompletion, runPath]
      | succ N =>
          have hs : (F.axisProbability (w 0).1 : ℂ) •
              OriginalImplementation.actualSuccess (F.pauli (w 0).1) τ (w 0).2 A =
            (((1 - OriginalImplementation.fallbackScalar (F.pauli (w 0).1) τ : ℝ) : ℂ)) •
              F.jointBranch τ (w 0) A := by
            rw [OriginalImplementation.actualSuccess_eq,
              OriginalImplementation.branch_eq_driftBranch]
            simp only [jointBranch, smul_smul]
            congr 1
            ring
          rw [nativeBudgetedRun, OriginalImplementation.actualFallback_eq, hs, ih, ih,
            F.runPath_real_smul, F.runPath_real_smul]
          have hpath : F.runPath τ (Fin.tail w) (F.jointBranch τ (w 0) A) =
              F.runPath τ w A := rfl
          rw [hpath, smul_smul, smul_smul, ← add_smul]
          congr 1
          change _ = ((OriginalImplementation.fallbackScalar (F.pauli (w 0).1) τ *
            F.nativeCompletion τ M w +
            (1 - OriginalImplementation.fallbackScalar (F.pauli (w 0).1) τ) *
              F.nativeCompletion τ M (Fin.tail w) : ℝ) : ℂ)
          push_cast
          ring

/-- The actual completed histories exhaust the ideal successful instrument as
the observation threshold increases. No timeout is part of the algorithm. -/
lemma nativeBudgetedRun_tendsto {N : ℕ} (τ : ℝ) (w : Path L N) (A : Operator n) :
    Filter.Tendsto (fun M => F.nativeBudgetedRun τ M N w A)
      Filter.atTop (nhds (F.runPath τ w A)) := by
  have hc : Filter.Tendsto (fun M => ((F.nativeCompletion τ M w : ℝ) : ℂ))
      Filter.atTop (nhds (1 : ℂ)) :=
    (Complex.continuous_ofReal.tendsto 1).comp (F.nativeCompletion_tendsto_one τ w)
  simpa only [F.nativeBudgetedRun_eq_completion, one_smul] using
    hc.smul_const (F.runPath τ w A)

def nativeBudgetedPathProbability {N : ℕ} (τ : ℝ) (M : ℕ) (w : Path L N) : ℝ :=
  traceMass (F.nativeBudgetedRun τ M N w (Initialization.randomizedState n))

lemma nativeBudgetedPathProbability_eq {N : ℕ} (τ : ℝ) (M : ℕ) (w : Path L N) :
    F.nativeBudgetedPathProbability τ M w =
      F.nativeCompletion τ M w * F.pathProbability τ w (maximallyMixed n) := by
  rw [nativeBudgetedPathProbability, F.nativeBudgetedRun_eq_completion,
    Initialization.randomizedState_eq_maximallyMixed, traceMass_real_smul]
  rfl

lemma nativeBudgetedPathProbability_bounds {N : ℕ} (τ : ℝ) (M : ℕ) (w : Path L N) :
    0 ≤ F.nativeBudgetedPathProbability τ M w ∧
      F.nativeBudgetedPathProbability τ M w ≤ F.pathProbability τ w (maximallyMixed n) := by
  rw [F.nativeBudgetedPathProbability_eq]
  have hp := (F.pathProbability_pos τ w _ (maximallyMixed_posDef n)).le
  refine ⟨mul_nonneg (F.nativeCompletion_bounds τ M w).1 hp, ?_⟩
  simpa only [one_mul] using
    mul_le_mul_of_nonneg_right (F.nativeCompletion_bounds τ M w).2 hp

lemma nativeBudgetedPathProbability_ge_padded {N : ℕ} (τ : ℝ) (M : ℕ)
    (w : Path L N) :
    F.budgetedPathProbability τ M w (maximallyMixed n) ≤
      F.nativeBudgetedPathProbability τ M w := by
  rw [F.nativeBudgetedPathProbability_eq, F.budgetedPathProbability_eq_completion_mul]
  exact mul_le_mul_of_nonneg_right (F.nativeCompletion_ge_padded τ M w)
    (F.pathProbability_pos τ w _ (maximallyMixed_posDef n)).le

/-- The finite padded subensemble is constructed from the completed native
branch, with geometric retry coefficients. At a nonidentity axis these are
the original circuit's actual fallback and success weights. At an identity
axis the padding is removed by `Retry.waitMass_project`. -/
def nativePaddedRun (τ : ℝ) : (M N : ℕ) → Path L N → Operator n → Operator n
  | _, 0, _, A => A
  | 0, _ + 1, _, _ => 0
  | M + 1, N + 1, w, A =>
      nativePaddedRun τ M (N + 1) w
        ((ThermalDriftCircuit.fallbackProbability τ : ℂ) • A) +
      nativePaddedRun τ M N (Fin.tail w)
        (((1 - ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
          ((F.axisProbability (w 0).1 : ℂ) •
            OriginalImplementation.branch (F.pauli (w 0).1) τ (w 0).2 A))

lemma nativePaddedRun_eq (τ : ℝ) (M N : ℕ) (w : Path L N) (A : Operator n) :
    F.nativePaddedRun τ M N w A = F.budgetedRun τ M N w A := by
  induction M generalizing N A with
  | zero => cases N <;> rfl
  | succ M ih =>
      cases N with
      | zero => rfl
      | succ N =>
          rw [nativePaddedRun, budgetedRun, OriginalImplementation.branch_eq_driftBranch,
            ih, ih]
          rfl

lemma nativePaddedRun_eq_completion (τ : ℝ) (M N : ℕ)
    (w : Path L N) (A : Operator n) :
    F.nativePaddedRun τ M N w A =
      ((Retry.completionCoefficient (ThermalDriftCircuit.fallbackProbability τ) N M : ℝ) : ℂ) •
        F.nativeRunPath τ w A := by
  rw [F.nativePaddedRun_eq, F.budgetedRun_eq_completion_smul, F.nativeRunPath_eq]

/-- The exact coordinatewise pushforward erasing all identity-step virtual
waits. This is a probability identity, not a change to the physical algorithm. -/
lemma nativeRetryProjection {N : ℕ} (τ : ℝ) (w : Path L N) (s : Fin N → ℕ) :
    (∏ k, ∑' r : ℕ,
      if Retry.projectWait (F.nativeActive w k) r = s k then
        Retry.waitMass (ThermalDriftCircuit.fallbackProbability τ) r else 0) =
      ∏ k, if F.nativeActive w k then
        Retry.waitMass (ThermalDriftCircuit.fallbackProbability τ) (s k)
      else if s k = 0 then 1 else 0 :=
  Retry.historyMass_project (ThermalDriftCircuit.fallbackProbability_pos τ).le
    (ThermalDriftCircuit.fallbackProbability_lt_one τ) (F.nativeActive w) s

/-- Failure mass under the completed native trajectory instrument. -/
def nativeSamplingFailure (β ε : ℝ) (N : ℕ) : ℝ :=
  ∑ w : Path L N, if ε < traceDistance
      (F.nativeOutput (β * F.totalWeight / N) w) (gibbsMatrix β (F.label w)) then
    traceMass (F.nativeRunPath (β * F.totalWeight / N) w (Initialization.randomizedState n)) else 0

lemma nativeSamplingFailure_eq (β ε : ℝ) (N : ℕ) :
    F.nativeSamplingFailure β ε N =
      F.pathEventMass (β * F.totalWeight / N) (F.samplingErrorEvent β ε N) := by
  classical
  simp only [nativeSamplingFailure, F.nativeOutput_eq, F.nativeRunPath_eq,
    Initialization.randomizedState_eq_maximallyMixed,
    pathEventMass, samplingErrorEvent, Finset.mem_filter, Finset.mem_univ, true_and,
    pathProbability]

/-- Actual clock noncompletion or a bad completed record, written as one minus
the good completed mass. This upper-bounds precision failure or quantum gate
overrun because completed histories of clock at most `M` cost at most
`n + 21*n*M`. The physical sampler itself continues until completion. -/
def nativeJointFailure (β ε : ℝ) (N M : ℕ) : ℝ :=
  let τ := β * F.totalWeight / N
  1 - ∑ w : Path L N, if ε < traceDistance (F.nativeOutput τ w)
      (gibbsMatrix β (F.label w)) then 0
    else F.nativeBudgetedPathProbability τ M w

lemma nativeJointFailure_eq (β ε : ℝ) (N M : ℕ) :
    F.nativeJointFailure β ε N M =
      1 - ∑ w : Path L N, if w ∈ F.samplingErrorEvent β ε N then 0
        else F.nativeBudgetedPathProbability (β * F.totalWeight / N) M w := by
  classical
  simp only [nativeJointFailure, F.nativeOutput_eq, samplingErrorEvent,
    Finset.mem_filter, Finset.mem_univ, true_and]

lemma nativeJointFailure_nonneg (β ε : ℝ) (N M : ℕ) :
    0 ≤ F.nativeJointFailure β ε N M := by
  classical
  rw [F.nativeJointFailure_eq]
  apply sub_nonneg.mpr
  calc
    _ ≤ ∑ w : Path L N,
        F.pathProbability (β * F.totalWeight / N) w (maximallyMixed n) := by
      apply Finset.sum_le_sum
      intro w _
      split_ifs
      · exact (F.pathProbability_pos _ w _ (maximallyMixed_posDef n)).le
      · exact (F.nativeBudgetedPathProbability_bounds _ M w).2
    _ = 1 := F.sum_pathProbability _ N _ (maximallyMixed_traceMass n)

lemma nativeJointFailure_le_padded (β ε : ℝ) (N M : ℕ) :
    F.nativeJointFailure β ε N M ≤
      F.budgetFailureProbability (β * F.totalWeight / N) N M +
      (∑ w : Path L N, if w ∈ F.samplingErrorEvent β ε N then
        F.budgetedPathProbability (β * F.totalWeight / N) M w (maximallyMixed n) else 0) := by
  classical
  let τ := β * F.totalWeight / N
  let E := F.samplingErrorEvent β ε N
  have hgood :
      (∑ w : Path L N, if w ∈ E then 0 else
        F.budgetedPathProbability τ M w (maximallyMixed n)) ≤
      ∑ w : Path L N, if w ∈ E then 0 else F.nativeBudgetedPathProbability τ M w := by
    apply Finset.sum_le_sum
    intro w _
    split_ifs
    · exact le_rfl
    · exact F.nativeBudgetedPathProbability_ge_padded τ M w
  have hsplit : (∑ w : Path L N, F.budgetedPathProbability τ M w (maximallyMixed n)) =
      (∑ w : Path L N, if w ∈ E then 0 else
        F.budgetedPathProbability τ M w (maximallyMixed n)) +
      (∑ w : Path L N, if w ∈ E then
        F.budgetedPathProbability τ M w (maximallyMixed n) else 0) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro w _
    split_ifs <;> simp
  rw [F.nativeJointFailure_eq, budgetFailureProbability]
  change 1 - (∑ w : Path L N, if w ∈ E then 0 else
      F.nativeBudgetedPathProbability τ M w) ≤
    1 - (∑ w : Path L N, F.budgetedPathProbability τ M w (maximallyMixed n)) +
      (∑ w : Path L N, if w ∈ E then
        F.budgetedPathProbability τ M w (maximallyMixed n) else 0)
  linarith

lemma nativeJointFailure_le (β ε : ℝ) (N : ℕ) {δBudget δEvent : ℝ}
    (hδBudget : 0 < δBudget) (hδEvent : 0 ≤ δEvent)
    (hevent : F.nativeSamplingFailure β ε N ≤ δEvent) :
    F.nativeJointFailure β ε N (Retry.attemptBudget N δBudget) ≤ δBudget + δEvent := by
  apply (F.nativeJointFailure_le_padded β ε N _).trans
  apply F.budget_or_event_failure_le
  · exact F.budgetFailureProbability_le _ N hδBudget
  · simpa only [F.nativeSamplingFailure_eq] using hevent
  · exact hδEvent

lemma nativePathProbabilities_sum (τ : ℝ) (N : ℕ) :
    (∑ w : Path L N, traceMass (F.nativeRunPath τ w (maximallyMixed n))) = 1 := by
  simp only [F.nativeRunPath_eq]
  exact F.sum_pathProbability τ N _ (maximallyMixed_traceMass n)

end STS.PauliFamily
