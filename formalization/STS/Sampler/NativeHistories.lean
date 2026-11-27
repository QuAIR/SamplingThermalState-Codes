-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.NativeExecution
import STS.Channel.OriginalRetry

/-!
Coarse success/fallback histories of the original native execution. The state
recursion and the gate-count recursion follow the same selected axes. Detailed
ancilla outcomes enter the reset words; all such outcomes obey the same count,
so no assumption on their distribution is needed for the resource guarantee.
-/

noncomputable section

open QuantumAlg
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

private lemma sum_masks_succ_generic {α : Type*} [AddCommMonoid α]
    (M : ℕ) (f : Precision.SignWord (M + 1) → α) :
    (∑ v, f v) = ∑ b : Bool, ∑ v : Precision.SignWord M, f (Fin.cons b v) := by
  calc
    _ = ∑ bv : Bool × Precision.SignWord M, f (Fin.cons bv.1 bv.2) :=
      (Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (M + 1) => Bool)) f).symm
    _ = _ := Fintype.sum_prod_type _

/-- Unnormalized state for a finite observed success/fallback mask. Once all
`N` steps have succeeded, the remaining mask is deterministically true and
executes no operation. This padding prevents multiple counting of completed
histories. A mask which has not completed by its end contributes zero. -/
def nativeHistoryRun (τ : ℝ) : (M N : ℕ) → Precision.SignWord M → Path L N →
    Operator n → Operator n
  | 0, 0, _, _, A => A
  | 0, _ + 1, _, _, _ => 0
  | M + 1, 0, v, w, A =>
      if v 0 then nativeHistoryRun τ M 0 (Fin.tail v) w A else 0
  | M + 1, N + 1, v, w, A =>
      if v 0 then
        nativeHistoryRun τ M N (Fin.tail v) (Fin.tail w)
          ((F.axisProbability (w 0).1 : ℂ) •
            OriginalImplementation.actualSuccess (F.pauli (w 0).1) τ (w 0).2 A)
      else
        nativeHistoryRun τ M (N + 1) (Fin.tail v) w
          (OriginalImplementation.actualFallback (F.pauli (w 0).1) τ A)

def nativeHistoryCoefficient (τ : ℝ) : (M N : ℕ) → Precision.SignWord M → Path L N → ℝ
  | 0, 0, _, _ => 1
  | 0, _ + 1, _, _ => 0
  | M + 1, 0, v, w =>
      if v 0 then nativeHistoryCoefficient τ M 0 (Fin.tail v) w else 0
  | M + 1, N + 1, v, w =>
      if v 0 then
        (1 - OriginalImplementation.fallbackScalar (F.pauli (w 0).1) τ) *
          nativeHistoryCoefficient τ M N (Fin.tail v) (Fin.tail w)
      else
        OriginalImplementation.fallbackScalar (F.pauli (w 0).1) τ *
          nativeHistoryCoefficient τ M (N + 1) (Fin.tail v) w

lemma nativeHistoryCoefficient_nonneg (τ : ℝ) (M N : ℕ)
    (v : Precision.SignWord M) (w : Path L N) :
    0 ≤ F.nativeHistoryCoefficient τ M N v w := by
  induction M generalizing N with
  | zero => cases N <;> simp [nativeHistoryCoefficient]
  | succ M ih =>
      cases N with
      | zero =>
          simp only [nativeHistoryCoefficient]
          split_ifs
          · exact ih 0 (Fin.tail v) w
          · exact le_rfl
      | succ N =>
          simp only [nativeHistoryCoefficient]
          split_ifs
          · apply mul_nonneg
            · have h := OriginalImplementation.fallbackScalar_le_half (F.pauli (w 0).1) τ
              linarith
            · exact ih N (Fin.tail v) (Fin.tail w)
          · exact mul_nonneg (OriginalImplementation.fallbackScalar_nonneg _ _)
              (ih (N + 1) (Fin.tail v) w)

/-- Each individual retry history has the same successful conditional state;
the mask changes only its scalar likelihood. -/
lemma nativeHistoryRun_eq_coefficient (τ : ℝ) (M N : ℕ)
    (v : Precision.SignWord M) (w : Path L N) (A : Operator n) :
    F.nativeHistoryRun τ M N v w A =
      ((F.nativeHistoryCoefficient τ M N v w : ℝ) : ℂ) • F.runPath τ w A := by
  induction M generalizing N A with
  | zero => cases N <;> simp [nativeHistoryRun, nativeHistoryCoefficient, runPath]
  | succ M ih =>
      cases N with
      | zero => simp [nativeHistoryRun, nativeHistoryCoefficient, ih, runPath]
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
          simp only [nativeHistoryRun, nativeHistoryCoefficient]
          split_ifs
          · rw [hs, ih, F.runPath_real_smul, smul_smul]
            change _ • F.runPath τ w A = _ • F.runPath τ w A
            congr 1
            push_cast
            ring
          · rw [OriginalImplementation.actualFallback_eq, ih,
              F.runPath_real_smul, smul_smul]
            congr 1
            push_cast
            ring

lemma nativeHistoryOutput_eq (τ : ℝ) (M N : ℕ)
    (v : Precision.SignWord M) (w : Path L N)
    (hc : F.nativeHistoryCoefficient τ M N v w ≠ 0) :
    normalizeMatrix (F.nativeHistoryRun τ M N v w (Initialization.randomizedState n)) =
      F.nativeOutput τ w := by
  rw [F.nativeHistoryRun_eq_coefficient, normalizeMatrix_real_smul _ hc,
    nativeOutput, F.nativeRunPath_eq]

lemma sum_nativeHistoryRun (τ : ℝ) (M N : ℕ) (w : Path L N) (A : Operator n) :
    (∑ v : Precision.SignWord M, F.nativeHistoryRun τ M N v w A) =
      F.nativeBudgetedRun τ M N w A := by
  induction M generalizing N A with
  | zero => cases N <;> simp [nativeHistoryRun, nativeBudgetedRun, Precision.SignWord]
  | succ M ih =>
      rw [sum_masks_succ_generic]
      cases N <;>
        simp [nativeHistoryRun, nativeBudgetedRun, ih, add_comm]

/-- The counted native circuit words on precisely the history used by
`nativeHistoryRun`. There is no circuit after completion and an identity axis
has an idle native word. Resets are allowed to depend on every fine outcome. -/
def nativeHistoryGateCount (τ : ℝ) : (M N : ℕ) → Precision.SignWord M → Path L N →
    (Fin M → Fin n → Bool) → (Fin M → Fin n → Bool) → ℕ
  | 0, _, _, _, _, _ => 0
  | _ + 1, 0, _, _, _, _ => 0
  | M + 1, N + 1, v, w, a, b =>
      ThermalDriftNative.gateCount
        (OriginalImplementation.actualAttempt (F.pauli (w 0).1) τ (a 0) (b 0)) +
      if v 0 then
        nativeHistoryGateCount τ M N (Fin.tail v) (Fin.tail w) (Fin.tail a) (Fin.tail b)
      else
        nativeHistoryGateCount τ M (N + 1) (Fin.tail v) w (Fin.tail a) (Fin.tail b)

lemma nativeHistoryGateCount_le (τ : ℝ) (M N : ℕ)
    (v : Precision.SignWord M) (w : Path L N) (a b : Fin M → Fin n → Bool) :
    F.nativeHistoryGateCount τ M N v w a b ≤ 21 * n * M := by
  induction M generalizing N with
  | zero => simp [nativeHistoryGateCount]
  | succ M ih =>
      cases N with
      | zero => simp [nativeHistoryGateCount]
      | succ N =>
          have htop := OriginalImplementation.actualAttempt_gateCount_le
            (F.pauli (w 0).1) τ (a 0) (b 0)
          simp only [nativeHistoryGateCount]
          split_ifs
          · calc
              _ ≤ 21 * n + 21 * n * M := Nat.add_le_add htop
                (ih N (Fin.tail v) (Fin.tail w) (Fin.tail a) (Fin.tail b))
              _ = 21 * n * (M + 1) := by ring
          · calc
              _ ≤ 21 * n + 21 * n * M := Nat.add_le_add htop
                (ih (N + 1) (Fin.tail v) w (Fin.tail a) (Fin.tail b))
              _ = 21 * n * (M + 1) := by ring

lemma nativeHistoryGateCount_all_identity (τ : ℝ) (M N : ℕ)
    (hI : ∀ j i, F.pauli j i = .i) (v : Precision.SignWord M) (w : Path L N)
    (a b : Fin M → Fin n → Bool) :
    F.nativeHistoryGateCount τ M N v w a b = 0 := by
  induction M generalizing N with
  | zero => simp [nativeHistoryGateCount]
  | succ M ih =>
      cases N with
      | zero => simp [nativeHistoryGateCount]
      | succ N =>
          rw [nativeHistoryGateCount,
            OriginalImplementation.actualAttempt_identity_gateCount _ (hI (w 0).1)]
          split_ifs <;> simp [ih]

def nativeHistoryTotalGateCount (τ : ℝ) (u : Initialization.BitWord n)
    (M N : ℕ) (v : Precision.SignWord M) (w : Path L N)
    (a b : Fin M → Fin n → Bool) : ℕ :=
  ThermalDriftNative.gateCount (Initialization.prepareBits u) +
    F.nativeHistoryGateCount τ M N v w a b

lemma nativeHistoryTotalGateCount_le (τ : ℝ) (u : Initialization.BitWord n)
    (M N : ℕ) (v : Precision.SignWord M) (w : Path L N)
    (a b : Fin M → Fin n → Bool) :
    F.nativeHistoryTotalGateCount τ u M N v w a b ≤ n + 21 * n * M :=
  Nat.add_le_add (Initialization.prepareBits_gateCount_le u)
    (F.nativeHistoryGateCount_le τ M N v w a b)

lemma sum_nativeHistoryProbability (τ : ℝ) (M N : ℕ) (w : Path L N) :
    (∑ v : Precision.SignWord M, traceMass
      (F.nativeHistoryRun τ M N v w (Initialization.randomizedState n))) =
      F.nativeBudgetedPathProbability τ M w := by
  rw [nativeBudgetedPathProbability, ← F.sum_nativeHistoryRun]
  simp [traceMass]

/-- The unsuccessful mass of the physical history ensemble, declaring a
completed history good only if both its precision and its actual native gate
count satisfy the prescribed bounds. Detailed reset records are arbitrary:
the reduction below holds uniformly for every such assignment and therefore
for their actual measurement distribution. Noncompleted histories are counted
as failures of this certificate; the physical run nevertheless continues. -/
def nativeHistoryFailure (β ε : ℝ) (u : Initialization.BitWord n) (N M : ℕ)
    (a b : Path L N → Precision.SignWord M → Fin M → Fin n → Bool) : ℝ :=
  let τ := β * F.totalWeight / N
  1 - ∑ w : Path L N, ∑ v : Precision.SignWord M,
    if ε < traceDistance
        (normalizeMatrix (F.nativeHistoryRun τ M N v w (Initialization.randomizedState n)))
        (gibbsMatrix β (F.label w)) ∨
        n + 21 * n * M < F.nativeHistoryTotalGateCount τ u M N v w (a w v) (b w v)
    then 0
    else traceMass (F.nativeHistoryRun τ M N v w (Initialization.randomizedState n))

/-- Summing the actual histories connects the cost event to the same physical
completion/precision law bounded in `nativeJointFailure`. -/
lemma nativeHistoryFailure_eq (β ε : ℝ) (u : Initialization.BitWord n) (N M : ℕ)
    (a b : Path L N → Precision.SignWord M → Fin M → Fin n → Bool) :
    F.nativeHistoryFailure β ε u N M a b = F.nativeJointFailure β ε N M := by
  classical
  unfold nativeHistoryFailure nativeJointFailure
  dsimp only
  congr 1
  apply Finset.sum_congr rfl
  intro w _
  have hcost : ∀ v : Precision.SignWord M,
      ¬n + 21 * n * M < F.nativeHistoryTotalGateCount (β * F.totalWeight / N)
        u M N v w (a w v) (b w v) := by
    intro v
    exact not_lt_of_ge (F.nativeHistoryTotalGateCount_le _ u M N v w _ _)
  simp only [hcost, or_false]
  have hpoint : ∀ v : Precision.SignWord M,
      (if ε < traceDistance
          (normalizeMatrix (F.nativeHistoryRun (β * F.totalWeight / N) M N v w
            (Initialization.randomizedState n))) (gibbsMatrix β (F.label w)) then 0
        else traceMass (F.nativeHistoryRun (β * F.totalWeight / N) M N v w
          (Initialization.randomizedState n))) =
      if ε < traceDistance (F.nativeOutput (β * F.totalWeight / N) w)
          (gibbsMatrix β (F.label w)) then 0
        else traceMass (F.nativeHistoryRun (β * F.totalWeight / N) M N v w
          (Initialization.randomizedState n)) := by
    intro v
    by_cases hc : F.nativeHistoryCoefficient (β * F.totalWeight / N) M N v w = 0
    · have hz : F.nativeHistoryRun (β * F.totalWeight / N) M N v w
          (Initialization.randomizedState n) = 0 := by
        rw [F.nativeHistoryRun_eq_coefficient, hc]
        simp
      simp [hz, traceMass]
    · rw [F.nativeHistoryOutput_eq _ M N v w hc]
  rw [Finset.sum_congr rfl (fun v _ => hpoint v)]
  split_ifs
  · simp
  · exact F.sum_nativeHistoryProbability _ M N w

end STS.PauliFamily
