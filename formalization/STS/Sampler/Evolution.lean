-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.Instrument
import Mathlib.Data.Fin.Tuple.Basic

/-! The sequential sampler, retaining both axis and measurement probabilities. -/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- The branch includes the classical choice of Pauli axis. -/
def jointBranch (τ : ℝ) (s : Step L) (A : Operator n) : Operator n :=
  (F.axisProbability s.1 : ℂ) • F.driftBranch τ s.1 s.2 A

lemma jointBranch_posSemidef (τ : ℝ) (s : Step L) (A : Operator n)
    (hA : A.PosSemidef) : (F.jointBranch τ s A).PosSemidef := by
  apply (F.driftBranch_posSemidef τ s.1 s.2 A hA).smul
  exact_mod_cast (F.axisProbability_pos s.1).le

lemma sum_jointBranch_trace (τ : ℝ) (A : Operator n) :
    ∑ s : Step L, traceMass (F.jointBranch τ s A) = traceMass A := by
  simp only [jointBranch, traceMass_real_smul, Fintype.sum_prod_type,
    Fintype.sum_bool, ← mul_add, F.driftBranch_trace_sum]
  rw [← Finset.sum_mul, F.sum_axisProbability, one_mul]

/-- Apply the recorded branches in temporal order; the trace is their joint mass. -/
def runPath (τ : ℝ) : {N : ℕ} → Path L N → Operator n → Operator n
  | 0, _, A => A
  | N + 1, w, A => runPath τ (Fin.tail w) (F.jointBranch τ (w 0) A)

@[simp] lemma runPath_zero (τ : ℝ) (w : Path L 0) (A : Operator n) :
    F.runPath τ w A = A := rfl

@[simp] lemma runPath_cons (τ : ℝ) {N : ℕ} (s : Step L) (w : Path L N)
    (A : Operator n) :
    F.runPath τ (Fin.cons s w) A = F.runPath τ w (F.jointBranch τ s A) := by
  simp [runPath]

lemma runPath_posSemidef (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n)
    (hA : A.PosSemidef) : (F.runPath τ w A).PosSemidef := by
  induction N generalizing A with
  | zero => exact hA
  | succ N ih => exact ih (Fin.tail w) _ (F.jointBranch_posSemidef τ _ A hA)

lemma sum_path_succ {N : ℕ} (f : Path L (N + 1) → ℝ) :
    (∑ w, f w) = ∑ s : Step L, ∑ w : Path L N, f (Fin.cons s w) := by
  calc
    (∑ w, f w) = ∑ sw : Step L × Path L N, f (Fin.cons sw.1 sw.2) :=
      (Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (N + 1) => Step L)) f).symm
    _ = _ := Fintype.sum_prod_type _

lemma sum_runPath_trace (τ : ℝ) (N : ℕ) (A : Operator n) :
    ∑ w : Path L N, traceMass (F.runPath τ w A) = traceMass A := by
  induction N generalizing A with
  | zero => simp
  | succ N ih =>
      rw [sum_path_succ]
      simp only [runPath_cons, ih]
      exact F.sum_jointBranch_trace τ A

/-- The product of filters has the latest filter on the left. -/
def pathFilter (τ : ℝ) : {N : ℕ} → Path L N → Operator n
  | 0, _ => 1
  | N + 1, w => pathFilter τ (Fin.tail w) * F.driftFilter τ (w 0).1 (w 0).2

@[simp] lemma pathFilter_zero (τ : ℝ) (w : Path L 0) : F.pathFilter τ w = 1 := rfl

@[simp] lemma pathFilter_cons (τ : ℝ) {N : ℕ} (s : Step L) (w : Path L N) :
    F.pathFilter τ (Fin.cons s w) = F.pathFilter τ w * F.driftFilter τ s.1 s.2 := by
  simp [pathFilter]

@[simp] lemma referencePathProbability_cons {N : ℕ} (s : Step L) (w : Path L N) :
    F.referencePathProbability (Fin.cons s w) =
      F.referenceStepProbability s * F.referencePathProbability w := by
  simp [referencePathProbability, Fin.prod_univ_succ]

/-- Exact path operator, with the likelihood derived from sequential branches. -/
lemma runPath_eq_filter (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n) :
    F.runPath τ w A =
      ((F.referencePathProbability w / Real.cosh τ ^ N : ℝ) : ℂ) •
        (F.pathFilter τ w * A * (F.pathFilter τ w).conjTranspose) := by
  induction N generalizing A with
  | zero => simp [referencePathProbability]
  | succ N ih =>
      rw [show w = Fin.cons (w 0) (Fin.tail w) from (Fin.cons_self_tail w).symm]
      rw [runPath_cons, ih, referencePathProbability_cons, pathFilter_cons]
      simp only [jointBranch, driftBranch, Matrix.mul_smul, Matrix.smul_mul,
        smul_smul, Matrix.conjTranspose_mul,
        Matrix.mul_assoc]
      rw [F.driftFilter_isHermitian]
      congr 1
      push_cast
      unfold referenceStepProbability
      rw [pow_succ]
      push_cast
      field_simp
      <;> ring

/-- The probability of a complete record for an initially normalized state. -/
def pathProbability (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n) : ℝ :=
  traceMass (F.runPath τ w A)

lemma pathProbability_nonneg (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n)
    (hA : A.PosSemidef) : 0 ≤ F.pathProbability τ w A :=
  traceMass_nonneg _ (F.runPath_posSemidef τ w A hA)

lemma sum_pathProbability (τ : ℝ) (N : ℕ) (A : Operator n) (hA : traceMass A = 1) :
    ∑ w : Path L N, F.pathProbability τ w A = 1 :=
  (F.sum_runPath_trace τ N A).trans hA

lemma pathProbability_eq_filter (τ : ℝ) {N : ℕ} (w : Path L N) (A : Operator n) :
    F.pathProbability τ w A = (F.referencePathProbability w / Real.cosh τ ^ N) *
      traceMass (F.pathFilter τ w * A * (F.pathFilter τ w).conjTranspose) := by
  unfold pathProbability
  rw [F.runPath_eq_filter, traceMass_real_smul]

end STS.PauliFamily
