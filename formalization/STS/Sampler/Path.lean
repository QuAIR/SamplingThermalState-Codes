-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Model.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Pi

/-! Finite trajectories and the independent, unbiased reference walk. -/

noncomputable section

open scoped BigOperators

namespace STS

/-- One chosen Pauli axis and one measurement direction. -/
abbrev Step (L : ℕ) := Fin L × Bool

/-- `true` records the positive label direction, `false` the negative one. -/
def signInt (m : Bool) : ℤ := if m then 1 else -1

def signReal (m : Bool) : ℝ := (signInt m : ℝ)

@[simp] lemma signInt_true : signInt true = 1 := rfl
@[simp] lemma signInt_false : signInt false = -1 := rfl
@[simp] lemma signReal_true : signReal true = 1 := by simp [signReal]
@[simp] lemma signReal_false : signReal false = -1 := by simp [signReal]

lemma signReal_sq (m : Bool) : signReal m ^ 2 = 1 := by
  cases m <;> norm_num

/-- All trajectories of exactly `N` steps, before imposing any probability law. -/
abbrev Path (L N : ℕ) := Fin N → Step L

/-- The signed count along each Pauli axis. -/
def endpoint {L N : ℕ} (w : Path L N) (j : Fin L) : ℤ :=
  ∑ k, if (w k).1 = j then signInt (w k).2 else 0

/-- A coordinate is reachable when it is the endpoint of an actual trajectory. -/
def Reachable (L N : ℕ) (x : Fin L → ℤ) : Prop :=
  ∃ w : Path L N, endpoint w = x

/-- A time permutation rearranges steps without changing their signs or axes. -/
def permutePath {L N : ℕ} (π : Equiv.Perm (Fin N)) (w : Path L N) : Path L N :=
  fun k => w (π k)

lemma endpoint_permute {L N : ℕ} (π : Equiv.Perm (Fin N)) (w : Path L N) :
    endpoint (permutePath π w) = endpoint w := by
  funext j
  exact Equiv.sum_comp π (fun k => if (w k).1 = j then signInt (w k).2 else 0)

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- The reference law chooses both signs with probability one half. -/
def referenceStepProbability (s : Step L) : ℝ := F.axisProbability s.1 / 2

lemma referenceStepProbability_pos (s : Step L) :
    0 < F.referenceStepProbability s :=
  div_pos (F.axisProbability_pos s.1) (by norm_num)

lemma sum_referenceStepProbability : ∑ s : Step L, F.referenceStepProbability s = 1 := by
  simp only [referenceStepProbability, Fintype.sum_prod_type]
  calc
    _ = ∑ j, F.axisProbability j := by
      apply Finset.sum_congr rfl
      intro j _
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_bool, nsmul_eq_mul]
      ring
    _ = 1 := F.sum_axisProbability

/-- Probability of a complete trajectory under the independent reference law. -/
def referencePathProbability {N : ℕ} (w : Path L N) : ℝ :=
  ∏ k, F.referenceStepProbability (w k)

lemma referencePathProbability_pos {N : ℕ} (w : Path L N) :
    0 < F.referencePathProbability w :=
  Finset.prod_pos fun k _ => F.referenceStepProbability_pos (w k)

lemma sum_referencePathProbability (N : ℕ) :
    ∑ w : Path L N, F.referencePathProbability w = 1 := by
  simp only [referencePathProbability, ← Fintype.prod_sum]
  simp [F.sum_referenceStepProbability]

lemma referencePathProbability_permute {N : ℕ} (π : Equiv.Perm (Fin N))
    (w : Path L N) :
    F.referencePathProbability (permutePath π w) = F.referencePathProbability w :=
  Equiv.prod_comp π (fun k => F.referenceStepProbability (w k))

/-- The actual label coefficients used by the algorithm. -/
def labelCoefficients {N : ℕ} (w : Path L N) (j : Fin L) : ℝ :=
  F.totalWeight / N * (endpoint w j : ℝ)

/-- The Hamiltonian label reconstructed from the measurement record. -/
def label {N : ℕ} (w : Path L N) : QuantumAlg.Hamiltonian (QuantumAlg.Qubits n) :=
  F.hamiltonian (F.labelCoefficients w)

lemma labelCoefficients_permute {N : ℕ} (π : Equiv.Perm (Fin N)) (w : Path L N) :
    F.labelCoefficients (permutePath π w) = F.labelCoefficients w := by
  funext j
  simp only [labelCoefficients, endpoint_permute]

lemma label_permute {N : ℕ} (π : Equiv.Perm (Fin N)) (w : Path L N) :
    F.label (permutePath π w) = F.label w := by
  simp only [label, labelCoefficients_permute]

/-- Exact endpoint mass of the reference lattice walk. -/
def referenceEndpointProbability (N : ℕ) (x : Fin L → ℤ) : ℝ :=
  ∑ w : Path L N, if endpoint w = x then F.referencePathProbability w else 0

lemma referenceEndpointProbability_nonneg (N : ℕ) (x : Fin L → ℤ) :
    0 ≤ F.referenceEndpointProbability N x := by
  apply Finset.sum_nonneg
  intro w _
  split_ifs
  · exact (F.referencePathProbability_pos w).le
  · exact le_rfl

end PauliFamily

end STS
