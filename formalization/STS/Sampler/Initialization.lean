-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.Output
import STS.Sampler.InitializationNative

/-! Uniform independent classical bits and the actual X words prepare I/2^n.
The initialization bits are discarded: the resulting input density matrix
averages over them, while later sampler records remain observable. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

namespace STS.Initialization

/-- Probability of a prescribed list of independent fair binary outcomes. -/
def fairWordMass {n : ℕ} (_w : BitWord n) : ℝ := ∏ _j : Fin n, (1 / 2 : ℝ)

lemma fairWordMass_eq {n : ℕ} (w : BitWord n) : fairWordMass w = ((2 : ℝ) ^ n)⁻¹ := by
  simp [fairWordMass, one_div, inv_pow]

lemma sum_fairWordMass (n : ℕ) : (∑ w : BitWord n, fairWordMass w) = 1 := by
  simp [fairWordMass_eq, BitWord, Fintype.card_fun]

def basisState {n : ℕ} (x : Fin (2 ^ n)) : Operator n :=
  fun i j => if i = x ∧ j = x then 1 else 0

/-- Apply the selected native X word to the all-zero input. -/
def preparedState {n : ℕ} (w : BitWord n) : Operator n :=
  fun i j => (prepareBits w).binaryOperator i 0 * star ((prepareBits w).binaryOperator j 0)

lemma preparedState_eq_basis {n : ℕ} (w : BitWord n) :
    preparedState w = basisState (basisEquiv n w) := by
  ext i j
  rw [preparedState, prepareBits_column, prepareBits_column]
  by_cases hi : i = basisEquiv n w <;> by_cases hj : j = basisEquiv n w <;>
    simp [basisState, hi, hj]

lemma sum_basisState (n : ℕ) : (∑ x : Fin (2 ^ n), basisState x) = (1 : Operator n) := by
  ext i j
  simp only [Matrix.sum_apply]
  by_cases h : i = j
  · subst j
    simp [basisState, Matrix.one_apply, eq_comm]
  · have hx : ∀ x, ¬ (i = x ∧ j = x) := by
      intro x h'
      exact h (h'.1.trans h'.2.symm)
    simp [basisState, Matrix.one_apply, h, hx]

lemma sum_preparedState (n : ℕ) : (∑ w : BitWord n, preparedState w) = (1 : Operator n) := by
  simp_rw [preparedState_eq_basis]
  rw [Equiv.sum_comp (basisEquiv n) basisState, sum_basisState]

def randomizedState (n : ℕ) : Operator n :=
  ∑ w : BitWord n, (fairWordMass w : ℂ) • preparedState w

/-- The mixed initial state is obtained by a normalized finite distribution
over the actual native preparations, rather than assumed as a primitive. -/
lemma randomizedState_eq_maximallyMixed (n : ℕ) : randomizedState n = maximallyMixed n := by
  simp only [randomizedState, fairWordMass_eq, ← Finset.smul_sum, sum_preparedState]
  rfl

end STS.Initialization
