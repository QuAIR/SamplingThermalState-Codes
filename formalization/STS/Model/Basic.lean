-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import QuantumAlg.Components.Pauli.String
import QuantumAlg.Core.Base.Gate.OperatorNorm
import QuantumAlg.Core.Base.Hamiltonian
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Positivity

/-!
The sampler's finite Pauli family.  The positive weights determine the choice
of a Pauli axis; they are not assumed to bound every realized coefficient.
-/

noncomputable section

open scoped BigOperators
open QuantumAlg

namespace STS

/-- Matrices on the computational basis of an `n`-qubit register. -/
abbrev Operator (n : ℕ) := HilbertOperator (Qubits n)

/-- The input family of distinct, phase-free Pauli strings and positive weights. -/
structure PauliFamily (n L : ℕ) where
  pauli : Fin L → PauliString n
  distinct : Function.Injective pauli
  weight : Fin L → ℝ
  weight_pos : ∀ j, 0 < weight j
  nonempty : 0 < L

namespace PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- The raw matrix of a selected Pauli string. -/
def operator (j : Fin L) : Operator n := (F.pauli j).op

/-- The sum of the input weights, denoted by `λ` in the paper. -/
def totalWeight : ℝ := ∑ j, F.weight j

lemma totalWeight_pos : 0 < F.totalWeight := by
  apply Finset.sum_pos
  · intro j _
    exact F.weight_pos j
  · exact ⟨⟨0, F.nonempty⟩, Finset.mem_univ _⟩

/-- The classical probability of selecting one Pauli axis. -/
def axisProbability (j : Fin L) : ℝ := F.weight j / F.totalWeight

lemma axisProbability_pos (j : Fin L) : 0 < F.axisProbability j :=
  div_pos (F.weight_pos j) F.totalWeight_pos

lemma sum_axisProbability : ∑ j, F.axisProbability j = 1 := by
  simp only [axisProbability, ← Finset.sum_div]
  exact div_self F.totalWeight_pos.ne'

lemma operator_isHermitian (j : Fin L) : (F.operator j).IsHermitian :=
  (F.pauli j).op_isHermitian

lemma operator_mul_self (j : Fin L) : F.operator j * F.operator j = 1 := by
  have h := Matrix.mem_unitaryGroup_iff.mp (F.pauli j).op.property
  rw [Matrix.star_eq_conjTranspose, (F.pauli j).op_isHermitian] at h
  exact h

lemma operator_opNorm (j : Fin L) : HilbertOperator.opNorm (F.operator j) = 1 :=
  HilbertOperator.opNorm_of_mem_unitaryGroup (F.pauli j).op.property

/-- The actual Hamiltonian specified by a real coefficient vector. -/
def hamiltonian (c : Fin L → ℝ) : Hamiltonian (Qubits n) :=
  ⟨∑ j, (c j : ℂ) • F.operator j, by
    apply Finset.sum_induction
    · intro A B hA hB
      exact hA.add hB
    · exact Matrix.isHermitian_zero
    · intro j _
      exact (F.operator_isHermitian j).smul (Hamiltonian.isSelfAdjoint_ofReal (c j))⟩

lemma hamiltonian_matrix (c : Fin L → ℝ) :
    (F.hamiltonian c : Operator n) = ∑ j, (c j : ℂ) • F.operator j := rfl

lemma hamiltonian_opNorm_le (c : Fin L → ℝ) :
    (F.hamiltonian c).opNorm ≤ ∑ j, |c j| := by
  rw [Hamiltonian.opNorm_eq, hamiltonian_matrix]
  apply (HilbertOperator.opNorm_sum_le _).trans
  apply Finset.sum_le_sum
  intro j _
  rw [HilbertOperator.opNorm_smul, F.operator_opNorm]
  simp

end PauliFamily

end STS
