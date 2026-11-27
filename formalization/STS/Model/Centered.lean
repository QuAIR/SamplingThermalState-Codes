-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Model.Gibbs
import STS.Model.PauliTrace

/-! Removing identity components for error analysis preserves normalized states. -/

noncomputable section

open QuantumAlg
open scoped ComplexOrder

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- The scalar component of a phase-free Pauli string. -/
def identityCoefficient (j : Fin L) : ℝ :=
  if ∀ k, F.pauli j k = .i then 1 else 0

/-- The traceless Pauli component; identity axes become zero. -/
def centeredOperator (j : Fin L) : Operator n :=
  if ∀ k, F.pauli j k = .i then 0 else F.operator j

lemma centeredOperator_trace (j : Fin L) : (F.centeredOperator j).trace = 0 := by
  unfold centeredOperator
  split_ifs with h
  · simp
  · unfold operator
    simpa only [if_neg h] using pauliString_trace (F.pauli j)

lemma centeredOperator_isHermitian (j : Fin L) : (F.centeredOperator j).IsHermitian := by
  unfold centeredOperator
  split_ifs
  · exact Matrix.isHermitian_zero
  · exact F.operator_isHermitian j

lemma centeredOperator_zero_or_involution (j : Fin L) :
    F.centeredOperator j = 0 ∨ F.centeredOperator j * F.centeredOperator j = 1 := by
  unfold centeredOperator
  split_ifs
  · exact Or.inl rfl
  · exact Or.inr (F.operator_mul_self j)

lemma centeredOperator_opNorm (j : Fin L) :
    HilbertOperator.opNorm (F.centeredOperator j) ≤ 1 := by
  unfold centeredOperator
  split_ifs
  · simp [HilbertOperator.opNorm_zero]
  · exact (F.operator_opNorm j).le

lemma operator_eq_centered_add_identity (j : Fin L) :
    F.operator j = F.centeredOperator j + (F.identityCoefficient j : ℂ) • 1 := by
  unfold centeredOperator identityCoefficient
  split_ifs with h
  · simpa [operator] using pauliString_op_eq_one (F.pauli j) h
  · simp

end STS.PauliFamily
