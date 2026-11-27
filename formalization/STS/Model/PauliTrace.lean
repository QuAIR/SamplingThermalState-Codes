-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import QuantumAlg.Components.Pauli.String
public import QuantumAlg.Core.Base.Tensor.Basic
import all QuantumAlg.Components.Pauli.String
import all QuantumAlg.Components.Pauli.Letter
import all QuantumAlg.Core.Base.Tensor.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Tactic.NormNum

/-! The identity and traceless alternatives for a phase-free Pauli string. -/

public section

noncomputable section

open QuantumAlg
open scoped BigOperators

namespace STS

lemma matrix_trace_reindex {ι κ : Type*} [Fintype ι] [Fintype κ]
    (e : ι ≃ κ) (M : Matrix ι ι ℂ) :
    (Matrix.reindex e e M).trace = M.trace :=
  Equiv.sum_comp e.symm (fun i => M i i)

lemma trace_tensor {m n : ℕ} (A : HilbertOperator (Qubits m))
    (B : HilbertOperator (Qubits n)) :
    (HilbertOperator.tensor A B).trace = A.trace * B.trace := by
  rw [HilbertOperator.tensor, matrix_trace_reindex, Matrix.trace_kronecker]

lemma pauliLetter_trace (a : PauliLetter) :
    (a.op : HilbertOperator (Qubits 1)).trace = if a = .i then 2 else 0 := by
  cases a <;> simp [Matrix.trace, Fin.sum_univ_two, PauliLetter.letter_op_apply] <;> norm_num

lemma pauliString_trace {n : ℕ} (P : PauliString n) :
    (P.op : HilbertOperator (Qubits n)).trace =
      if (∀ j, P j = .i) then (2 : ℂ) ^ n else 0 := by
  induction n with
  | zero => simp [PauliString.op_zero]
  | succ n ih =>
      rw [PauliString.op_succ_raw, matrix_trace_reindex, trace_tensor,
        pauliLetter_trace, ih]
      by_cases hhead : P 0 = .i
      · by_cases htail : ∀ j : Fin n, P j.succ = .i
        · simp [Fin.forall_fin_succ, hhead, htail, pow_succ, mul_comm]
        · simp [Fin.forall_fin_succ, hhead, htail]
      · simp [Fin.forall_fin_succ, hhead]

lemma pauliString_op_eq_one {n : ℕ} (P : PauliString n) (h : ∀ j, P j = .i) :
    (P.op : HilbertOperator (Qubits n)) = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [PauliString.op_succ_raw, ih (fun j => P j.succ) (fun j => h j.succ), h 0]
      simp only [PauliLetter.op]
      change Matrix.reindex _ _
        (HilbertOperator.tensor (1 : HilbertOperator (Qubits 1)) 1) = _
      rw [HilbertOperator.one_tensor_one, Matrix.reindex_apply,
        Matrix.submatrix_one_equiv]

lemma pauliLetter_mul_eq_identity_iff (a b : PauliLetter) :
    PauliLetter.mulLetter a b = .i ↔ a = b := by
  cases a <;> cases b <;> decide

/-- Distinct phase-free Pauli strings are orthogonal for the matrix trace. -/
lemma pauliString_trace_mul {n : ℕ} (P Q : PauliString n) :
    ((P.op : HilbertOperator (Qubits n)) * (Q.op : HilbertOperator (Qubits n))).trace =
      if P = Q then (2 : ℂ) ^ n else 0 := by
  classical
  by_cases h : P = Q
  · subst Q
    have hU := Matrix.mem_unitaryGroup_iff.mp P.op.property
    rw [Matrix.star_eq_conjTranspose, P.op_isHermitian] at hU
    rw [hU]
    simp [Qubits]
  · rw [PauliString.op_mul_op, Matrix.trace_smul, pauliString_trace]
    have hm : ¬∀ j, PauliString.mul P Q j = .i := by
      intro hm
      apply h
      funext j
      exact (pauliLetter_mul_eq_identity_iff _ _).mp (hm j)
    simp [h, hm]

end STS
