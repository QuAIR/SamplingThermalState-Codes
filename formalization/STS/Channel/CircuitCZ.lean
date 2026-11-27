-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitLocalComposition
import all STS.Channel.CircuitLocalComposition
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
import all QuantumAlg.Components.Gates.Operator
import all QuantumAlg.Components.Kets
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg
open scoped BigOperators

namespace STS.ThermalDriftNative

lemma hadamard_cnot_hadamard_entry (control row column : Fin 2) :
    (∑ intermediate : Fin 2,
      Gate.HOp row intermediate * Gate.HOp (control + intermediate) column) =
      if row = column then (if control = 1 ∧ row = 1 then (-1 : ℂ) else 1) else 0 := by
  fin_cases control <;> fin_cases row <;> fin_cases column <;>
    norm_num [Fin.sum_univ_two, Gate.HOp, Fin.add_def, NormalizedVector.invSqrt2_mul_self]

/-- The real H-CNOT-H word is the controlled-Z diagonal on the full register. -/
lemma cz_physicalMatrix {n : ℕ} (control target : Fin n) (h : control ≠ target) :
    physicalMatrix (cz control target h) = Matrix.diagonal (fun row =>
      if row control = 1 ∧ row target = 1 then (-1 : ℂ) else 1) := by
  ext row column
  rw [cz, physicalMatrix_seq, physicalMatrix_seq, Matrix.mul_assoc, singleAt_mul_apply]
  simp only [cnot_mul_apply, singleAt_physicalMatrix, Function.update_self,
    Function.update_of_ne h, Function.update_idem]
  have houtside (value : Fin 2) :
      (∀ i, i ≠ target → Function.update row target (row control + value) i = column i) ↔
      (∀ i, i ≠ target → row i = column i) := by
    constructor <;> intro hh i hi <;> simpa [Function.update_of_ne hi] using hh i hi
  simp only [houtside, ← mul_assoc]
  rw [← Finset.sum_mul, hadamard_cnot_hadamard_entry]
  simp only [Matrix.diagonal_apply]
  by_cases hfull : row = column
  · subst column
    simp
  · have hn : ¬ (row target = column target ∧ ∀ i, i ≠ target → row i = column i) := by
      intro hh
      apply hfull
      funext i
      by_cases hi : i = target
      · simpa [hi] using hh.1
      · exact hh.2 i hi
    by_cases htarget : row target = column target
    · have hout : ¬ ∀ i, i ≠ target → row i = column i := fun hh => hn ⟨htarget, hh⟩
      simp [hfull, htarget, hout]
    · simp [hfull, htarget]

end STS.ThermalDriftNative
