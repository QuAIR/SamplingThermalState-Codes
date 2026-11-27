-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitLocalComposition
import all STS.Channel.CircuitLocalComposition
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
public import Mathlib.Data.ZMod.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Tactic

public noncomputable section

namespace STS.ThermalDriftNative

def swapRow {n : ℕ} (first second : Fin n) (row : PhysicalBasis n) : PhysicalBasis n :=
  Function.update (Function.update row first (row second)) second (row first)

lemma three_cnot_updates {n : ℕ} (first second : Fin n) (h : first ≠ second)
    (row : PhysicalBasis n) :
    (let r₁ := Function.update row second (row first + row second)
     let r₂ := Function.update r₁ first (r₁ second + r₁ first)
     Function.update r₂ second (r₂ first + r₂ second)) = swapRow first second row := by
  have h₁ : (row first + row second) + row first = row second := by
    change (row first : ZMod 2) + row second + row first = row second
    rw [add_comm (row first : ZMod 2) (row second)]
    exact CharTwo.add_cancel_right (R := ZMod 2) (row second) (row first)
  have h₂ : row second + (row first + row second) = row first := by
    change (row second : ZMod 2) + (row first + row second) = row first
    rw [add_comm (row first : ZMod 2) (row second)]
    exact CharTwo.add_cancel_left (R := ZMod 2) (row second) (row first)
  simp only [Function.update_self, Function.update_of_ne h, Function.update_of_ne h.symm,
    h₁, h₂]
  funext i
  by_cases hi : i = first
  · subst i
    simp [swapRow, h]
  · by_cases hj : i = second
    · subst i
      simp [swapRow]
    · simp [swapRow, Function.update_of_ne hi, Function.update_of_ne hj]

/-- Three native CNOTs implement SWAP on the two selected wires and the identity
on every other physical coordinate. -/
lemma swap_physicalMatrix {n : ℕ} (first second : Fin n) (h : first ≠ second)
    (row column : PhysicalBasis n) :
    physicalMatrix (swap first second h) row column =
      if swapRow first second row = column then 1 else 0 := by
  rw [swap, physicalMatrix_seq, physicalMatrix_seq, Matrix.mul_assoc,
    cnot_mul_apply, cnot_mul_apply, cnot_physicalMatrix]
  rw [three_cnot_updates first second h row]

end STS.ThermalDriftNative
