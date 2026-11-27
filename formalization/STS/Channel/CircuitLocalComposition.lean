-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitLayout
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

namespace STS.ThermalDriftNative

lemma splitAt_updated {n : ℕ} (wire : Fin n) (row : PhysicalBasis n) (value : Fin 2) :
    (Equiv.funSplitAt wire (Fin 2)).symm (value, fun i => row i.val) =
      Function.update row wire value := by
  funext i
  by_cases h : i = wire <;> simp [Equiv.funSplitAt, Equiv.piSplitAt, h]

lemma singleAt_mul_apply {n : ℕ} (U : UnitaryOperator (Qubits 1)) (wire : Fin n)
    (M : Matrix (PhysicalBasis n) (PhysicalBasis n) ℂ) (row column : PhysicalBasis n) :
    (physicalMatrix (singleAt U wire) * M) row column =
      ∑ value : Fin 2, U (row wire) value * M (Function.update row wire value) column := by
  let e := Equiv.funSplitAt wire (Fin 2)
  let outside : {i : Fin n // i ≠ wire} → Fin 2 := fun i => row i.val
  have hselected (value : Fin 2) (rest : {i : Fin n // i ≠ wire} → Fin 2) :
      e.symm (value, rest) wire = value := by
    simp [e, Equiv.funSplitAt, Equiv.piSplitAt]
  have houtside (value : Fin 2) (rest : {i : Fin n // i ≠ wire} → Fin 2) :
      (∀ i, i ≠ wire → row i = e.symm (value, rest) i) ↔ rest = outside := by
    constructor
    · intro h
      funext i
      have hi := h i.val i.property
      simpa [e, Equiv.funSplitAt, Equiv.piSplitAt, i.property, outside] using hi.symm
    · intro h
      subst rest
      intro i hi
      simp [e, Equiv.funSplitAt, Equiv.piSplitAt, hi, outside]
  rw [Matrix.mul_apply, ← Equiv.sum_comp e.symm, Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro value _
  simp only [singleAt_physicalMatrix, hselected, houtside, mul_assoc, ite_mul,
    one_mul, zero_mul, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  rw [show e.symm (value, outside) = Function.update row wire value from splitAt_updated wire row value]

/-- Left multiplication by the actual CNOT is exactly row selection. -/
lemma cnot_mul_apply {n : ℕ} (control target : Fin n) (h : control ≠ target)
    (M : Matrix (PhysicalBasis n) (PhysicalBasis n) ℂ) (row column : PhysicalBasis n) :
    (physicalMatrix (cnot control target h) * M) row column =
      M (Function.update row target (row control + row target)) column := by
  simp only [Matrix.mul_apply, cnot_physicalMatrix, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_univ, if_true]

end STS.ThermalDriftNative
