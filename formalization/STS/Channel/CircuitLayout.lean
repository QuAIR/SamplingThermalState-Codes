-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitNative
import all STS.Channel.CircuitNative
public import QuantumAlg.Components.QubitPrimitive.Basis
public import QuantumAlg.Components.Gates.SingleQubit.Support
import all QuantumAlg.Components.Gates.SingleQubit.Support
import all QuantumAlg.Components.QubitPrimitive.Basis
import all QuantumAlg.Components.QubitPrimitive.Semantics
import all QuantumAlg.Components.QubitPrimitive.Placement
import all QuantumAlg.Core.Base.UnitaryCircuit
import all QuantumAlg.Core.Base.Gate.Unitary.Permutation
import all QuantumAlg.Primitives.Trotter.Native
public import Mathlib.Tactic

/-! Exact physical-basis semantics for the native instructions of U and V. -/

public noncomputable section

open QuantumAlg QuantumAlg.Trotter

namespace STS.ThermalDriftNative

open scoped BigOperators

abbrev PhysicalBasis (n : ℕ) := Fin n → Fin 2

def physicalMatrix {n : ℕ} (body : NativeCircuit n) :
    Matrix (PhysicalBasis n) (PhysicalBasis n) ℂ :=
  (body.matrix OracleModel.emptyInterpretation : HilbertOperator (nativeLayout n).register)

lemma physicalMatrix_seq {n : ℕ} (first second : NativeCircuit n) :
    physicalMatrix (first.seq second) = physicalMatrix second * physicalMatrix first := by
  exact congrArg (fun U : UnitaryOperator (nativeLayout n).register =>
    (U : HilbertOperator (nativeLayout n).register))
      (UnitaryCircuit.seq_matrix OracleModel.emptyInterpretation first second)

lemma cnot_physicalMatrix {n : ℕ} (control target : Fin n) (h : control ≠ target)
    (row column : PhysicalBasis n) :
    physicalMatrix (cnot control target h) row column =
      if Function.update row target (row control + row target) = column then 1 else 0 := by
  change (QubitPrimitive.nativeApplication (QubitLayout.canonical n)
    (QubitPrimitive.cnot control target h)).operator row column = _
  rw [QubitPrimitive.nativeApplication_operator_ofPerm]
  have he := UnitaryOperator.ofPerm_entry
    (R := (QubitLayout.canonical n).toQuantum.register)
    (QubitPrimitive.nativeAmbientPermutation (QubitLayout.canonical n)
      (QubitPrimitive.cnot control target h)) row column
  have hp : QubitPrimitive.nativeAmbientPermutation (QubitLayout.canonical n)
      (QubitPrimitive.cnot control target h) row =
      Function.update row target (row control + row target) :=
    QubitPrimitive.nativeAmbientPermutation_apply (QubitLayout.canonical n)
      (QubitPrimitive.cnot control target h) row
  exact he.trans (congrArg (fun bits : PhysicalBasis n => if bits = column then (1 : ℂ) else 0) hp)

lemma singleAt_physicalMatrix {n : ℕ} (U : UnitaryOperator (Qubits 1)) (wire : Fin n)
    (row column : PhysicalBasis n) :
    physicalMatrix (singleAt U wire) row column =
      U (row wire) (column wire) *
        (if ∀ i, i ≠ wire → row i = column i then 1 else 0) := by
  exact Gate.singleQubitAt_matrix_entry_outside (nativeLayout n) .empty U wire rfl
    row column OracleModel.emptyInterpretation

/-- Tensor entries in physical coordinate order, without binary-label casts. -/
def productMatrix {n : ℕ} (operators : Fin n → Matrix (Fin 2) (Fin 2) ℂ) :
    Matrix (PhysicalBasis n) (PhysicalBasis n) ℂ :=
  fun row column => ∏ i, operators i (row i) (column i)

lemma productMatrix_mul {n : ℕ} (first second : Fin n → Matrix (Fin 2) (Fin 2) ℂ) :
    productMatrix (fun i => first i * second i) = productMatrix first * productMatrix second := by
  ext row column
  simp only [productMatrix, Matrix.mul_apply]
  rw [Fintype.prod_sum]
  apply Finset.sum_congr rfl
  intro intermediate _
  exact Finset.prod_mul_distrib

lemma productMatrix_one (n : ℕ) :
    productMatrix (fun _ : Fin n => (1 : Matrix (Fin 2) (Fin 2) ℂ)) = 1 := by
  ext row column
  simp only [productMatrix, Matrix.one_apply, Fintype.prod_boole]
  simp only [show (∀ i, row i = column i) ↔ row = column from funext_iff.symm]

lemma singleAt_eq_productMatrix {n : ℕ} (U : UnitaryOperator (Qubits 1)) (wire : Fin n) :
    physicalMatrix (singleAt U wire) =
      productMatrix (Function.update (fun _ => (1 : Matrix (Fin 2) (Fin 2) ℂ)) wire
        (U : HilbertOperator (Qubits 1))) := by
  ext row column
  rw [singleAt_physicalMatrix]
  unfold productMatrix
  by_cases h : ∀ i, i ≠ wire → row i = column i
  · rw [if_pos h, mul_one]
    symm
    have hp := Finset.prod_eq_single (s := Finset.univ)
      (f := fun i => Function.update (fun _ => (1 : Matrix (Fin 2) (Fin 2) ℂ)) wire
        (U : HilbertOperator (Qubits 1)) i (row i) (column i)) wire
      (by intro i _ hi; simp [Function.update_of_ne hi, Matrix.one_apply, h i hi])
      (by simp)
    simpa only [Function.update_self] using hp
  · rw [if_neg h, mul_zero]
    symm
    push_neg at h
    obtain ⟨i, hi, hbits⟩ := h
    exact Finset.prod_eq_zero (Finset.mem_univ i)
      (by simp [Function.update_of_ne hi, Matrix.one_apply, hbits])

def singleList {n : ℕ} (gates : List (Fin n × UnitaryOperator (Qubits 1))) : NativeCircuit n :=
  run (gates.map fun gate => singleAt gate.2 gate.1)

def singleLocalMatrices {n : ℕ} : List (Fin n × UnitaryOperator (Qubits 1)) →
    Fin n → Matrix (Fin 2) (Fin 2) ℂ
  | [] => fun _ => 1
  | gate :: rest => fun i => singleLocalMatrices rest i *
      Function.update (fun _ => (1 : Matrix (Fin 2) (Fin 2) ℂ)) gate.1
        (gate.2 : HilbertOperator (Qubits 1)) i

lemma singleList_physicalMatrix {n : ℕ}
    (gates : List (Fin n × UnitaryOperator (Qubits 1))) :
    physicalMatrix (singleList gates) = productMatrix (singleLocalMatrices gates) := by
  induction gates with
  | nil =>
    simp [singleList, run, physicalMatrix, idle, singleLocalMatrices, productMatrix_one]
    rfl
  | cons gate rest ih =>
    change physicalMatrix ((singleAt gate.2 gate.1).seq (singleList rest)) = _
    rw [physicalMatrix_seq, ih, singleAt_eq_productMatrix, ← productMatrix_mul]
    rfl

/-- Distinct placements of one operator act once on precisely the listed wires. -/
lemma singleLocalMatrices_nodup {n : ℕ} (wires : List (Fin n)) (hn : wires.Nodup)
    (U : UnitaryOperator (Qubits 1)) (i : Fin n) :
    singleLocalMatrices (wires.map fun wire => (wire, U)) i =
      if i ∈ wires then (U : HilbertOperator (Qubits 1)) else 1 := by
  induction wires with
  | nil => simp [singleLocalMatrices]
  | cons wire rest ih =>
    have hn' := List.nodup_cons.mp hn
    simp only [List.map_cons, singleLocalMatrices]
    rw [ih hn'.2]
    by_cases hi : i = wire
    · subst i
      simp [hn'.1]
    · simp [hi, Function.update_of_ne hi]

lemma singleList_nodup_physicalMatrix {n : ℕ} (wires : List (Fin n)) (hn : wires.Nodup)
    (U : UnitaryOperator (Qubits 1)) :
    physicalMatrix (singleList (wires.map fun wire => (wire, U))) =
      productMatrix (fun i => if i ∈ wires then (U : HilbertOperator (Qubits 1)) else 1) := by
  rw [singleList_physicalMatrix]
  congr 1
  funext i
  exact singleLocalMatrices_nodup wires hn U i

/-- Ordered CNOT addresses retain their explicit distinctness certificates. -/
abbrev CnotAddress (n : ℕ) := {pair : Fin n × Fin n // pair.1 ≠ pair.2}

def cnotList {n : ℕ} (addresses : List (CnotAddress n)) : NativeCircuit n :=
  run (addresses.map fun address => cnot address.val.1 address.val.2 address.property)

/-- The row permutation follows the reverse of execution order. -/
def cnotRowAction {n : ℕ} : List (CnotAddress n) → PhysicalBasis n → PhysicalBasis n
  | [], row => row
  | address :: rest, row =>
      let intermediate := cnotRowAction rest row
      Function.update intermediate address.val.2
        (intermediate address.val.1 + intermediate address.val.2)

lemma cnotList_physicalMatrix {n : ℕ} (addresses : List (CnotAddress n))
    (row column : PhysicalBasis n) :
    physicalMatrix (cnotList addresses) row column =
      if cnotRowAction addresses row = column then 1 else 0 := by
  induction addresses generalizing row column with
  | nil =>
    simp [cnotList, run, physicalMatrix, idle, cnotRowAction, Matrix.one_apply]
    rfl
  | cons address rest ih =>
    change physicalMatrix ((cnot address.val.1 address.val.2 address.property).seq
      (cnotList rest)) row column = _
    rw [physicalMatrix_seq, Matrix.mul_apply]
    simp only [ih, ite_mul, one_mul, zero_mul]
    rw [Finset.sum_ite_eq]
    simp only [Finset.mem_univ, if_true, cnot_physicalMatrix, cnotRowAction]
    rfl

end STS.ThermalDriftNative
