-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitCZ
public import STS.Channel.CircuitCnotBanks
public import STS.Channel.CircuitDecoderBanks
import all STS.Channel.CircuitCZ
import all STS.Channel.CircuitLocalComposition
import all STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitDecoderBanks
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitNative
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

namespace STS.ThermalDriftNative

def correctionGate {n : ℕ} (i : Fin n) : NativeCircuit (3*n) :=
  (cz (aWire i) (sWire i) (a_ne_s i i)).seq
    (cnot (bWire i) (sWire i) (b_ne_s i i))

@[expose] def correctionPhase {n : ℕ} (row : PhysicalBasis (3*n)) (i : Fin n) : ℂ :=
  if row (aWire i) = 1 ∧ row (bWire i) + row (sWire i) = 1 then -1 else 1

def correctionRow {n : ℕ} (i : Fin n) (row : PhysicalBasis (3*n)) : PhysicalBasis (3*n) :=
  Function.update row (sWire i) (row (bWire i) + row (sWire i))

lemma correctionGate_physicalMatrix {n : ℕ} (i : Fin n) (row column : PhysicalBasis (3*n)) :
    physicalMatrix (correctionGate i) row column =
      correctionPhase row i * if correctionRow i row = column then 1 else 0 := by
  rw [correctionGate, physicalMatrix_seq, cnot_mul_apply, cz_physicalMatrix]
  simp only [Matrix.diagonal_apply, Function.update_of_ne (a_ne_s i i), Function.update_self]
  change (if correctionRow i row = column then correctionPhase row i else 0) = _
  by_cases h : correctionRow i row = column <;> simp [h]

def correctionList {n : ℕ} (indices : List (Fin n)) : NativeCircuit (3*n) :=
  run (indices.map correctionGate)

def correctionRows {n : ℕ} : List (Fin n) → PhysicalBasis (3*n) → PhysicalBasis (3*n)
  | [], row => row
  | i :: rest, row => correctionRow i (correctionRows rest row)

def correctionWeight {n : ℕ} : List (Fin n) → PhysicalBasis (3*n) → ℂ
  | [], _ => 1
  | i :: rest, row => correctionWeight rest row * correctionPhase (correctionRows rest row) i

lemma correctionList_physicalMatrix {n : ℕ} (indices : List (Fin n))
    (row column : PhysicalBasis (3*n)) :
    physicalMatrix (correctionList indices) row column =
      correctionWeight indices row * if correctionRows indices row = column then 1 else 0 := by
  induction indices generalizing row column with
  | nil =>
    simp [correctionList, run, physicalMatrix, idle, correctionWeight, correctionRows,
      Matrix.one_apply]
    rfl
  | cons i rest ih =>
    change physicalMatrix ((correctionGate i).seq (correctionList rest)) row column = _
    rw [physicalMatrix_seq, Matrix.mul_apply]
    simp only [ih, mul_ite, mul_one, mul_zero, ite_mul, zero_mul]
    rw [Finset.sum_ite_eq]
    simp only [Finset.mem_univ, if_true, correctionGate_physicalMatrix, correctionWeight,
      correctionRows, mul_assoc]
    split_ifs <;> simp_all

lemma correctionRows_a {n : ℕ} (indices : List (Fin n)) (row : PhysicalBasis (3*n)) (i : Fin n) :
    correctionRows indices row (aWire i) = row (aWire i) := by
  induction indices with
  | nil => rfl
  | cons j rest ih => simpa [correctionRows, correctionRow, a_ne_s i j] using ih

lemma correctionRows_b {n : ℕ} (indices : List (Fin n)) (row : PhysicalBasis (3*n)) (i : Fin n) :
    correctionRows indices row (bWire i) = row (bWire i) := by
  induction indices with
  | nil => rfl
  | cons j rest ih => simpa [correctionRows, correctionRow, b_ne_s i j] using ih

lemma correctionRows_s_not_mem {n : ℕ} (indices : List (Fin n)) (row : PhysicalBasis (3*n))
    (i : Fin n) (hi : i ∉ indices) :
    correctionRows indices row (sWire i) = row (sWire i) := by
  induction indices with
  | nil => rfl
  | cons j rest ih =>
    have hi' : i ≠ j ∧ i ∉ rest := by simpa only [List.mem_cons, not_or] using hi
    simpa [correctionRows, correctionRow, sWire_eq_iff, hi'.1] using ih hi'.2

lemma correctionRows_s {n : ℕ} (indices : List (Fin n)) (hn : indices.Nodup)
    (row : PhysicalBasis (3*n)) (i : Fin n) :
    correctionRows indices row (sWire i) =
      if i ∈ indices then row (bWire i) + row (sWire i) else row (sWire i) := by
  induction indices generalizing i with
  | nil => simp [correctionRows]
  | cons j rest ih =>
    have hn' := List.nodup_cons.mp hn
    by_cases hi : i = j
    · subst i
      simp [correctionRows, correctionRow, correctionRows_b,
        correctionRows_s_not_mem rest row j hn'.1]
    · simp [correctionRows, correctionRow, sWire_eq_iff, hi, ih hn'.2]

lemma correctionWeight_eq_prod {n : ℕ} (indices : List (Fin n)) (hn : indices.Nodup)
    (row : PhysicalBasis (3*n)) :
    correctionWeight indices row = (indices.map (correctionPhase row)).prod := by
  induction indices with
  | nil => simp [correctionWeight]
  | cons i rest ih =>
    have hn' := List.nodup_cons.mp hn
    simp only [correctionWeight, ih hn'.2, List.map_cons, List.prod_cons]
    have hp : correctionPhase (correctionRows rest row) i = correctionPhase row i := by
      simp [correctionPhase, correctionRows_a, correctionRows_b,
        correctionRows_s_not_mem rest row i hn'.1]
    rw [hp, mul_comm]

lemma all_correctionRows_s {n : ℕ} (row : PhysicalBasis (3*n)) (i : Fin n) :
    correctionRows (List.ofFn fun j : Fin n => j) row (sWire i) =
      row (bWire i) + row (sWire i) := by
  have hh := correctionRows_s (List.ofFn fun j : Fin n => j)
    (List.nodup_ofFn.mpr Function.injective_id) row i
  simpa using hh

@[expose] def correctionAction {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :=
  (registers.1,
    ((fun i => (registers.1.2.1 i : ZMod 2) + registers.2.1 i),
      (registers.1.2.2 : ZMod 2) + registers.2.2))

lemma correctionRows_coordinates {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    circuitCoordinates k
      (correctionRows (List.ofFn fun j : Fin (k+1) => j) ((circuitCoordinates k).symm registers)) =
      correctionAction registers := by
  change ((wordCoordinates k (fun i => correctionRows _ ((circuitCoordinates k).symm registers) (aWire i)),
    wordCoordinates k (fun i => correctionRows _ ((circuitCoordinates k).symm registers) (bWire i))),
    wordCoordinates k (fun i => correctionRows _ ((circuitCoordinates k).symm registers) (sWire i))) = _
  simp only [correctionRows_a, correctionRows_b, all_correctionRows_s,
    circuitCoordinates_symm_a, circuitCoordinates_symm_b, circuitCoordinates_symm_s,
    Equiv.apply_symm_apply]
  simp [wordCoordinates, correctionAction]

lemma correctionBank_coordinateMatrix {k : ℕ}
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (correctionList (List.ofFn fun i : Fin (k+1) => i)) row column =
      (∏ i : Fin (k+1), correctionPhase ((circuitCoordinates k).symm row) i) *
        if correctionAction row = column then 1 else 0 := by
  change physicalMatrix (correctionList _) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [correctionList_physicalMatrix,
    correctionWeight_eq_prod (List.ofFn fun i : Fin (k+1) => i)
      (List.nodup_ofFn.mpr (by intro i j h; exact h))]
  simp only [List.map_ofFn, List.prod_ofFn, Function.comp_def]
  have he : correctionRows (List.ofFn fun j : Fin (k+1) => j) ((circuitCoordinates k).symm row) =
      (circuitCoordinates k).symm column ↔ correctionAction row = column := by
    rw [← (circuitCoordinates k).apply_eq_iff_eq, correctionRows_coordinates,
      Equiv.apply_symm_apply]
  simp only [he]

lemma decoder_coordinateFactorization (k : ℕ) :
    coordinateMatrix (decoder k) =
      coordinateMatrix (cnotList (bFanInAddresses k)) *
        coordinateMatrix (correctionList (List.ofFn fun i : Fin (k+1) => i)) *
          coordinateMatrix (cnotList (aFanOutAddresses k)) := by
  simp only [decoder, correctionList, correctionGate, cnotList, bFanInAddresses, aFanOutAddresses,
    List.map_ofFn, Function.comp_def, coordinateMatrix_seq]

end STS.ThermalDriftNative
