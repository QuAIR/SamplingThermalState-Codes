-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitSwap
public import STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitSwap
import all STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitNative
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter

namespace STS.ThermalDriftNative

def swapList {n : ℕ} (indices : List (Fin n)) : NativeCircuit (3*n) :=
  run (indices.map fun i => swap (bWire i) (sWire i) (b_ne_s i i))

def swapRows {n : ℕ} : List (Fin n) → PhysicalBasis (3*n) → PhysicalBasis (3*n)
  | [], row => row
  | i :: rest, row => swapRow (bWire i) (sWire i) (swapRows rest row)

lemma swapList_physicalMatrix {n : ℕ} (indices : List (Fin n))
    (row column : PhysicalBasis (3*n)) :
    physicalMatrix (swapList indices) row column = if swapRows indices row = column then 1 else 0 := by
  induction indices generalizing row column with
  | nil =>
    simp [swapList, run, physicalMatrix, idle, swapRows, Matrix.one_apply]
    rfl
  | cons i rest ih =>
    change physicalMatrix ((swap (bWire i) (sWire i) (b_ne_s i i)).seq
      (swapList rest)) row column = _
    rw [physicalMatrix_seq, Matrix.mul_apply]
    simp only [ih, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, if_true, swap_physicalMatrix, swapRows]
    rfl

lemma swapRows_a {n : ℕ} (indices : List (Fin n)) (row : PhysicalBasis (3*n)) (i : Fin n) :
    swapRows indices row (aWire i) = row (aWire i) := by
  induction indices with
  | nil => rfl
  | cons j rest ih =>
    simpa [swapRows, swapRow, a_ne_b i j, a_ne_s i j] using ih

lemma swapRows_b_s {n : ℕ} (indices : List (Fin n)) (hn : indices.Nodup)
    (row : PhysicalBasis (3*n)) (i : Fin n) :
    (swapRows indices row (bWire i) = if i ∈ indices then row (sWire i) else row (bWire i)) ∧
    (swapRows indices row (sWire i) = if i ∈ indices then row (bWire i) else row (sWire i)) := by
  induction indices generalizing i with
  | nil => simp [swapRows]
  | cons j rest ih =>
    have hn' := List.nodup_cons.mp hn
    have hh := ih hn'.2 i
    by_cases hi : i = j
    · subst i
      simp only [swapRows, swapRow, Function.update_of_ne (b_ne_s j j),
        Function.update_self]
      simp [hh.1, hh.2, hn'.1]
    · simp [swapRows, swapRow, bWire_eq_iff, sWire_eq_iff, b_ne_s i j,
        (b_ne_s j i).symm, hi, hh.1, hh.2]

lemma all_swapRows_b {n : ℕ} (row : PhysicalBasis (3*n)) (i : Fin n) :
    swapRows (List.ofFn fun j : Fin n => j) row (bWire i) = row (sWire i) := by
  have hh := (swapRows_b_s (List.ofFn fun j : Fin n => j)
    (List.nodup_ofFn.mpr Function.injective_id) row i).1
  simpa using hh

lemma all_swapRows_s {n : ℕ} (row : PhysicalBasis (3*n)) (i : Fin n) :
    swapRows (List.ofFn fun j : Fin n => j) row (sWire i) = row (bWire i) := by
  have hh := (swapRows_b_s (List.ofFn fun j : Fin n => j)
    (List.nodup_ofFn.mpr Function.injective_id) row i).2
  simpa using hh

lemma swapRows_coordinates {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    circuitCoordinates k
      (swapRows (List.ofFn fun j : Fin (k+1) => j) ((circuitCoordinates k).symm registers)) =
      ((registers.1.1, registers.2), registers.1.2) := by
  change ((wordCoordinates k (fun i => swapRows _ ((circuitCoordinates k).symm registers) (aWire i)),
    wordCoordinates k (fun i => swapRows _ ((circuitCoordinates k).symm registers) (bWire i))),
    wordCoordinates k (fun i => swapRows _ ((circuitCoordinates k).symm registers) (sWire i))) = _
  simp only [swapRows_a, all_swapRows_b, all_swapRows_s,
    circuitCoordinates_symm_a, circuitCoordinates_symm_b, circuitCoordinates_symm_s,
    Equiv.apply_symm_apply]

lemma swapBank_coordinateMatrix {k : ℕ}
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (swapBank k) row column =
      if ((row.1.1, row.2), row.1.2) = column then 1 else 0 := by
  have hword : swapBank k = swapList (List.ofFn fun i : Fin (k+1) => i) := by
    simp [swapBank, swapList, List.map_ofFn, Function.comp_def]
  rw [hword]
  change physicalMatrix (swapList _) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [swapList_physicalMatrix]
  have he : swapRows (List.ofFn fun i : Fin (k+1) => i) ((circuitCoordinates k).symm row) =
      (circuitCoordinates k).symm column ↔ ((row.1.1, row.2), row.1.2) = column := by
    rw [← (circuitCoordinates k).apply_eq_iff_eq, swapRows_coordinates, Equiv.apply_symm_apply]
  simp only [he]

end STS.ThermalDriftNative
