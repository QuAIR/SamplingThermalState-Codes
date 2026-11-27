-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitCnotLists
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitNative
public import Mathlib.Tactic

public noncomputable section

open scoped BigOperators

namespace STS.ThermalDriftNative

def aFanOutAddresses (k : ℕ) : List (CnotAddress (3*(k+1))) :=
  List.ofFn fun i : Fin k =>
    ⟨(aWire (Fin.last k), aWire i.castSucc), (a_prefix_ne_last i).symm⟩

def bFanInAddresses (k : ℕ) : List (CnotAddress (3*(k+1))) :=
  List.ofFn fun i : Fin k =>
    ⟨(bWire i.castSucc, bWire (Fin.last k)), b_prefix_ne_last i⟩

lemma aFanOut_disjoint (k : ℕ) : ControlsDisjointTargets (aFanOutAddresses k) := by
  intro a ha b hb
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hb
  exact (a_prefix_ne_last j).symm

lemma bFanIn_disjoint (k : ℕ) : ControlsDisjointTargets (bFanInAddresses k) := by
  intro a ha b hb
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hb
  exact b_prefix_ne_last i

@[expose] def aFanOutAction {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :=
  ((((fun i => (registers.1.1.1 i : ZMod 2) + registers.1.1.2), registers.1.1.2),
    registers.1.2), registers.2)

@[expose] def bFanInAction {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :=
  ((registers.1.1,
    (registers.1.2.1, (registers.1.2.2 : ZMod 2) + ∑ i, (registers.1.2.1 i : ZMod 2))),
    registers.2)

lemma aFanOutRowAction_a_prefix {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin k) :
    cnotRowAction (aFanOutAddresses k) row (aWire i.castSucc) =
      (row (aWire i.castSucc) : ZMod 2) + row (aWire (Fin.last k)) := by
  rw [cnotRowAction_sum _ (aFanOut_disjoint k)]
  simp only [aFanOutAddresses, List.map_ofFn, List.sum_ofFn, Function.comp_def,
    aWire_eq_iff, Fin.castSucc_inj, Finset.sum_ite_eq', Finset.mem_univ, if_true]

lemma aFanOutRowAction_a_last {k : ℕ} (row : PhysicalBasis (3*(k+1))) :
    cnotRowAction (aFanOutAddresses k) row (aWire (Fin.last k)) = row (aWire (Fin.last k)) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp haddress
  exact (a_prefix_ne_last i).symm

lemma aFanOutRowAction_b {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (aFanOutAddresses k) row (bWire i) = row (bWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact (a_ne_b j.castSucc i).symm

lemma aFanOutRowAction_s {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (aFanOutAddresses k) row (sWire i) = row (sWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact (a_ne_s j.castSucc i).symm

lemma bFanInRowAction_b_prefix {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin k) :
    cnotRowAction (bFanInAddresses k) row (bWire i.castSucc) = row (bWire i.castSucc) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact b_prefix_ne_last i

lemma bFanInRowAction_b_last {k : ℕ} (row : PhysicalBasis (3*(k+1))) :
    cnotRowAction (bFanInAddresses k) row (bWire (Fin.last k)) =
      (row (bWire (Fin.last k)) : ZMod 2) + ∑ i : Fin k, (row (bWire i.castSucc) : ZMod 2) := by
  rw [cnotRowAction_sum _ (bFanIn_disjoint k)]
  simp [bFanInAddresses, List.map_ofFn, List.sum_ofFn]

lemma bFanInRowAction_a {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (bFanInAddresses k) row (aWire i) = row (aWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact a_ne_b i (Fin.last k)

lemma bFanInRowAction_s {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (bFanInAddresses k) row (sWire i) = row (sWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact (b_ne_s (Fin.last k) i).symm

lemma aFanOutRowAction_coordinates {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    circuitCoordinates k
      (cnotRowAction (aFanOutAddresses k) ((circuitCoordinates k).symm registers)) =
      aFanOutAction registers := by
  simp [circuitCoordinates, registerCoordinates, wordCoordinates, aFanOutAction,
    aFanOutRowAction_a_prefix, aFanOutRowAction_a_last, aFanOutRowAction_b, aFanOutRowAction_s]

lemma bFanInRowAction_coordinates {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    circuitCoordinates k
      (cnotRowAction (bFanInAddresses k) ((circuitCoordinates k).symm registers)) =
      bFanInAction registers := by
  simp [circuitCoordinates, registerCoordinates, wordCoordinates, bFanInAction,
    bFanInRowAction_b_prefix, bFanInRowAction_b_last, bFanInRowAction_a, bFanInRowAction_s]

lemma aFanOut_coordinateMatrix {k : ℕ}
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (cnotList (aFanOutAddresses k)) row column =
      if aFanOutAction row = column then 1 else 0 := by
  change physicalMatrix (cnotList (aFanOutAddresses k)) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [cnotList_physicalMatrix]
  have he : cnotRowAction (aFanOutAddresses k) ((circuitCoordinates k).symm row) =
      (circuitCoordinates k).symm column ↔ aFanOutAction row = column := by
    rw [← (circuitCoordinates k).apply_eq_iff_eq, aFanOutRowAction_coordinates,
      Equiv.apply_symm_apply]
  simp only [he]

lemma bFanIn_coordinateMatrix {k : ℕ}
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (cnotList (bFanInAddresses k)) row column =
      if bFanInAction row = column then 1 else 0 := by
  change physicalMatrix (cnotList (bFanInAddresses k)) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [cnotList_physicalMatrix]
  have he : cnotRowAction (bFanInAddresses k) ((circuitCoordinates k).symm row) =
      (circuitCoordinates k).symm column ↔ bFanInAction row = column := by
    rw [← (circuitCoordinates k).apply_eq_iff_eq, bFanInRowAction_coordinates,
      Equiv.apply_symm_apply]
  simp only [he]

end STS.ThermalDriftNative
