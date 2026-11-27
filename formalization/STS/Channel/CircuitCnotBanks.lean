-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitCoordinates
public import STS.Channel.CircuitCnotLists
public import STS.Channel.CircuitPreparation
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitCnotLists
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
import all STS.Channel.CircuitPreparation
public import Mathlib.Tactic

public noncomputable section

open scoped BigOperators

namespace STS.ThermalDriftNative

@[simp] lemma aWire_eq_iff {n : ℕ} (i j : Fin n) : aWire i = aWire j ↔ i = j := by
  constructor
  · intro h
    apply Fin.ext
    have hv := congrArg (fun wire : Fin (3*n) => wire.val) h
    simpa only [aWire] using hv
  · rintro rfl
    rfl

@[simp] lemma bWire_eq_iff {n : ℕ} (i j : Fin n) : bWire i = bWire j ↔ i = j := by
  constructor
  · intro h
    apply Fin.ext
    have hh := congrArg Fin.val h
    simpa [bWire] using hh
  · rintro rfl
    rfl

@[simp] lemma sWire_eq_iff {n : ℕ} (i j : Fin n) : sWire i = sWire j ↔ i = j := by
  constructor
  · intro h
    apply Fin.ext
    have hh := congrArg Fin.val h
    simpa [sWire] using hh
  · rintro rfl
    rfl

def aFanInAddresses (k : ℕ) : List (CnotAddress (3*(k+1))) :=
  List.ofFn fun i : Fin k =>
    ⟨(aWire i.castSucc, aWire (Fin.last k)), a_prefix_ne_last i⟩

def copyAddresses (k : ℕ) : List (CnotAddress (3*(k+1))) :=
  List.ofFn fun i : Fin (k+1) => ⟨(aWire i, bWire i), a_ne_b i i⟩

lemma aFanIn_disjoint (k : ℕ) : ControlsDisjointTargets (aFanInAddresses k) := by
  intro a ha b hb
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hb
  exact a_prefix_ne_last i

lemma copy_disjoint (k : ℕ) : ControlsDisjointTargets (copyAddresses k) := by
  intro a ha b hb
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ha
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hb
  exact a_ne_b i j

@[expose] def aFanInAction {k : ℕ} (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :=
  (((registers.1.1.1, (registers.1.1.2 : ZMod 2) + ∑ i, (registers.1.1.1 i : ZMod 2)),
    registers.1.2), registers.2)

@[expose] def copyAction {k : ℕ} (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :=
  ((registers.1.1,
    (fun i => (registers.1.2.1 i : ZMod 2) + registers.1.1.1 i,
      (registers.1.2.2 : ZMod 2) + registers.1.1.2)), registers.2)

lemma aFanInRowAction_a_prefix {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin k) :
    cnotRowAction (aFanInAddresses k) row (aWire i.castSucc) = row (aWire i.castSucc) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact a_prefix_ne_last i

lemma aFanInRowAction_a_last {k : ℕ} (row : PhysicalBasis (3*(k+1))) :
    cnotRowAction (aFanInAddresses k) row (aWire (Fin.last k)) =
      (row (aWire (Fin.last k)) : ZMod 2) + ∑ i : Fin k, (row (aWire i.castSucc) : ZMod 2) := by
  rw [cnotRowAction_sum _ (aFanIn_disjoint k)]
  simp [aFanInAddresses, List.map_ofFn, List.sum_ofFn]

lemma aFanInRowAction_b {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (aFanInAddresses k) row (bWire i) = row (bWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact (a_ne_b (Fin.last k) i).symm

lemma aFanInRowAction_s {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (aFanInAddresses k) row (sWire i) = row (sWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact (a_ne_s (Fin.last k) i).symm

lemma copyRowAction_a {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (copyAddresses k) row (aWire i) = row (aWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact a_ne_b i j

lemma copyRowAction_b {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (copyAddresses k) row (bWire i) =
      (row (bWire i) : ZMod 2) + row (aWire i) := by
  rw [cnotRowAction_sum _ (copy_disjoint k)]
  simp only [copyAddresses, List.map_ofFn, List.sum_ofFn, Function.comp_def,
    bWire_eq_iff, Finset.sum_ite_eq', Finset.mem_univ, if_true]

lemma copyRowAction_s {k : ℕ} (row : PhysicalBasis (3*(k+1))) (i : Fin (k+1)) :
    cnotRowAction (copyAddresses k) row (sWire i) = row (sWire i) := by
  apply cnotRowAction_untargeted
  intro address haddress
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp haddress
  exact (b_ne_s j i).symm

lemma aFanInRowAction_coordinates {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    circuitCoordinates k (cnotRowAction (aFanInAddresses k) ((circuitCoordinates k).symm registers)) =
      aFanInAction registers := by
  simp [circuitCoordinates, registerCoordinates, wordCoordinates, aFanInAction,
    aFanInRowAction_a_prefix, aFanInRowAction_a_last, aFanInRowAction_b, aFanInRowAction_s]

lemma copyRowAction_coordinates {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    circuitCoordinates k (cnotRowAction (copyAddresses k) ((circuitCoordinates k).symm registers)) =
      copyAction registers := by
  simp [circuitCoordinates, registerCoordinates, wordCoordinates, copyAction,
    copyRowAction_a, copyRowAction_b, copyRowAction_s]

lemma aFanIn_coordinateMatrix {k : ℕ}
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (cnotList (aFanInAddresses k)) row column =
      if aFanInAction row = column then 1 else 0 := by
  change physicalMatrix (cnotList (aFanInAddresses k)) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [cnotList_physicalMatrix]
  have he : cnotRowAction (aFanInAddresses k) ((circuitCoordinates k).symm row) =
      (circuitCoordinates k).symm column ↔ aFanInAction row = column := by
    rw [← (circuitCoordinates k).apply_eq_iff_eq, aFanInRowAction_coordinates,
      Equiv.apply_symm_apply]
  simp only [he]

lemma copy_coordinateMatrix {k : ℕ}
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (cnotList (copyAddresses k)) row column =
      if copyAction row = column then 1 else 0 := by
  change physicalMatrix (cnotList (copyAddresses k)) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [cnotList_physicalMatrix]
  have he : cnotRowAction (copyAddresses k) ((circuitCoordinates k).symm row) =
      (circuitCoordinates k).symm column ↔ copyAction row = column := by
    rw [← (circuitCoordinates k).apply_eq_iff_eq, copyRowAction_coordinates,
      Equiv.apply_symm_apply]
  simp only [he]

lemma preparation_coordinateFactorization (k : ℕ) (θ : ℝ) :
    coordinateMatrix (preparation k θ) =
      coordinateMatrix (cnotList (copyAddresses k)) *
        coordinateMatrix (cnotList (aFanInAddresses k)) *
          coordinateMatrix (preparationInitial k θ) := by
  simp only [preparation, preparationInitial, cnotList, copyAddresses, aFanInAddresses,
    List.map_ofFn, Function.comp_def, coordinateMatrix_seq]
  simp only [Matrix.mul_assoc]

end STS.ThermalDriftNative
