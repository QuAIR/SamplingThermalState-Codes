-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitRetry
import STS.Channel.CircuitSupportTensor
import QuantumAlg.Core.Base.UnitaryCircuit.Placement.Entries
import QuantumAlg.Core.Base.UnitaryCircuit.Placement
import QuantumAlg.Core.Base.UnitaryCircuit.Placement.Entries
import QuantumAlg.Primitives.Trotter.PauliRotation.Tensor
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Tactic

/-! Place the original circuit on the nonidentity support. Relabeling here
selects the wires of the actual gates; it performs no physical SWAP network.
The complement is retained, including all coherences with the support. -/

noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false
set_option maxHeartbeats 1000000

namespace STS.OriginalImplementation

abbrev Active {n : ℕ} (P : PauliString n) := {i : Fin n // P i ≠ .i}
abbrev Inactive {n : ℕ} (P : PauliString n) := {i : Fin n // P i = .i}

def supportSize {n : ℕ} (P : PauliString n) : ℕ := Fintype.card (Active P)

def activeEquiv {n : ℕ} (P : PauliString n) : Fin (supportSize P) ≃ Active P :=
  (Fintype.equivFin (Active P)).symm

def activeWire {n : ℕ} (P : PauliString n) : Fin (supportSize P) ↪ Fin n :=
  ⟨fun i => (activeEquiv P i).val, Subtype.val_injective.comp (activeEquiv P).injective⟩

def supportPauli {n : ℕ} (P : PauliString n) : PauliString (supportSize P) :=
  fun i => P (activeWire P i)

lemma supportPauli_nonidentity {n : ℕ} (P : PauliString n) (i : Fin (supportSize P)) :
    supportPauli P i ≠ .i := (activeEquiv P i).property

lemma supportSize_le {n : ℕ} (P : PauliString n) : supportSize P ≤ n := by
  simpa [supportSize] using Fintype.card_le_of_injective (activeWire P) (activeWire P).injective

abbrev Spectator {n : ℕ} (P : PauliString n) := Inactive P → Fin 2

def splitBits {n : ℕ} (P : PauliString n) :
    ThermalDriftNative.PhysicalBasis n ≃
      ThermalDriftNative.PhysicalBasis (supportSize P) × Spectator P where
  toFun b := (fun i => b (activeWire P i), fun i => b i.val)
  invFun b i := if hi : P i ≠ .i then b.1 ((activeEquiv P).symm ⟨i, hi⟩)
    else b.2 ⟨i, not_not.mp hi⟩
  left_inv b := by
    funext i
    dsimp only
    split_ifs with hi
    · change b ((activeEquiv P ((activeEquiv P).symm ⟨i, hi⟩)).val) = b i
      simp
    · rfl
  right_inv b := by
    apply Prod.ext
    · funext i
      dsimp
      rw [dif_pos (show P (activeWire P i) ≠ .i from supportPauli_nonidentity P i)]
      apply congrArg b.1
      apply (activeEquiv P).injective
      simp [activeWire]
    · funext i
      dsimp
      rw [dif_neg (not_not.mpr i.property)]

def systemCoordinates {n : ℕ} (P : PauliString n) :
    Fin (2^n) ≃ Fin (2^(supportSize P)) × Spectator P :=
  (ThermalDriftNative.binaryPhysicalEquiv n).trans
    ((splitBits P).trans (Equiv.prodCongr
      (ThermalDriftNative.binaryPhysicalEquiv (supportSize P)).symm (Equiv.refl _)))

lemma systemCoordinates_active {n : ℕ} (P : PauliString n) (x : Fin (2^n))
    (i : Fin (supportSize P)) :
    ThermalDriftNative.binaryDigits (systemCoordinates P x).1 i =
      ThermalDriftNative.binaryDigits x (activeWire P i) := by
  change (ThermalDriftNative.binaryPhysicalEquiv (supportSize P))
      ((ThermalDriftNative.binaryPhysicalEquiv (supportSize P)).symm
        (fun j => ThermalDriftNative.binaryDigits x (activeWire P j))) i = _
  simp

lemma systemCoordinates_inactive {n : ℕ} (P : PauliString n) (x : Fin (2^n))
    (i : Inactive P) :
    (systemCoordinates P x).2 i = ThermalDriftNative.binaryDigits x i := rfl

lemma pauli_entry {n : ℕ} (P : PauliString n) (x y : Fin (2^n)) :
    P.op x y = (supportPauli P).op (systemCoordinates P x).1
      (systemCoordinates P y).1 *
        (if (systemCoordinates P x).2 = (systemCoordinates P y).2 then 1 else 0) := by
  classical
  rw [pauli_op_entry,
    ← Fintype.prod_subtype_mul_prod_subtype (fun i => P i = .i)]
  have inactive : (∏ i : Inactive P,
      (P i.val).op (ThermalDriftNative.binaryDigits x i.val) (ThermalDriftNative.binaryDigits y i.val)) =
      (if (systemCoordinates P x).2 = (systemCoordinates P y).2 then (1 : ℂ) else 0) := by
    simp only [show ∀ i : Inactive P, P i.val = .i from fun i => i.property]
    change (∏ i : Inactive P, if ThermalDriftNative.binaryDigits x i.val =
      ThermalDriftNative.binaryDigits y i.val then (1 : ℂ) else 0) = _
    rw [Fintype.prod_boole]
    congr 1
    exact propext (by change (∀ i, (systemCoordinates P x).2 i =
      (systemCoordinates P y).2 i) ↔ _; exact funext_iff.symm)
  rw [inactive, mul_comm]
  congr 1
  rw [← Equiv.prod_comp (activeEquiv P), pauli_op_entry]
  apply Finset.prod_congr rfl
  intro i _
  change (supportPauli P i).op (ThermalDriftNative.binaryDigits x (activeWire P i))
      (ThermalDriftNative.binaryDigits y (activeWire P i)) = _
  rw [← systemCoordinates_active, ← systemCoordinates_active]

/-- Choose the physical locations of the same support inside each of the
three registers. This is an injective wire assignment, not an executed gate. -/
def triplePlacement {r n : ℕ} (position : Fin r ↪ Fin n) : Fin (3*r) ↪ Fin (3*n) :=
  (finProdFinEquiv.symm.toEmbedding.trans
    (Function.Embedding.prodMap (Function.Embedding.refl (Fin 3)) position)).trans
      finProdFinEquiv.toEmbedding

lemma triplePlacement_apply {r n : ℕ} (position : Fin r ↪ Fin n)
    (bank : Fin 3) (wire : Fin r) :
    triplePlacement position (finProdFinEquiv (bank, wire)) =
      finProdFinEquiv (bank, position wire) := by
  simp [triplePlacement]

lemma wire_a_product {r : ℕ} (i : Fin r) :
    ThermalDriftNative.aWire i = finProdFinEquiv ((0 : Fin 3),i) := by
  apply Fin.ext
  simp [ThermalDriftNative.aWire, finProdFinEquiv]

lemma wire_b_product {r : ℕ} (i : Fin r) :
    ThermalDriftNative.bWire i = finProdFinEquiv ((1 : Fin 3),i) := by
  apply Fin.ext
  simp [ThermalDriftNative.bWire, finProdFinEquiv, Nat.add_comm]

lemma wire_s_product {r : ℕ} (i : Fin r) :
    ThermalDriftNative.sWire i = finProdFinEquiv ((2 : Fin 3),i) := by
  apply Fin.ext
  simp [ThermalDriftNative.sWire, finProdFinEquiv, Nat.mul_comm, Nat.add_comm]

lemma triplePlacement_a {r n : ℕ} (position : Fin r ↪ Fin n) (i : Fin r) :
    triplePlacement position (ThermalDriftNative.aWire i) =
      ThermalDriftNative.aWire (position i) := by
  rw [wire_a_product, triplePlacement_apply, ← wire_a_product]

lemma triplePlacement_b {r n : ℕ} (position : Fin r ↪ Fin n) (i : Fin r) :
    triplePlacement position (ThermalDriftNative.bWire i) =
      ThermalDriftNative.bWire (position i) := by
  rw [wire_b_product, triplePlacement_apply, ← wire_b_product]

lemma triplePlacement_s {r n : ℕ} (position : Fin r ↪ Fin n) (i : Fin r) :
    triplePlacement position (ThermalDriftNative.sWire i) =
      ThermalDriftNative.sWire (position i) := by
  rw [wire_s_product, triplePlacement_apply, ← wire_s_product]

def placedWord {r n : ℕ} (position : Fin r ↪ Fin n) (body : NativeCircuit (3*r)) :
    NativeCircuit (3*n) :=
  UnitaryCircuit.placeAt (nativeLayout (3*r)) (nativeLayout (3*n))
    (triplePlacement position) (fun _ => rfl) body

lemma placedWord_gateCount {r n : ℕ} (position : Fin r ↪ Fin n)
    (body : NativeCircuit (3*r)) :
    ThermalDriftNative.gateCount (placedWord position body) =
      ThermalDriftNative.gateCount body := by
  unfold placedWord ThermalDriftNative.gateCount
  exact congrArg Multiset.card (UnitaryCircuit.placeAt_eventCost _ _ _ _ _)

/-- Every actual placed native word acts identically on the unselected
coordinates, without any separability assumption on their state. -/
lemma placedWord_entry {r n : ℕ} (position : Fin r ↪ Fin n)
    (body : NativeCircuit (3*r))
    (row column : ThermalDriftNative.PhysicalBasis (3*n)) :
    ThermalDriftNative.physicalMatrix (placedWord position body) row column =
      ThermalDriftNative.physicalMatrix body
        (fun i => row (triplePlacement position i))
        (fun i => column (triplePlacement position i)) *
      (if (nativeLayout (3*n)).restrictComplementBasis
          (Finset.univ.map (triplePlacement position)) row =
        (nativeLayout (3*n)).restrictComplementBasis
          (Finset.univ.map (triplePlacement position)) column then 1 else 0) := by
  unfold placedWord ThermalDriftNative.physicalMatrix
  rw [UnitaryCircuit.placeAt_matrix, UnitaryCircuit.operatorAt_entry]
  rfl

def selectedEquiv {r n : ℕ} (position : Fin r ↪ Fin n) :
    Fin r ≃ {i : Fin n // i ∈ Finset.univ.map position} :=
  Equiv.ofBijective (fun i => ⟨position i, Finset.mem_map_of_mem _ (Finset.mem_univ i)⟩)
    ⟨fun _ _ h => position.injective (congrArg Subtype.val h), by
      intro i
      obtain ⟨j, _, hj⟩ := Finset.mem_map.mp i.property
      exact ⟨j, Subtype.ext hj⟩⟩

abbrev PlacementComplement {r n : ℕ} (position : Fin r ↪ Fin n) :=
  (nativeLayout n).complementRegister (Finset.univ.map position)

/-- Selected and complementary physical values in an actual placed word. -/
def placementCoordinates {r n : ℕ} (position : Fin r ↪ Fin n) :
    ThermalDriftNative.PhysicalBasis n ≃
      ThermalDriftNative.PhysicalBasis r × (PlacementComplement position).Index :=
  ((nativeLayout n).selectionBasisEquiv (Finset.univ.map position)).trans
    (Equiv.prodCongr
      (Equiv.arrowCongr (selectedEquiv position).symm (Equiv.refl (Fin 2))) (Equiv.refl _))

lemma placementCoordinates_selected {r n : ℕ} (position : Fin r ↪ Fin n)
    (x : ThermalDriftNative.PhysicalBasis n) (i : Fin r) :
    (placementCoordinates position x).1 i = x (position i) := rfl

lemma placementCoordinates_complement {r n : ℕ} (position : Fin r ↪ Fin n)
    (x : ThermalDriftNative.PhysicalBasis n) :
    (placementCoordinates position x).2 = (nativeLayout n).restrictComplementBasis
      (Finset.univ.map position) x := rfl

lemma placementCoordinates_symm_selected {r n : ℕ} (position : Fin r ↪ Fin n)
    (x : ThermalDriftNative.PhysicalBasis r × (PlacementComplement position).Index)
    (i : Fin r) : (placementCoordinates position).symm x (position i) = x.1 i := by
  exact congrArg (fun z => z.1 i) ((placementCoordinates position).apply_symm_apply x)

lemma placementCoordinates_symm_complement {r n : ℕ} (position : Fin r ↪ Fin n)
    (x : ThermalDriftNative.PhysicalBasis r × (PlacementComplement position).Index)
    (i : {v : Fin n // v ∈ (Finset.univ.map position)ᶜ}) :
    (placementCoordinates position).symm x i.val = x.2 i := by
  exact congrArg (fun z => z.2 i) ((placementCoordinates position).apply_symm_apply x)

/-- A Kraus matrix extracted from the actual ambient native word, after its
selected ancillas are read out. The unselected physical systems are retained. -/
def placedKraus {k n : ℕ} (position : Fin (k+1) ↪ Fin n) (θ : ℝ)
    (P : PauliString (k+1)) (j b : ThermalDriftAlgebra.Word k) :
    Matrix (ThermalDriftAlgebra.Word k × (PlacementComplement (triplePlacement position)).Index)
      (ThermalDriftAlgebra.Word k × (PlacementComplement (triplePlacement position)).Index) ℂ :=
  fun row column =>
    ThermalDriftNative.physicalMatrix (placedWord position (ThermalDriftNative.core k θ P))
      ((placementCoordinates (triplePlacement position)).symm
        ((ThermalDriftNative.circuitCoordinates k).symm
          (ThermalDriftAlgebra.decodeLabels (j,b), row.1), row.2))
      ((placementCoordinates (triplePlacement position)).symm
        ((ThermalDriftNative.circuitCoordinates k).symm ((0,0), column.1), column.2))

open scoped Kronecker in
lemma placedKraus_eq {k n : ℕ} (position : Fin (k+1) ↪ Fin n) (θ : ℝ)
    (P : PauliString (k+1)) (j b : ThermalDriftAlgebra.Word k) :
    placedKraus position θ P j b =
      ThermalDriftAlgebra.nativeKraus θ P j b ⊗ₖ
        (1 : Matrix (PlacementComplement (triplePlacement position)).Index
          (PlacementComplement (triplePlacement position)).Index ℂ) := by
  ext row column
  rw [placedKraus, placedWord_entry]
  change ThermalDriftNative.physicalMatrix (ThermalDriftNative.core k θ P)
      (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm
          ((ThermalDriftNative.circuitCoordinates k).symm
            (ThermalDriftAlgebra.decodeLabels (j,b), row.1), row.2))).1
      (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm
          ((ThermalDriftNative.circuitCoordinates k).symm ((0,0), column.1), column.2))).1 *
      (if (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm
          ((ThermalDriftNative.circuitCoordinates k).symm
            (ThermalDriftAlgebra.decodeLabels (j,b), row.1), row.2))).2 =
        (placementCoordinates (triplePlacement position)
        ((placementCoordinates (triplePlacement position)).symm
          ((ThermalDriftNative.circuitCoordinates k).symm ((0,0), column.1), column.2))).2
        then 1 else 0) = _
  simp only [Equiv.apply_symm_apply, Matrix.kronecker_apply, Matrix.one_apply]
  rfl

def castPauli {r s : ℕ} (h : r = s) (P : PauliString r) : PauliString s :=
  fun i => P (Fin.cast h.symm i)

lemma castPauli_op {r s : ℕ} (h : r = s) (P : PauliString r)
    (x y : Fin (2^r)) :
    (castPauli h P).op (Fin.cast (congrArg (2^·) h) x)
      (Fin.cast (congrArg (2^·) h) y) = P.op x y := by
  subst s
  rfl

def localIndex {n : ℕ} (P : PauliString n) (h : 0 < supportSize P) :
    Fin (supportSize P - 1 + 1) ↪ Fin n :=
  (finCongr (Nat.sub_add_cancel h)).toEmbedding.trans (activeWire P)

def localPauli {n : ℕ} (P : PauliString n) (h : 0 < supportSize P) :
    PauliString (supportSize P - 1 + 1) :=
  castPauli (Nat.sub_add_cancel h).symm (supportPauli P)

lemma localPauli_nonidentity {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (i : Fin (supportSize P - 1 + 1)) : localPauli P h i ≠ .i :=
  supportPauli_nonidentity P _

lemma localIndex_range {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (i : Fin n) : (∃ j, localIndex P h j = i) ↔ P i ≠ .i := by
  constructor
  · rintro ⟨j, rfl⟩
    exact (activeEquiv P _).property
  · intro hi
    let j := (activeEquiv P).symm ⟨i, hi⟩
    refine ⟨Fin.cast (Nat.sub_add_cancel h).symm j, ?_⟩
    simp [localIndex, activeWire, j]

lemma triplePlacement_mem_iff {r n : ℕ} (position : Fin r ↪ Fin n)
    (bank : Fin 3) (i : Fin n) :
    finProdFinEquiv (bank,i) ∈ Finset.univ.map (triplePlacement position) ↔
      ∃ j, position j = i := by
  constructor
  · intro hm
    obtain ⟨x, _, hx⟩ := Finset.mem_map.mp hm
    obtain ⟨⟨c,j⟩, rfl⟩ := finProdFinEquiv.surjective x
    rw [triplePlacement_apply] at hx
    exact ⟨j, congrArg Prod.snd (finProdFinEquiv.injective hx)⟩
  · rintro ⟨j, rfl⟩
    exact Finset.mem_map.mpr ⟨finProdFinEquiv (bank,j), Finset.mem_univ _,
      triplePlacement_apply position bank j⟩

lemma inactive_system_complement {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (i : Inactive P) :
    ThermalDriftNative.sWire i.val ∈
      (Finset.univ.map (triplePlacement (localIndex P h)))ᶜ := by
  apply Finset.mem_compl.mpr
  have hs : ThermalDriftNative.sWire i.val = finProdFinEquiv ((2 : Fin 3),i.val) := by
    apply Fin.ext
    simp [ThermalDriftNative.sWire, finProdFinEquiv]
    omega
  rw [hs, triplePlacement_mem_iff, localIndex_range]
  exact not_not.mpr i.property

def complementSystem {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (i : {v : Fin (3*n) // v ∈ (Finset.univ.map (triplePlacement (localIndex P h)))ᶜ})
    (hs : 2*n ≤ i.val.val) : Inactive P := by
  let s : Fin n := ⟨i.val.val - 2*n, by have := i.val.isLt; omega⟩
  refine ⟨s, ?_⟩
  by_contra hp
  have hw : i.val = finProdFinEquiv ((2 : Fin 3),s) := by
    apply Fin.ext
    dsimp [s, finProdFinEquiv]
    omega
  have hm : i.val ∈ Finset.univ.map (triplePlacement (localIndex P h)) := by
    rw [hw, triplePlacement_mem_iff, localIndex_range]
    exact hp
  exact (Finset.mem_compl.mp i.property) hm

/-- Insert zero in every unused ancilla wire, retaining the untouched system
coordinates as an arbitrary spectator. -/
def spectatorEmbedding {n : ℕ} (P : PauliString n) (h : 0 < supportSize P) :
    Spectator P ↪ (PlacementComplement (triplePlacement (localIndex P h))).Index where
  toFun s i := if hs : 2*n ≤ i.val.val then s (complementSystem P h i hs) else 0
  inj' := by
    intro s t heq
    funext i
    have hh := congrFun heq ⟨ThermalDriftNative.sWire i.val,
      inactive_system_complement P h i⟩
    have hs : 2*n ≤ (ThermalDriftNative.sWire i.val).val := by
      dsimp [ThermalDriftNative.sWire]
      omega
    simp only [dif_pos hs] at hh
    have hi : complementSystem P h ⟨ThermalDriftNative.sWire i.val,
        inactive_system_complement P h i⟩ hs = i := by
      apply Subtype.ext
      apply Fin.ext
      simp [complementSystem, ThermalDriftNative.sWire]
    simpa only [hi] using hh

def wordCoordinates {n : ℕ} (P : PauliString n) (h : 0 < supportSize P) :
    Fin (2^n) ≃ ThermalDriftAlgebra.Word (supportSize P-1) × Spectator P :=
  (systemCoordinates P).trans (Equiv.prodCongr
    ((finCongr (congrArg (2^·) (Nat.sub_add_cancel h).symm)).trans
      (ThermalDriftNative.binarySystemEquiv (supportSize P-1))) (Equiv.refl _))

lemma binaryDigits_cast {r s : ℕ} (h : r = s) (x : Fin (2^r)) (i : Fin s) :
    ThermalDriftNative.binaryDigits (Fin.cast (congrArg (2^·) h) x) i =
      ThermalDriftNative.binaryDigits x (Fin.cast h.symm i) := by
  subst s
  rfl

lemma wordCoordinates_system_bits {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (x : Fin (2^n)) (i : Fin (supportSize P-1+1)) :
    (ThermalDriftNative.wordCoordinates (supportSize P-1)).symm
      (wordCoordinates P h x).1 i =
      ThermalDriftNative.binaryDigits x (localIndex P h i) := by
  change (ThermalDriftNative.wordCoordinates (supportSize P-1)).symm
    (ThermalDriftNative.binarySystemEquiv (supportSize P-1)
      (Fin.cast (congrArg (2^·) (Nat.sub_add_cancel h).symm) (systemCoordinates P x).1)) i = _
  rw [ThermalDriftNative.binarySystemEquiv_digits,
    binaryDigits_cast (Nat.sub_add_cancel h).symm (systemCoordinates P x).1 i,
    systemCoordinates_active]
  rfl

lemma wordCoordinates_inactive {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (x : Fin (2^n)) (i : Inactive P) :
    (wordCoordinates P h x).2 i = ThermalDriftNative.binaryDigits x i := rfl

/-- The initialized ambient column used by the supported native Kraus
operators is exactly the original system input with both whole ancilla banks
zero, not an input supplied in an unrelated basis. -/
lemma support_input_coordinates {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (x : Fin (2^n)) :
    (placementCoordinates (triplePlacement (localIndex P h))).symm
      ((ThermalDriftNative.circuitCoordinates (supportSize P-1)).symm
        ((0,0), (wordCoordinates P h x).1),
       spectatorEmbedding P h (wordCoordinates P h x).2) =
      ThermalDriftNative.joinRegisters (fun _ : Fin n => 0) (fun _ => 0)
        (ThermalDriftNative.binaryDigits x) := by
  apply (placementCoordinates (triplePlacement (localIndex P h))).injective
  rw [Equiv.apply_symm_apply]
  apply Prod.ext
  · funext i
    obtain ⟨⟨bank,j⟩, rfl⟩ := finProdFinEquiv.surjective i
    change (ThermalDriftNative.circuitCoordinates (supportSize P-1)).symm
        ((0,0), (wordCoordinates P h x).1) (finProdFinEquiv (bank,j)) =
      ThermalDriftNative.joinRegisters (fun _ => 0) (fun _ => 0)
        (ThermalDriftNative.binaryDigits x)
        (triplePlacement (localIndex P h) (finProdFinEquiv (bank,j)))
    fin_cases bank <;> dsimp only
    · erw [← wire_a_product, triplePlacement_a,
        ThermalDriftNative.circuitCoordinates_symm_a, ThermalDriftNative.joinRegisters_a]
      simp [ThermalDriftNative.wordCoordinates]
      exact Fin.lastCases (by simp) (fun i => by simp) j
    · erw [← wire_b_product, triplePlacement_b,
        ThermalDriftNative.circuitCoordinates_symm_b, ThermalDriftNative.joinRegisters_b]
      simp [ThermalDriftNative.wordCoordinates]
      exact Fin.lastCases (by simp) (fun i => by simp) j
    · erw [← wire_s_product, triplePlacement_s,
        ThermalDriftNative.circuitCoordinates_symm_s, ThermalDriftNative.joinRegisters_s]
      exact wordCoordinates_system_bits P h x j
  · funext i
    change (if hs : 2*n ≤ i.val.val then
      (wordCoordinates P h x).2 (complementSystem P h i hs) else 0) =
      ThermalDriftNative.joinRegisters (fun _ => 0) (fun _ => 0)
        (ThermalDriftNative.binaryDigits x) i.val
    by_cases hs : 2*n ≤ i.val.val
    · rw [dif_pos hs, wordCoordinates_inactive]
      have hna : ¬i.val.val < n := by omega
      have hnb : ¬i.val.val < 2*n := by omega
      simp [ThermalDriftNative.joinRegisters, hna, hnb, complementSystem]
    · rw [dif_neg hs]
      have hnb : i.val.val < 2*n := by omega
      simp [ThermalDriftNative.joinRegisters, hnb]

/-- The output basis in the extracted native Kraus block retains the actual
ambient system label on every wire, including those outside the support. -/
lemma support_output_system {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (a b : ThermalDriftAlgebra.Word (supportSize P-1))
    (x : Fin (2^n)) (i : Fin n) :
    (placementCoordinates (triplePlacement (localIndex P h))).symm
      ((ThermalDriftNative.circuitCoordinates (supportSize P-1)).symm
        ((a,b), (wordCoordinates P h x).1),
       spectatorEmbedding P h (wordCoordinates P h x).2)
      (ThermalDriftNative.sWire i) = ThermalDriftNative.binaryDigits x i := by
  by_cases hi : P i ≠ .i
  · obtain ⟨j, rfl⟩ := (localIndex_range P h i).mpr hi
    rw [← triplePlacement_s, placementCoordinates_symm_selected]
    dsimp only
    erw [ThermalDriftNative.circuitCoordinates_symm_s]
    exact wordCoordinates_system_bits P h x j
  · let ii : Inactive P := ⟨i, not_not.mp hi⟩
    have hm := inactive_system_complement P h ii
    rw [placementCoordinates_symm_complement _ _
      ⟨ThermalDriftNative.sWire i, hm⟩]
    have hs : 2*n ≤ (ThermalDriftNative.sWire i).val := by
      dsimp [ThermalDriftNative.sWire]
      omega
    change (if hh : 2*n ≤ (ThermalDriftNative.sWire i).val then
      (wordCoordinates P h x).2 (complementSystem P h
        ⟨ThermalDriftNative.sWire i, hm⟩ hh) else 0) = _
    rw [dif_pos hs, wordCoordinates_inactive]
    congr 1
    apply Fin.ext
    simp [complementSystem, ThermalDriftNative.sWire]

lemma pauli_word_entry {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (x y : Fin (2^n)) :
    P.op x y = ThermalDriftNative.systemPauliMatrix (localPauli P h)
      (wordCoordinates P h x).1 (wordCoordinates P h y).1 *
      (if (wordCoordinates P h x).2 = (wordCoordinates P h y).2 then 1 else 0) := by
  rw [pauli_entry]
  change _ = ThermalDriftNative.systemPauliMatrix (localPauli P h)
    (ThermalDriftNative.binarySystemEquiv (supportSize P-1)
      (Fin.cast (congrArg (2^·) (Nat.sub_add_cancel h).symm) (systemCoordinates P x).1))
    (ThermalDriftNative.binarySystemEquiv (supportSize P-1)
      (Fin.cast (congrArg (2^·) (Nat.sub_add_cancel h).symm) (systemCoordinates P y).1)) *
      (if (systemCoordinates P x).2 = (systemCoordinates P y).2 then 1 else 0)
  rw [ThermalDriftNative.systemPauliMatrix_binary]
  rw [localPauli, castPauli_op]

/-- Actual native Kraus entries after initializing the dormant ancilla wires
to zero and retaining all unselected system coherences. -/
def supportNativeKraus {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (j b : ThermalDriftAlgebra.Word (supportSize P-1)) : Operator n :=
  fun row column =>
    ThermalDriftNative.physicalMatrix
      (placedWord (localIndex P h) (ThermalDriftNative.core (supportSize P-1)
        (ThermalDriftCircuit.rotationAngle τ) (localPauli P h)))
      ((placementCoordinates (triplePlacement (localIndex P h))).symm
        ((ThermalDriftNative.circuitCoordinates (supportSize P-1)).symm
          (ThermalDriftAlgebra.decodeLabels (j,b), (wordCoordinates P h row).1),
         spectatorEmbedding P h (wordCoordinates P h row).2))
      (ThermalDriftNative.joinRegisters (fun _ : Fin n => 0) (fun _ => 0)
        (ThermalDriftNative.binaryDigits column))

open scoped Kronecker in
lemma supportNativeKraus_eq {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (j b : ThermalDriftAlgebra.Word (supportSize P-1)) :
    supportNativeKraus P h τ j b =
      Matrix.reindex (wordCoordinates P h).symm (wordCoordinates P h).symm
        (ThermalDriftAlgebra.nativeKraus (ThermalDriftCircuit.rotationAngle τ)
          (localPauli P h) j b ⊗ₖ (1 : Matrix (Spectator P) (Spectator P) ℂ)) := by
  ext row column
  rw [supportNativeKraus, ← support_input_coordinates P h column]
  change placedKraus (localIndex P h) (ThermalDriftCircuit.rotationAngle τ)
      (localPauli P h) j b
      ((wordCoordinates P h row).1, spectatorEmbedding P h (wordCoordinates P h row).2)
      ((wordCoordinates P h column).1, spectatorEmbedding P h (wordCoordinates P h column).2) = _
  simp only [placedKraus_eq, Matrix.kronecker_apply,
    Matrix.one_apply, Function.Embedding.apply_eq_iff_eq,
    Matrix.reindex_apply, Matrix.submatrix_apply, Equiv.symm_symm]
  rfl

/-- Outcomes outside the initialized dormant-ancilla subspace have zero
amplitude. Restricting the recorded Kraus sum to that subspace loses no branch. -/
lemma placedKraus_outside_spectator {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (τ : ℝ)
    (j b row column : ThermalDriftAlgebra.Word (supportSize P-1))
    (s : Spectator P)
    (t : (PlacementComplement (triplePlacement (localIndex P h))).Index)
    (ht : t ∉ Set.range (spectatorEmbedding P h)) :
    placedKraus (localIndex P h) (ThermalDriftCircuit.rotationAngle τ)
      (localPauli P h) j b (row,t) (column,spectatorEmbedding P h s) = 0 := by
  rw [placedKraus_eq]
  have hne : t ≠ spectatorEmbedding P h s := by
    intro heq
    exact ht ⟨s, heq.symm⟩
  simp [Matrix.kronecker_apply, Matrix.one_apply, hne]

/-- The gate word of a real attempt on a nonempty support: core, followed
after measurement by the classically selected resets. Measurement is not a
gate event. Resetting immediately preserves zero in both whole ancilla banks
when the support changes between successful steps. -/
def supportAttempt {n : ℕ} (P : PauliString n) (h : 0 < supportSize P)
    (τ : ℝ) (a b : Fin n → Bool) : NativeCircuit (3*n) :=
  placedWord (localIndex P h)
    ((ThermalDriftNative.core (supportSize P-1)
      (ThermalDriftCircuit.rotationAngle τ) (localPauli P h)).seq
      (ThermalDriftNative.resetAncilla
        (fun i => a (localIndex P h i)) (fun i => b (localIndex P h i))))

lemma supportAttempt_gateCount_le {n : ℕ} (P : PauliString n)
    (h : 0 < supportSize P) (τ : ℝ) (a b : Fin n → Bool) :
    ThermalDriftNative.gateCount (supportAttempt P h τ a b) ≤ 21*n := by
  rw [supportAttempt, placedWord_gateCount]
  rw [ThermalDriftNative.gateCount_seq]
  have hc := ThermalDriftNative.core_gateCount (supportSize P-1)
    (ThermalDriftCircuit.rotationAngle τ) (localPauli P h)
  have hr := ThermalDriftNative.resetAncilla_gateCount
    (fun i => a (localIndex P h i)) (fun i => b (localIndex P h i))
  have hn := supportSize_le P
  omega

/-- The identity axis is a direct classical choice, and executes no quantum
attempt. Its computational identity word has zero events. -/
def actualAttempt {n : ℕ} (P : PauliString n) (τ : ℝ)
    (a b : Fin n → Bool) : NativeCircuit (3*n) :=
  if h : 0 < supportSize P then supportAttempt P h τ a b else ThermalDriftNative.idle (3*n)

lemma actualAttempt_gateCount_le {n : ℕ} (P : PauliString n) (τ : ℝ)
    (a b : Fin n → Bool) : ThermalDriftNative.gateCount (actualAttempt P τ a b) ≤ 21*n := by
  unfold actualAttempt
  split_ifs with h
  · exact supportAttempt_gateCount_le P h τ a b
  · simp

lemma supportSize_zero_iff {n : ℕ} (P : PauliString n) :
    supportSize P = 0 ↔ ∀ i, P i = .i := by
  rw [supportSize, Fintype.card_eq_zero_iff]
  constructor
  · intro h i
    by_contra hi
    exact h.false ⟨i, hi⟩
  · intro h
    exact ⟨fun i => i.property (h i)⟩

lemma actualAttempt_identity_gateCount {n : ℕ} (P : PauliString n)
    (hI : ∀ i, P i = .i) (τ : ℝ) (a b : Fin n → Bool) :
    ThermalDriftNative.gateCount (actualAttempt P τ a b) = 0 := by
  simp [actualAttempt, (supportSize_zero_iff P).mpr hI]

end STS.OriginalImplementation
