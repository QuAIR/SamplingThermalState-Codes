-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
import all QuantumAlg.Core.Base.UnitaryCircuit
import all QuantumAlg.Components.Gates.Operator
import all QuantumAlg.Primitives.Trotter.Native
public import Mathlib.LinearAlgebra.Matrix.Kronecker
public import Mathlib.Tactic

/-! Reset semantics for the original circuit's actual conditional X words. -/

public noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

namespace STS.ThermalDriftNative

lemma run_reset_map {m : ℕ} {ι : Type*} (indices : List ι)
    (place : ι → Fin m) (bits : ι → Bool) :
    physicalMatrix (run (indices.map fun i => resetBit (bits i) (place i))) =
      physicalMatrix (singleList ((indices.filter bits).map fun i => (place i, Gate.XOp))) := by
  induction indices with
  | nil => rfl
  | cons i indices ih =>
      cases hb : bits i
      · simpa [List.filter_cons, hb, resetBit, run, physicalMatrix_seq,
          physicalMatrix, idle, singleList] using ih
      · simpa only [List.map_cons, List.filter_cons_of_pos hb, resetBit, hb, if_true,
          run, singleList, List.map_map, Function.comp_def, physicalMatrix_seq] using
          congrArg (fun A => A * physicalMatrix (singleAt Gate.XOp (place i))) ih

@[expose] def activeWires {m n : ℕ} (place : Fin m → Fin n) (bits : Fin m → Bool) : List (Fin n) :=
  ((List.finRange m).filter bits).map place

lemma activeWires_nodup {m n : ℕ} (place : Fin m → Fin n) (hplace : Function.Injective place)
    (bits : Fin m → Bool) : (activeWires place bits).Nodup :=
  ((List.nodup_finRange m).filter bits).map hplace

lemma mem_activeWires {m n : ℕ} (place : Fin m → Fin n) (bits : Fin m → Bool) (wire : Fin n) :
    wire ∈ activeWires place bits ↔ ∃ i, bits i = true ∧ place i = wire := by
  simp [activeWires]

lemma mem_activeWires_place {m n : ℕ} (place : Fin m → Fin n)
    (hplace : Function.Injective place) (bits : Fin m → Bool) (i : Fin m) :
    place i ∈ activeWires place bits ↔ bits i = true := by
  rw [mem_activeWires]
  simp only [hplace.eq_iff, exists_eq_right]

lemma resetBank_physicalMatrix {m n : ℕ} (place : Fin m → Fin n)
    (hplace : Function.Injective place) (bits : Fin m → Bool) :
    physicalMatrix (run (List.ofFn fun i => resetBit (bits i) (place i))) =
      productMatrix (fun wire => if wire ∈ activeWires place bits then
        (Gate.XOp : HilbertOperator (Qubits 1)) else 1) := by
  rw [List.ofFn_eq_map, run_reset_map]
  simpa only [activeWires, List.map_map, Function.comp_def] using
    singleList_nodup_physicalMatrix (activeWires place bits)
      (activeWires_nodup place hplace bits) Gate.XOp

@[expose] def boolValue (b : Bool) : Fin 2 := if b then 1 else 0

lemma reset_local_column (b : Bool) (a : Fin 2) :
    ((if b then (Gate.XOp : HilbertOperator (Qubits 1)) else 1) : Matrix (Fin 2) (Fin 2) ℂ)
      a (boolValue b) = if a = 0 then 1 else 0 := by
  cases b <;> fin_cases a <;>
    simp [boolValue, Gate.XOp, UnitaryOperator.ofPerm, Equiv.Perm.permMatrix, Matrix.one_apply]

lemma resetAncilla_product {n : ℕ} (a b : Fin n → Bool) :
    physicalMatrix (resetAncilla a b) = productMatrix (fun wire =>
      (if wire ∈ activeWires bWire b then (Gate.XOp : HilbertOperator (Qubits 1)) else 1) *
      (if wire ∈ activeWires aWire a then (Gate.XOp : HilbertOperator (Qubits 1)) else 1)) := by
  have ha : Function.Injective (aWire (n := n)) := fun _ _ h => (aWire_eq_iff _ _).mp h
  have hb : Function.Injective (bWire (n := n)) := fun _ _ h => (bWire_eq_iff _ _).mp h
  rw [resetAncilla, physicalMatrix_seq, resetBank_physicalMatrix _ ha,
    resetBank_physicalMatrix _ hb, ← productMatrix_mul]

lemma resetAncilla_column {n : ℕ} (a b : Fin n → Bool)
    (row : PhysicalBasis (3*n)) (s : PhysicalBasis n) :
    physicalMatrix (resetAncilla a b) row
        (joinRegisters (fun i => boolValue (a i)) (fun i => boolValue (b i)) s) =
      if row = joinRegisters (fun _ => 0) (fun _ => 0) s then 1 else 0 := by
  rw [resetAncilla_product]
  unfold productMatrix
  have ha : Function.Injective (aWire (n := n)) := fun _ _ h => (aWire_eq_iff _ _).mp h
  have hb : Function.Injective (bWire (n := n)) := fun _ _ h => (bWire_eq_iff _ _).mp h
  have hlocal (wire : Fin (3*n)) :
      ((if wire ∈ activeWires bWire b then (Gate.XOp : HilbertOperator (Qubits 1)) else 1) *
        (if wire ∈ activeWires aWire a then (Gate.XOp : HilbertOperator (Qubits 1)) else 1))
          (row wire) (joinRegisters (fun i => boolValue (a i)) (fun i => boolValue (b i)) s wire) =
        if row wire = joinRegisters (fun _ => 0) (fun _ => 0) s wire then 1 else 0 := by
    by_cases hA : wire.val < n
    · let i : Fin n := ⟨wire.val, hA⟩
      have hw : wire = aWire i := by apply Fin.ext; rfl
      rw [hw]
      have hnB : aWire i ∉ activeWires bWire b := by
        simp [mem_activeWires, fun j => (a_ne_b i j).symm]
      simp only [if_neg hnB, Matrix.one_mul, mem_activeWires_place _ ha,
        joinRegisters_a]
      exact reset_local_column (a i) (row (aWire i))
    · by_cases hB : wire.val < 2*n
      · let i : Fin n := ⟨wire.val - n, by omega⟩
        have hw : wire = bWire i := by apply Fin.ext; dsimp [bWire, i]; omega
        rw [hw]
        have hnA : bWire i ∉ activeWires aWire a := by
          simp [mem_activeWires, fun j => a_ne_b j i]
        simp only [if_neg hnA, Matrix.mul_one, mem_activeWires_place _ hb,
          joinRegisters_b]
        exact reset_local_column (b i) (row (bWire i))
      · let i : Fin n := ⟨wire.val - 2*n, by omega⟩
        have hw : wire = sWire i := by apply Fin.ext; dsimp [sWire, i]; omega
        rw [hw]
        have hnA : sWire i ∉ activeWires aWire a := by
          simp [mem_activeWires, fun j => a_ne_s j i]
        have hnB : sWire i ∉ activeWires bWire b := by
          simp [mem_activeWires, fun j => b_ne_s j i]
        simp [hnA, hnB, joinRegisters_s, Matrix.one_apply]
  simp only [hlocal, Finset.prod_boole, Finset.mem_univ, forall_true_left]
  simp only [show (∀ i, row i = joinRegisters (fun _ => 0) (fun _ => 0) s i) ↔
      row = joinRegisters (fun _ => 0) (fun _ => 0) s from funext_iff.symm]

/-- Retain the two measured basis registers alongside the conditional system. -/
@[expose] def ancillaEmbedding {n : ℕ} (a b : PhysicalBasis n) :
    Matrix (PhysicalBasis (3*n)) (PhysicalBasis n) ℂ :=
  fun row s => if row = joinRegisters a b s then 1 else 0

lemma resetAncilla_embedding {n : ℕ} (a b : Fin n → Bool) :
    physicalMatrix (resetAncilla a b) *
        ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) =
      ancillaEmbedding (fun _ : Fin n => 0) (fun _ => 0) := by
  ext row s
  simp only [Matrix.mul_apply, ancillaEmbedding, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, if_true]
  exact resetAncilla_column a b row s

/-- The actual reset word preserves every subnormalized conditional system
matrix while returning both ancilla banks to the zero basis state. -/
lemma resetAncilla_postMeasurement {n : ℕ} (a b : Fin n → Bool)
    (ρ : Matrix (PhysicalBasis n) (PhysicalBasis n) ℂ) :
    physicalMatrix (resetAncilla a b) *
      (ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) * ρ *
        (ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i))).conjTranspose) *
      (physicalMatrix (resetAncilla a b)).conjTranspose =
    ancillaEmbedding (fun _ : Fin n => 0) (fun _ => 0) * ρ *
      (ancillaEmbedding (fun _ : Fin n => 0) (fun _ => 0)).conjTranspose := by
  have h := resetAncilla_embedding a b
  calc
    _ = (physicalMatrix (resetAncilla a b) *
        ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i))) * ρ *
      (physicalMatrix (resetAncilla a b) *
        ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i))).conjTranspose := by
      simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    _ = _ := by rw [h]

open scoped Kronecker

lemma resetAncilla_postMeasurement_with_spectator {n : ℕ} (a b : Fin n → Bool)
    {R : Type*} [Fintype R] [DecidableEq R]
    (ρ : Matrix (PhysicalBasis n × R) (PhysicalBasis n × R) ℂ) :
    (physicalMatrix (resetAncilla a b) ⊗ₖ (1 : Matrix R R ℂ)) *
      ((ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) ⊗ₖ
        (1 : Matrix R R ℂ)) * ρ *
        (ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) ⊗ₖ
          (1 : Matrix R R ℂ)).conjTranspose) *
      (physicalMatrix (resetAncilla a b) ⊗ₖ (1 : Matrix R R ℂ)).conjTranspose =
    (ancillaEmbedding (fun _ : Fin n => 0) (fun _ => 0) ⊗ₖ (1 : Matrix R R ℂ)) * ρ *
      (ancillaEmbedding (fun _ : Fin n => 0) (fun _ => 0) ⊗ₖ (1 : Matrix R R ℂ)).conjTranspose := by
  have h : (physicalMatrix (resetAncilla a b) ⊗ₖ (1 : Matrix R R ℂ)) *
      (ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) ⊗ₖ
        (1 : Matrix R R ℂ)) =
      ancillaEmbedding (fun _ : Fin n => 0) (fun _ => 0) ⊗ₖ (1 : Matrix R R ℂ) := by
    rw [← Matrix.mul_kronecker_mul, resetAncilla_embedding, Matrix.one_mul]
  calc
    _ = ((physicalMatrix (resetAncilla a b) ⊗ₖ (1 : Matrix R R ℂ)) *
        (ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) ⊗ₖ
          (1 : Matrix R R ℂ))) * ρ *
        ((physicalMatrix (resetAncilla a b) ⊗ₖ (1 : Matrix R R ℂ)) *
        (ancillaEmbedding (fun i => boolValue (a i)) (fun i => boolValue (b i)) ⊗ₖ
          (1 : Matrix R R ℂ))).conjTranspose := by
      simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    _ = _ := by rw [h]

end STS.ThermalDriftNative
