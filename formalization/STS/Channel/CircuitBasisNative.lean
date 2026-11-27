-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitCnotBanks
import all STS.Channel.CircuitPreparation
import all STS.Channel.CircuitCoordinates
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
public import QuantumAlg.Primitives.Trotter.PauliRotation.Basis
import all QuantumAlg.Primitives.Trotter.PauliRotation.Basis
import all QuantumAlg.Primitives.Trotter.Native
import all QuantumAlg.Core.Base.Layout.Signature
import all QuantumAlg.Core.Base.Layout.Quantum
import all QuantumAlg.Core.Base.Register
import all QuantumAlg.Components.Gates.Operator
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter
open scoped BigOperators

namespace STS.ThermalDriftNative

@[expose] def basisOutput (a : PauliLetter) : UnitaryOperator (Qubits 1) :=
  match a with
  | .i | .z => 1
  | .x => Gate.HOp
  | .y => Gate.SOp * Gate.HOp

lemma basisOutput_conjugates (a : PauliLetter) (ha : a ≠ .i) :
    (basisOutput a : HilbertOperator (Qubits 1)) * PauliLetter.z.op *
      (basisOutput a : HilbertOperator (Qubits 1)).conjTranspose = a.op := by
  have hin := inv_eq_of_mul_eq_one_right (PauliRotation.basis_inverse a)
  have hc := PauliRotation.basis_conjugates a
  rw [if_neg ha, ← hin] at hc
  have hout : basisOutput a = (PauliRotation.basisOut a).binaryOperator := by
    cases a <;> simp [basisOutput, PauliRotation.basisOut, PauliRotation.idle]
  rw [hout]
  simpa only [Matrix.UnitaryGroup.mul_val, Matrix.UnitaryGroup.inv_val,
    Matrix.star_eq_conjTranspose] using
    congrArg (fun U : UnitaryOperator (Qubits 1) => (U : HilbertOperator (Qubits 1))) hc

lemma basisOutAt_physicalMatrix {n : ℕ} (a : PauliLetter) (wire : Fin n) :
    physicalMatrix (basisOutAt a wire) = productMatrix
      (Function.update (fun _ => (1 : Matrix (Fin 2) (Fin 2) ℂ)) wire
        (basisOutput a : HilbertOperator (Qubits 1))) := by
  cases a with
  | i =>
    simp [basisOutAt, basisOutput, PauliRotation.basisOut, PauliRotation.idle,
      physicalMatrix, idle, productMatrix_one]
    rfl
  | z =>
    simp [basisOutAt, basisOutput, PauliRotation.basisOut, PauliRotation.idle,
      physicalMatrix, idle, productMatrix_one]
    rfl
  | x =>
    simpa [basisOutAt, basisOutput, PauliRotation.basisOut] using
      singleAt_eq_productMatrix Gate.HOp wire
  | y =>
    rw [basisOutAt, physicalMatrix_seq, singleAt_eq_productMatrix,
      singleAt_eq_productMatrix, ← productMatrix_mul]
    congr 1
    funext i
    by_cases hi : i = wire
    · subst i
      simp [basisOutput, PauliRotation.basisOut]
    · simp [Function.update_of_ne hi]

def basisList {n : ℕ} (P : PauliString n) (indices : List (Fin n)) : NativeCircuit (3*n) :=
  run (indices.map fun i => basisOutAt (P i) (sWire i))

def basisLocalMatrices {n : ℕ} (P : PauliString n) : List (Fin n) →
    Fin (3*n) → Matrix (Fin 2) (Fin 2) ℂ
  | [] => fun _ => 1
  | i :: rest => fun wire => basisLocalMatrices P rest wire *
      Function.update (fun _ => (1 : Matrix (Fin 2) (Fin 2) ℂ)) (sWire i)
        (basisOutput (P i) : HilbertOperator (Qubits 1)) wire

lemma basisList_physicalMatrix {n : ℕ} (P : PauliString n) (indices : List (Fin n)) :
    physicalMatrix (basisList P indices) = productMatrix (basisLocalMatrices P indices) := by
  induction indices with
  | nil =>
    simp [basisList, run, physicalMatrix, idle, basisLocalMatrices, productMatrix_one]
    rfl
  | cons i rest ih =>
    change physicalMatrix ((basisOutAt (P i) (sWire i)).seq (basisList P rest)) = _
    rw [physicalMatrix_seq, ih, basisOutAt_physicalMatrix, ← productMatrix_mul]
    rfl

lemma basisLocalMatrices_a {n : ℕ} (P : PauliString n) (indices : List (Fin n)) (i : Fin n) :
    basisLocalMatrices P indices (aWire i) = 1 := by
  induction indices with
  | nil => rfl
  | cons j rest ih => simp [basisLocalMatrices, a_ne_s i j, ih]

lemma basisLocalMatrices_b {n : ℕ} (P : PauliString n) (indices : List (Fin n)) (i : Fin n) :
    basisLocalMatrices P indices (bWire i) = 1 := by
  induction indices with
  | nil => rfl
  | cons j rest ih => simp [basisLocalMatrices, b_ne_s i j, ih]

lemma basisLocalMatrices_s {n : ℕ} (P : PauliString n) (indices : List (Fin n))
    (hn : indices.Nodup) (i : Fin n) :
    basisLocalMatrices P indices (sWire i) =
      if i ∈ indices then (basisOutput (P i) : HilbertOperator (Qubits 1)) else 1 := by
  induction indices with
  | nil => simp [basisLocalMatrices]
  | cons j rest ih =>
    have hn' := List.nodup_cons.mp hn
    simp only [basisLocalMatrices, ih hn'.2]
    by_cases hi : i = j
    · subst i
      simp [hn'.1]
    · simp [sWire_eq_iff, hi]

@[expose] def systemBasisMatrix {k : ℕ} (P : PauliString (k+1)) :
    Matrix (PhysicalWord k) (PhysicalWord k) ℂ :=
  Matrix.reindex (wordCoordinates k) (wordCoordinates k)
    (productMatrix (fun i => (basisOutput (P i) : HilbertOperator (Qubits 1))))

@[expose] def systemPauliMatrix {k : ℕ} (P : PauliString (k+1)) :
    Matrix (PhysicalWord k) (PhysicalWord k) ℂ :=
  Matrix.reindex (wordCoordinates k) (wordCoordinates k)
    (productMatrix (fun i => ((P i).op : HilbertOperator (Qubits 1))))

lemma systemPauliMatrix_apply {k : ℕ} (P : PauliString (k+1)) (row column : PhysicalWord k) :
    systemPauliMatrix P row column =
      ∏ i : Fin (k+1), (P i).op ((wordCoordinates k).symm row i)
        ((wordCoordinates k).symm column i) := by
  simp [systemPauliMatrix, productMatrix, Matrix.reindex_apply]

lemma basisLayer_coordinateMatrix {k : ℕ} (P : PauliString (k+1))
    (row column : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) :
    coordinateMatrix (basisLayer P) row column =
      if row.1 = column.1 then systemBasisMatrix P row.2 column.2 else 0 := by
  have hword : basisLayer P = basisList P (List.ofFn fun i : Fin (k+1) => i) := by
    simp [basisLayer, basisList, List.map_ofFn, Function.comp_def]
  rw [hword]
  change physicalMatrix (basisList P _) ((circuitCoordinates k).symm row)
    ((circuitCoordinates k).symm column) = _
  rw [basisList_physicalMatrix]
  unfold productMatrix
  rw [prod_wires]
  simp only [basisLocalMatrices_a, basisLocalMatrices_b,
    basisLocalMatrices_s _ (List.ofFn fun i : Fin (k+1) => i)
      (List.nodup_ofFn.mpr (by intro i j h; exact h)),
    List.mem_ofFn, exists_eq, if_true, circuitCoordinates_symm_a,
    circuitCoordinates_symm_b, circuitCoordinates_symm_s,
    Matrix.one_apply, Fintype.prod_boole]
  have he (a b : PhysicalWord k) :
      (∀ i, (wordCoordinates k).symm a i = (wordCoordinates k).symm b i) ↔ a = b := by
    constructor
    · intro h
      exact (wordCoordinates k).symm.injective (funext h)
    · rintro rfl
      intro i
      rfl
  simp only [he]
  change (if row.1.1 = column.1.1 then (1 : ℂ) else 0) *
    (if row.1.2 = column.1.2 then (1 : ℂ) else 0) * systemBasisMatrix P row.2 column.2 = _
  by_cases ha : row.1.1 = column.1.1 <;> by_cases hb : row.1.2 = column.1.2 <;>
    simp [ha, hb, Prod.ext_iff]

lemma productMatrix_conjTranspose {n : ℕ} (operators : Fin n → Matrix (Fin 2) (Fin 2) ℂ) :
    (productMatrix operators).conjTranspose =
      productMatrix (fun i => (operators i).conjTranspose) := by
  ext row column
  simp [productMatrix, Matrix.conjTranspose_apply, star_prod]

lemma reindex_word_mul {k : ℕ} (A B : Matrix (PhysicalBasis (k+1)) (PhysicalBasis (k+1)) ℂ) :
    Matrix.reindex (wordCoordinates k) (wordCoordinates k) A *
      Matrix.reindex (wordCoordinates k) (wordCoordinates k) B =
        Matrix.reindex (wordCoordinates k) (wordCoordinates k) (A*B) := by
  exact ((Matrix.reindexRingEquiv ℂ (wordCoordinates k)).map_mul A B).symm

lemma systemBasisMatrix_mul_conjTranspose {k : ℕ} (P : PauliString (k+1)) :
    systemBasisMatrix P * (systemBasisMatrix P).conjTranspose = 1 := by
  simp only [systemBasisMatrix, Matrix.conjTranspose_reindex, productMatrix_conjTranspose]
  rw [reindex_word_mul, ← productMatrix_mul]
  have h (i : Fin (k+1)) :
      (basisOutput (P i) : HilbertOperator (Qubits 1)) *
        (basisOutput (P i) : HilbertOperator (Qubits 1)).conjTranspose = 1 :=
    (basisOutput (P i)).property.2
  simp only [h, productMatrix_one]
  exact (Matrix.reindexRingEquiv ℂ (wordCoordinates k)).map_one

lemma systemBasisMatrix_conjTranspose_mul {k : ℕ} (P : PauliString (k+1)) :
    (systemBasisMatrix P).conjTranspose * systemBasisMatrix P = 1 := by
  simp only [systemBasisMatrix, Matrix.conjTranspose_reindex, productMatrix_conjTranspose]
  rw [reindex_word_mul, ← productMatrix_mul]
  have h (i : Fin (k+1)) :
      (basisOutput (P i) : HilbertOperator (Qubits 1)).conjTranspose *
        (basisOutput (P i) : HilbertOperator (Qubits 1)) = 1 :=
    (basisOutput (P i)).property.1
  simp only [h, productMatrix_one]
  exact (Matrix.reindexRingEquiv ℂ (wordCoordinates k)).map_one

lemma systemBasisMatrix_conjugates {k : ℕ} (P : PauliString (k+1)) (hP : ∀ i, P i ≠ .i) :
    systemBasisMatrix P * systemPauliMatrix (fun _ => .z) * (systemBasisMatrix P).conjTranspose =
      systemPauliMatrix P := by
  simp only [systemBasisMatrix, systemPauliMatrix, Matrix.conjTranspose_reindex,
    productMatrix_conjTranspose]
  rw [reindex_word_mul, reindex_word_mul,
    ← productMatrix_mul, ← productMatrix_mul]
  congr 1
  congr 1
  funext i
  exact basisOutput_conjugates (P i) (hP i)

lemma core_coordinateFactorization (k : ℕ) (θ : ℝ) (P : PauliString (k+1)) :
    coordinateMatrix (core k θ P) =
      coordinateMatrix (basisLayer P) *
        coordinateMatrix ((preparation k θ).seq
          ((swapBank k).seq ((preparation k θ).inverse.seq (decoder k)))) *
        (coordinateMatrix (basisLayer P)).conjTranspose := by
  simp only [core, coordinateMatrix_seq, coordinateMatrix_inverse, Matrix.mul_assoc]

lemma coordinateMatrix_conjTranspose_mul {k : ℕ} (body : NativeCircuit (3*(k+1))) :
    (coordinateMatrix body).conjTranspose * coordinateMatrix body = 1 := by
  have h : (physicalMatrix body).conjTranspose * physicalMatrix body = 1 := by
    have hraw := Matrix.UnitaryGroup.star_mul_self (body.matrix OracleModel.emptyInterpretation)
    rw [Matrix.star_eq_conjTranspose] at hraw
    change (physicalMatrix body).conjTranspose * physicalMatrix body = 1 at hraw
    exact hraw
  have hh := congrArg (Matrix.reindexRingEquiv ℂ (circuitCoordinates k)) h
  simpa only [map_mul, map_one, Matrix.coe_reindexRingEquiv, coordinateMatrix,
    Matrix.conjTranspose_reindex] using hh

end STS.ThermalDriftNative
