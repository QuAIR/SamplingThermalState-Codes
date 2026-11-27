-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitLayout
import all STS.Channel.CircuitLayout
import all STS.Channel.CircuitNative
import all QuantumAlg.Primitives.Trotter.Native
import all QuantumAlg.Core.Base.UnitaryCircuit.Adjoint
import all QuantumAlg.Components.GateModel.Algorithm.Adjoint
public import Mathlib.LinearAlgebra.Matrix.Reindex
public import Mathlib.Tactic

public noncomputable section

open QuantumAlg QuantumAlg.Trotter

namespace STS.ThermalDriftNative

abbrev PhysicalWord (k : ℕ) := PhysicalBasis k × Fin 2

@[expose] def wordCoordinates (k : ℕ) : PhysicalBasis (k + 1) ≃ PhysicalWord k where
  toFun bits := (fun i => bits i.castSucc, bits (Fin.last k))
  invFun word := Fin.lastCases word.2 word.1
  left_inv bits := by
    funext i
    refine Fin.lastCases ?_ (fun j => ?_) i <;> simp
  right_inv word := by
    apply Prod.ext
    · funext i
      simp
    · simp

@[simp] lemma wordCoordinates_symm_castSucc {k : ℕ} (word : PhysicalWord k) (i : Fin k) :
    (wordCoordinates k).symm word i.castSucc = word.1 i := by
  simp [wordCoordinates]

@[simp] lemma wordCoordinates_symm_last {k : ℕ} (word : PhysicalWord k) :
    (wordCoordinates k).symm word (Fin.last k) = word.2 := by
  simp [wordCoordinates]

@[expose] def joinRegisters {n : ℕ}
    (a b s : PhysicalBasis n) (i : Fin (3 * n)) : Fin 2 :=
  if ha : i.val < n then a ⟨i, ha⟩
  else if hb : i.val < 2*n then b ⟨i.val - n, by omega⟩
  else s ⟨i.val - 2*n, by omega⟩

@[simp] lemma joinRegisters_a {n : ℕ} (a b s : PhysicalBasis n) (i : Fin n) :
    joinRegisters a b s (aWire i) = a i := by
  simp [joinRegisters, aWire]

@[simp] lemma joinRegisters_b {n : ℕ} (a b s : PhysicalBasis n) (i : Fin n) :
    joinRegisters a b s (bWire i) = b i := by
  have h₁ : ¬ n + i.val < n := by omega
  have h₂ : n + i.val < 2*n := by omega
  simp [joinRegisters, bWire, h₁, h₂]

@[simp] lemma joinRegisters_s {n : ℕ} (a b s : PhysicalBasis n) (i : Fin n) :
    joinRegisters a b s (sWire i) = s i := by
  have h₁ : ¬ 2*n + i.val < n := by omega
  have h₂ : ¬ 2*n + i.val < 2*n := by omega
  simp [joinRegisters, sWire, h₁, h₂]

lemma joinRegisters_reads {n : ℕ} (bits : PhysicalBasis (3*n)) :
    joinRegisters (fun i => bits (aWire i)) (fun i => bits (bWire i))
      (fun i => bits (sWire i)) = bits := by
  funext i
  unfold joinRegisters
  split_ifs <;> apply congrArg bits <;> apply Fin.ext <;> dsimp [aWire, bWire, sWire] <;> omega

@[expose] def registerCoordinates (n : ℕ) : PhysicalBasis (3*n) ≃
    (PhysicalBasis n × PhysicalBasis n) × PhysicalBasis n where
  toFun bits := ((fun i => bits (aWire i), fun i => bits (bWire i)), fun i => bits (sWire i))
  invFun registers := joinRegisters registers.1.1 registers.1.2 registers.2
  left_inv := joinRegisters_reads
  right_inv registers := by
    apply Prod.ext
    · apply Prod.ext <;> funext i <;> simp
    · funext i
      simp

@[expose] def circuitCoordinates (k : ℕ) : PhysicalBasis (3*(k+1)) ≃
    (PhysicalWord k × PhysicalWord k) × PhysicalWord k :=
  (registerCoordinates (k+1)).trans
    (Equiv.prodCongr (Equiv.prodCongr (wordCoordinates k) (wordCoordinates k)) (wordCoordinates k))

def coordinateMatrix {k : ℕ} (body : NativeCircuit (3*(k+1))) :
    Matrix ((PhysicalWord k × PhysicalWord k) × PhysicalWord k)
      ((PhysicalWord k × PhysicalWord k) × PhysicalWord k) ℂ :=
  Matrix.reindex (circuitCoordinates k) (circuitCoordinates k) (physicalMatrix body)

lemma coordinateMatrix_seq {k : ℕ} (first second : NativeCircuit (3*(k+1))) :
    coordinateMatrix (first.seq second) = coordinateMatrix second * coordinateMatrix first := by
  rw [coordinateMatrix, physicalMatrix_seq]
  exact (Matrix.reindexRingEquiv ℂ (circuitCoordinates k)).map_mul _ _

lemma physicalMatrix_inverse {n : ℕ} (body : NativeCircuit n) :
    physicalMatrix body.inverse = (physicalMatrix body).conjTranspose := by
  have h := UnitaryCircuit.dagger_matrix body (AlgorithmGate.oracleFreeAdjoints .empty)
    OracleModel.emptyInterpretation
  have he : (AlgorithmGate.oracleFreeAdjoints .empty).interpretation
      OracleModel.emptyInterpretation = OracleModel.emptyInterpretation := Subsingleton.elim _ _
  rw [he] at h
  exact congrArg (fun U : UnitaryOperator (nativeLayout n).register =>
    (U : HilbertOperator (nativeLayout n).register)) h

lemma coordinateMatrix_inverse {k : ℕ} (body : NativeCircuit (3*(k+1))) :
    coordinateMatrix body.inverse = (coordinateMatrix body).conjTranspose := by
  simp only [coordinateMatrix, physicalMatrix_inverse, Matrix.conjTranspose_reindex]

@[simp] lemma circuitCoordinates_symm_a {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) (i : Fin (k+1)) :
    (circuitCoordinates k).symm registers (aWire i) =
      (wordCoordinates k).symm registers.1.1 i := by
  simp [circuitCoordinates, registerCoordinates]

@[simp] lemma circuitCoordinates_symm_b {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) (i : Fin (k+1)) :
    (circuitCoordinates k).symm registers (bWire i) =
      (wordCoordinates k).symm registers.1.2 i := by
  simp [circuitCoordinates, registerCoordinates]

@[simp] lemma circuitCoordinates_symm_s {k : ℕ}
    (registers : (PhysicalWord k × PhysicalWord k) × PhysicalWord k) (i : Fin (k+1)) :
    (circuitCoordinates k).symm registers (sWire i) =
      (wordCoordinates k).symm registers.2 i := by
  simp [circuitCoordinates, registerCoordinates]

end STS.ThermalDriftNative
