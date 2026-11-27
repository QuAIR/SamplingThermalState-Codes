-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitMeasurement
import Mathlib.Analysis.Matrix.PosDef

/-! The measured Kraus sums are obtained by initializing AB, executing the
literal native core, and taking the diagonal-projector partial trace. -/

noncomputable section

open QuantumAlg
open scoped BigOperators ComplexOrder

set_option backward.isDefEq.respectTransparency false

namespace STS.ThermalDriftAlgebra

def nativeCoreMatrix {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) :
    Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ :=
  ThermalDriftNative.coordinateMatrix
    (ThermalDriftNative.core k (ThermalDriftCircuit.rotationAngle τ) P)

lemma nativeCoreMatrix_conjTranspose_mul {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) :
    (nativeCoreMatrix τ P).conjTranspose * nativeCoreMatrix τ P = 1 := by
  exact ThermalDriftNative.coordinateMatrix_conjTranspose_mul
    (ThermalDriftNative.core k (ThermalDriftCircuit.rotationAngle τ) P)

def nativeCoherentColumn {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) :
    Matrix ((Word k × Word k) × Word k) (Word k) ℂ :=
  fun row column => nativeCoreMatrix τ P row ((0,0),column)

/-- Append |00><00| on AB and run the actual U/SWAP/U-adjoint/V/T circuit. -/
def nativeChannel {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (ρ : Matrix (Word k) (Word k) ℂ) :
    Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ :=
  nativeCoherentColumn τ P * ρ * (nativeCoherentColumn τ P).conjTranspose

lemma nativeCoherentColumn_isometry {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) :
    (nativeCoherentColumn τ P).conjTranspose * nativeCoherentColumn τ P = 1 := by
  have h := nativeCoreMatrix_conjTranspose_mul τ P
  ext i j
  have hh := congrArg (fun M :
      Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ =>
        M ((0,0),i) ((0,0),j)) h
  simpa only [nativeCoherentColumn, Matrix.mul_apply, Matrix.conjTranspose_apply,
    Matrix.one_apply, Prod.mk.injEq, true_and] using hh

lemma nativeChannel_posSemidef {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k) (Word k) ℂ) (hρ : ρ.PosSemidef) : (nativeChannel τ P ρ).PosSemidef :=
  hρ.mul_mul_conjTranspose_same _

lemma nativeChannel_trace {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k) (Word k) ℂ) : (nativeChannel τ P ρ).trace = ρ.trace := by
  rw [nativeChannel, Matrix.trace_mul_comm, ← Matrix.mul_assoc,
    nativeCoherentColumn_isometry, Matrix.one_mul]

/-- Partial trace after a diagonal ancilla projector. For the three computed
PVM projectors this is exactly the usual unnormalized measured output. -/
def diagonalProjectorTrace {k : ℕ} («Π» : Matrix (Word k × Word k) (Word k × Word k) ℂ)
    (ρ : Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ) :
    Matrix (Word k) (Word k) ℂ :=
  ∑ ab : Word k × Word k, «Π» ab ab • (fun i j => ρ (ab,i) (ab,j))

lemma nativeChannel_block {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k) (Word k) ℂ) (j b : Word k) :
    (fun i l => nativeChannel τ P ρ (decodeLabels (j,b),i) (decodeLabels (j,b),l)) =
      sandwich (nativeKraus (ThermalDriftCircuit.rotationAngle τ) P j b) ρ := by
  ext i l
  rfl

lemma nativeMeasuredBranch_eq_channelTrace {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    («Π» : Matrix (Word k × Word k) (Word k × Word k) ℂ) (ρ : Matrix (Word k) (Word k) ℂ) :
    nativeMeasuredBranch τ P «Π» ρ = diagonalProjectorTrace «Π» (nativeChannel τ P ρ) := by
  let labels : (Word k × Word k) ≃ (Word k × Word k) :=
    ⟨decodeLabels, decodeLabels, decodeLabels_involutive, decodeLabels_involutive⟩
  rw [diagonalProjectorTrace, ← Equiv.sum_comp labels]
  change _ = ∑ ab : Word k × Word k,
    «Π» (decodeLabels ab) (decodeLabels ab) •
      (fun i l => nativeChannel τ P ρ (decodeLabels ab,i) (decodeLabels ab,l))
  rw [Fintype.sum_prod_type]
  simp only [nativeChannel_block]
  rfl

end STS.ThermalDriftAlgebra
