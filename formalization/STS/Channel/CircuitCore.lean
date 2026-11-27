-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitBasisNative
import STS.Channel.CircuitVBridge
import STS.Channel.CircuitThermal

/-! The complete native word, including T and its adjoint, and its measured
Kraus blocks. These statements retain arbitrary input operators. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.ThermalDriftAlgebra

/-- The proved native basis matrix, with the algebraic Word index exposed to
matrix multiplication and its typeclass instances. -/
def basisMatrix {k : ℕ} (P : PauliString (k+1)) : Matrix (Word k) (Word k) ℂ :=
  ThermalDriftNative.systemBasisMatrix P

lemma basisMatrix_mul_conjTranspose {k : ℕ} (P : PauliString (k+1)) :
    basisMatrix P * (basisMatrix P).conjTranspose = 1 := by
  exact ThermalDriftNative.systemBasisMatrix_mul_conjTranspose P

lemma basisMatrix_conjTranspose_mul {k : ℕ} (P : PauliString (k+1)) :
    (basisMatrix P).conjTranspose * basisMatrix P = 1 := by
  exact ThermalDriftNative.systemBasisMatrix_conjTranspose_mul P

def systemLift {k : ℕ} (T : Matrix (Word k) (Word k) ℂ) :
    Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ :=
  fun row column => if row.1 = column.1 then T row.2 column.2 else 0

lemma systemLift_conjTranspose {k : ℕ} (T : Matrix (Word k) (Word k) ℂ) :
    (systemLift T).conjTranspose = systemLift T.conjTranspose := by
  ext row column
  by_cases h : row.1 = column.1 <;>
    simp [systemLift, Matrix.conjTranspose_apply, h, eq_comm]

lemma systemLift_mul_apply {k : ℕ} (T : Matrix (Word k) (Word k) ℂ)
    (M : Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ)
    (a b : Word k × Word k) (row column : Word k) :
    (systemLift T * M) (a,row) (b,column) = ∑ i, T row i * M (a,i) (b,column) := by
  simp [Matrix.mul_apply, systemLift, Fintype.sum_prod_type, ite_mul]

lemma mul_systemLift_apply {k : ℕ} (T : Matrix (Word k) (Word k) ℂ)
    (M : Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ)
    (a b : Word k × Word k) (row column : Word k) :
    (M * systemLift T) (a,row) (b,column) = ∑ i, M (a,row) (b,i) * T i column := by
  simp [Matrix.mul_apply, systemLift, Fintype.sum_prod_type, mul_ite]

def ancillaBlock {k : ℕ}
    (M : Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ)
    (a b : Word k × Word k) : Matrix (Word k) (Word k) ℂ :=
  fun row column => M (a,row) (b,column)

lemma systemLift_block {k : ℕ} (T V : Matrix (Word k) (Word k) ℂ)
    (M : Matrix ((Word k × Word k) × Word k) ((Word k × Word k) × Word k) ℂ)
    (a b : Word k × Word k) :
    ancillaBlock (systemLift T * M * systemLift V) a b = T * ancillaBlock M a b * V := by
  ext row column
  unfold ancillaBlock
  rw [mul_systemLift_apply]
  simp only [systemLift_mul_apply, Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro x _
  exact congrArg (fun z : ℂ => z * V x column) (systemLift_mul_apply T M a b row x)

lemma nativeBasisLayer_eq {k : ℕ} (P : PauliString (k+1)) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.basisLayer P) =
      systemLift (basisMatrix P) := by
  ext row column
  exact ThermalDriftNative.basisLayer_coordinateMatrix P row column

lemma nativeCore_eq {k : ℕ} (θ : ℝ) (P : PauliString (k+1)) :
    ThermalDriftNative.coordinateMatrix (ThermalDriftNative.core k θ P) =
      systemLift (basisMatrix P) *
        decodedCircuit (hadamardScale k) (Real.cos θ) (Real.sin θ) *
          systemLift (basisMatrix P).conjTranspose := by
  erw [ThermalDriftNative.core_coordinateFactorization, nativeBasisLayer_eq,
    nativeDecodedCircuit_eq, systemLift_conjTranspose]

/-- The actual measured block of the complete native circuit. -/
def nativeKraus {k : ℕ} (θ : ℝ) (P : PauliString (k+1)) (j b : Word k) :
    Matrix (Word k) (Word k) ℂ :=
  fun row column => ThermalDriftNative.coordinateMatrix (ThermalDriftNative.core k θ P)
    (decodeLabels (j,b),row) ((0,0),column)

lemma nativeKraus_eq {k : ℕ} (θ : ℝ) (P : PauliString (k+1)) (j b : Word k) :
    nativeKraus θ P j b = basisMatrix P *
      decodedKraus (hadamardScale k) (Real.cos θ) (Real.sin θ) j b *
        (basisMatrix P).conjTranspose := by
  unfold nativeKraus
  erw [nativeCore_eq]
  change ancillaBlock _ (decodeLabels (j,b)) (0,0) = _
  rw [systemLift_block]
  congr 2
  ext row column
  unfold ancillaBlock
  exact decodedCircuit_block _ _ _ _ _ _ _

lemma sandwich_conjugation {k : ℕ} (T K ρ : Matrix (Word k) (Word k) ℂ) :
    sandwich (T*K*T.conjTranspose) ρ =
      sandwich T (sandwich K (sandwich T.conjTranspose ρ)) := by
  simp only [sandwich, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose,
    Matrix.mul_assoc]

lemma sandwich_sum {k : ℕ} {ι : Type*} (indices : Finset ι) (T : Matrix (Word k) (Word k) ℂ)
    (ρ : ι → Matrix (Word k) (Word k) ℂ) :
    sandwich T (∑ i ∈ indices, ρ i) = ∑ i ∈ indices, sandwich T (ρ i) := by
  simp [sandwich, Matrix.mul_sum, Matrix.sum_mul]

def nativeFallbackBranch {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k) (Word k) ℂ) : Matrix (Word k) (Word k) ℂ :=
  ∑ j : Prefix k, ∑ b : Word k,
    sandwich (nativeKraus (ThermalDriftCircuit.rotationAngle τ) P (j,1) b) ρ

def nativeSuccessBranch {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (d : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) : Matrix (Word k) (Word k) ℂ :=
  ∑ j : Prefix k, ∑ b : Prefix k,
    sandwich (nativeKraus (ThermalDriftCircuit.rotationAngle τ) P (j,0) (successLabel d b)) ρ

lemma nativeFallbackBranch_eq {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k) (Word k) ℂ) :
    nativeFallbackBranch τ P ρ = (ThermalDriftCircuit.fallbackProbability τ : ℂ) • ρ := by
  unfold nativeFallbackBranch
  simp only [nativeKraus_eq, sandwich_conjugation, ← sandwich_sum]
  change sandwich (basisMatrix P)
    (fallbackBranch _ _ _ (sandwich (basisMatrix P).conjTranspose ρ)) = _
  rw [circuit_fallbackBranch]
  simp only [sandwich, Matrix.mul_smul, Matrix.smul_mul,
    Matrix.conjTranspose_conjTranspose, Matrix.mul_assoc]
  rw [basisMatrix_mul_conjTranspose, mul_one,
    ← Matrix.mul_assoc, basisMatrix_mul_conjTranspose, one_mul]

lemma nativeSuccessBranch_diagonal {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (d : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    nativeSuccessBranch τ P d ρ = ((1 / (4 * Real.cosh (τ/2)^2) : ℝ) : ℂ) •
      sandwich (basisMatrix P * thermalDiagonal τ d *
        (basisMatrix P).conjTranspose) ρ := by
  unfold nativeSuccessBranch
  simp only [nativeKraus_eq, sandwich_conjugation, ← sandwich_sum]
  change sandwich (basisMatrix P)
    (successBranch _ _ _ d (sandwich (basisMatrix P).conjTranspose ρ)) = _
  rw [circuit_successBranch]
  simp only [sandwich, Matrix.mul_smul, Matrix.smul_mul]

end STS.ThermalDriftAlgebra
