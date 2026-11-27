-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitRetry
import Mathlib.LinearAlgebra.Matrix.Kronecker

/-! Extend the measured original circuit to arbitrary spectator coherences.
All equalities are on every input matrix, not only on product states. -/

noncomputable section
open scoped BigOperators Kronecker

set_option backward.isDefEq.respectTransparency false

namespace STS.OriginalImplementation

variable {A B : Type*} [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]

def amplify (Φ : Matrix A A ℂ → Matrix A A ℂ)
    (ρ : Matrix (A × B) (A × B) ℂ) : Matrix (A × B) (A × B) ℂ :=
  fun row column => Φ (fun i j => ρ (i, row.2) (j, column.2)) row.1 column.1

lemma amplify_smul (c : ℂ) (Φ : Matrix A A ℂ → Matrix A A ℂ)
    (ρ : Matrix (A × B) (A × B) ℂ) :
    amplify (fun X => c • Φ X) ρ = c • amplify Φ ρ := rfl

lemma amplify_identity (ρ : Matrix (A × B) (A × B) ℂ) :
    amplify (fun X : Matrix A A ℂ => X) ρ = ρ := rfl

lemma amplify_sandwich (K : Matrix A A ℂ) (ρ : Matrix (A × B) (A × B) ℂ) :
    amplify (fun X => K * X * K.conjTranspose) ρ =
      (K ⊗ₖ (1 : Matrix B B ℂ)) * ρ * (K ⊗ₖ (1 : Matrix B B ℂ)).conjTranspose := by
  ext ⟨i,s⟩ ⟨j,t⟩
  simp [amplify, Matrix.mul_apply, Fintype.sum_prod_type, Matrix.kronecker_apply,
    Matrix.conjTranspose_apply, Matrix.one_apply, mul_ite, ite_mul, apply_ite]

lemma amplify_congr (Φ Ψ : Matrix A A ℂ → Matrix A A ℂ) (h : ∀ X, Φ X = Ψ X)
    (ρ : Matrix (A × B) (A × B) ℂ) : amplify Φ ρ = amplify Ψ ρ := by
  ext row column
  exact congrArg (fun M => M row.1 column.1) (h _)

lemma amplify_sum {I : Type*} [Fintype I] (Φ : I → Matrix A A ℂ → Matrix A A ℂ)
    (ρ : Matrix (A × B) (A × B) ℂ) :
    amplify (fun X => ∑ i, Φ i X) ρ = ∑ i, amplify (Φ i) ρ := by
  ext row column
  simp [amplify, Matrix.sum_apply]

/-- Amplification is the actual Kraus sum after tensoring every operator
with the identity. Off-diagonal spectator blocks are retained. -/
lemma amplify_krausSum {I : Type*} [Fintype I]
    (c : I → ℂ) (K : I → Matrix A A ℂ)
    (ρ : Matrix (A × B) (A × B) ℂ) :
    amplify (fun X => ∑ i, c i • (K i * X * (K i).conjTranspose)) ρ =
      ∑ i, c i • ((K i ⊗ₖ (1 : Matrix B B ℂ)) * ρ *
        (K i ⊗ₖ (1 : Matrix B B ℂ)).conjTranspose) := by
  rw [amplify_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [amplify_smul, amplify_sandwich]

open QuantumAlg ThermalDriftAlgebra

/-- Computational measurement of the original core, with each measured
native Kraus operator acting trivially on the spectator. -/
lemma amplify_nativeMeasuredBranch {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    («Π» : Matrix (Word k × Word k) (Word k × Word k) ℂ)
    (ρ : Matrix (Word k × B) (Word k × B) ℂ) :
    amplify (nativeMeasuredBranch τ P «Π») ρ =
      ∑ j : Word k, ∑ b : Word k,
        «Π» (decodeLabels (j,b)) (decodeLabels (j,b)) •
          ((nativeKraus (ThermalDriftCircuit.rotationAngle τ) P j b ⊗ₖ
            (1 : Matrix B B ℂ)) * ρ *
            (nativeKraus (ThermalDriftCircuit.rotationAngle τ) P j b ⊗ₖ
              (1 : Matrix B B ℂ)).conjTranspose) := by
  unfold nativeMeasuredBranch
  rw [amplify_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [amplify_sum]
  apply Finset.sum_congr rfl
  intro b _
  rw [amplify_smul]
  exact congrArg _ (amplify_sandwich _ ρ)

/-- A spectator may include any unselected system wires and an external reference. -/
lemma original_fallback_with_spectator {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k × B) (Word k × B) ℂ) :
    amplify (nativeMeasuredBranch τ P (fallbackProjector k)) ρ =
      (ThermalDriftCircuit.fallbackProbability τ : ℂ) • ρ := by
  have h : ∀ X, nativeMeasuredBranch τ P (fallbackProjector k) X =
      (ThermalDriftCircuit.fallbackProbability τ : ℂ) • X := by
    intro X
    rw [nativeMeasuredBranch_fallback, nativeFallbackBranch_eq]
  rw [amplify_congr _ _ h, amplify_smul, amplify_identity]

/-- The native thermal filter with its algebraic word indices explicit. -/
def wordThermalFilter {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (d : Bit) :
    Matrix (Word k) (Word k) ℂ :=
  NormedSpace.exp ((((-τ/2 : ℝ) : ℂ) * sign d) • ThermalDriftNative.systemPauliMatrix P)

lemma original_success_with_spectator {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (hP : ∀ i, P i ≠ .i) (d : Bit)
    (ρ : Matrix (Word k × B) (Word k × B) ℂ) :
    amplify (nativeMeasuredBranch τ P (successProjector k d)) ρ =
      ((1 - ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
        (((1 / (2*Real.cosh τ) : ℝ) : ℂ) •
          ((wordThermalFilter τ P d ⊗ₖ (1 : Matrix B B ℂ)) * ρ *
          (wordThermalFilter τ P d ⊗ₖ (1 : Matrix B B ℂ)).conjTranspose)) := by
  have h : ∀ X, nativeMeasuredBranch τ P (successProjector k d) X =
      ((1 - ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
        (((1 / (2*Real.cosh τ) : ℝ) : ℂ) •
          sandwich (wordThermalFilter τ P d) X) := by
    intro X
    rw [nativeMeasuredBranch_success, nativeSuccessBranch_ite τ P hP]
    rfl
  rw [amplify_congr _ _ h, amplify_smul, amplify_smul]
  exact congrArg _ (congrArg _ (amplify_sandwich _ ρ))

end STS.OriginalImplementation
