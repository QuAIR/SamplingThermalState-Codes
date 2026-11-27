-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitChannel

/-!
Theorem S6 for the U/SWAP/U-adjoint/V construction. The
certificate refers to the literal native instruction word, its actual matrix
blocks, and the computational PVM. Its assertions hold for every input matrix,
which includes all density operators. The final decoder fan-in uses only
control wires distinct from its target.
-/

noncomputable section

open QuantumAlg
open STS.ThermalDriftAlgebra
open scoped ComplexOrder

namespace STS

/-- Concrete implementation obligations for the three-branch circuit of S6.
The number of system qubits is `k+1`; AB therefore has `2*(k+1)` qubits. -/
structure OriginalPauliCircuitCertificate (k : ℕ) (τ : ℝ) (P : PauliString (k+1)) : Prop where
  fallback_computational : ∃ f : Word k × Word k → ℂ, fallbackProjector k = Matrix.diagonal f
  success_computational : ∀ d, ∃ f : Word k × Word k → ℂ,
    successProjector k d = Matrix.diagonal f
  fallback_hermitian : (fallbackProjector k).IsHermitian
  success_hermitian : ∀ d, (successProjector k d).IsHermitian
  fallback_idempotent : fallbackProjector k * fallbackProjector k = fallbackProjector k
  success_idempotent : ∀ d, successProjector k d * successProjector k d = successProjector k d
  projectors_complete : fallbackProjector k + successProjector k 0 + successProjector k 1 = 1
  success_orthogonal : successProjector k 0 * successProjector k 1 = 0
  fallback_orthogonal : ∀ d, fallbackProjector k * successProjector k d = 0
  success_equal_trace : (successProjector k 0).trace = (successProjector k 1).trace
  success_trace : ∀ d, (successProjector k d).trace = (2 : ℂ)^(2*k)
  fallback_probability_positive : 0 < ThermalDriftCircuit.fallbackProbability τ
  fallback_probability_le_half : ThermalDriftCircuit.fallbackProbability τ ≤ 1/2
  channel_positive : ∀ ρ : Matrix (Word k) (Word k) ℂ,
    ρ.PosSemidef → (nativeChannel τ P ρ).PosSemidef
  channel_trace : ∀ ρ : Matrix (Word k) (Word k) ℂ, (nativeChannel τ P ρ).trace = ρ.trace
  fallback_branch : ∀ ρ : Matrix (Word k) (Word k) ℂ,
    diagonalProjectorTrace (fallbackProjector k) (nativeChannel τ P ρ) =
      (ThermalDriftCircuit.fallbackProbability τ : ℂ) • ρ
  success_branch : ∀ (d : Bit) (ρ : Matrix (Word k) (Word k) ℂ),
    diagonalProjectorTrace (successProjector k d) (nativeChannel τ P ρ) =
      ((1 - ThermalDriftCircuit.fallbackProbability τ : ℝ) : ℂ) •
        (((1 / (2 * Real.cosh τ) : ℝ) : ℂ) •
          sandwich (NormedSpace.exp ((((-τ/2 : ℝ) : ℂ) * sign d) •
            ThermalDriftNative.systemPauliMatrix P)) ρ)
  native_gate_bound : ThermalDriftNative.gateCount
    (ThermalDriftNative.core k (ThermalDriftCircuit.rotationAngle τ) P) ≤ 19*(k+1)

/-- Theorem S6 (approximate Pauli selection): the specified
circuit uses at most `19n` native gates and `2n` ancillary qubits, has the stated
computational PVM, restores the input on fallback, and implements each desired
ITE branch with coefficient `(1-p)/(2 cosh τ)`. -/
theorem TheoremS6 (k : ℕ) (τ : ℝ) (_hτ : 0 < τ) (P : PauliString (k+1))
    (hP : ∀ i, P i ≠ .i) : OriginalPauliCircuitCertificate k τ P where
  fallback_computational := ⟨_, rfl⟩
  success_computational := fun _ => ⟨_, rfl⟩
  fallback_hermitian := fallbackProjector_isHermitian k
  success_hermitian := successProjector_isHermitian k
  fallback_idempotent := fallbackProjector_idempotent k
  success_idempotent := successProjector_idempotent k
  projectors_complete := ThermalDriftAlgebra.projectors_complete k
  success_orthogonal := successProjector_orthogonal k
  fallback_orthogonal := fallback_success_orthogonal k
  success_equal_trace := successProjector_equal_trace k
  success_trace := successProjector_trace k
  fallback_probability_positive := ThermalDriftCircuit.fallbackProbability_pos τ
  fallback_probability_le_half := ThermalDriftCircuit.fallbackProbability_le_half τ
  channel_positive := nativeChannel_posSemidef τ P
  channel_trace := nativeChannel_trace τ P
  fallback_branch := by
    intro ρ
    rw [← nativeMeasuredBranch_eq_channelTrace, nativeMeasuredBranch_fallback, nativeFallbackBranch_eq]
  success_branch := by
    intro d ρ
    rw [← nativeMeasuredBranch_eq_channelTrace, nativeMeasuredBranch_success, nativeSuccessBranch_ite τ P hP]
  native_gate_bound := by
    have h := ThermalDriftNative.core_gateCount k (ThermalDriftCircuit.rotationAngle τ) P
    omega

end STS
