-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.OriginalRetry
import STS.Channel.CircuitSupportReset

/-! Exact repeat-until-success implementation by the original SWAP circuit. -/

noncomputable section
open QuantumAlg
open scoped ComplexOrder Kronecker

namespace STS

/-- The original native circuit is placed on the nonidentity support and
repeated after its input-restoring outcome. Summing its actual retry histories
gives exactly the thermal-drift instrument. All identity axes are immediate
classical choices. At most `2n` ancillas are reused, and every real attempt,
including the two measured-bank resets, costs at most `21n` native gates.
The completed branches retain arbitrary spectator coherences. -/
theorem TheoremS7 {n : ℕ} (_hn : 1 ≤ n) (P : PauliString n) (τ : ℝ) :
    (∀ (m : Bool) (ρ : Operator n),
      HasSum (fun r : ℕ => OriginalImplementation.retryBranch P τ m r ρ)
        (OriginalImplementation.branch P τ m ρ)) ∧
    (0 ≤ OriginalImplementation.fallbackScalar P τ ∧
      OriginalImplementation.fallbackScalar P τ ≤ 1/2) ∧
    2 * OriginalImplementation.supportSize P ≤ 2*n ∧
    (∀ (a b : Fin n → Bool),
      ThermalDriftNative.gateCount (OriginalImplementation.actualAttempt P τ a b) ≤ 21*n) ∧
    (∀ h : 0 < OriginalImplementation.supportSize P,
      OriginalImplementation.SupportResetCorrect P h) ∧
    (∀ (R : Type) [Fintype R] [DecidableEq R] (m : Bool)
      (ρ : Matrix (Fin (2^n) × R) (Fin (2^n) × R) ℂ),
      OriginalImplementation.amplify (OriginalImplementation.branch P τ m) ρ =
        (((2*Real.cosh τ)⁻¹ : ℝ) : ℂ) •
          ((OriginalImplementation.filter P τ m ⊗ₖ (1 : Matrix R R ℂ)) * ρ *
            (OriginalImplementation.filter P τ m ⊗ₖ (1 : Matrix R R ℂ)).conjTranspose)) ∧
    (∀ (hI : ∀ i, P i = .i) (m : Bool) (ρ : Operator n),
      OriginalImplementation.actualSuccess P τ m ρ =
        (OriginalImplementation.identityProbability τ m : ℂ) • ρ) := by
  refine ⟨?_, ⟨OriginalImplementation.fallbackScalar_nonneg P τ,
    OriginalImplementation.fallbackScalar_le_half P τ⟩,
    Nat.mul_le_mul_left 2 (OriginalImplementation.supportSize_le P),
    OriginalImplementation.actualAttempt_gateCount_le P τ,
    OriginalImplementation.supportResetCorrect P, ?_, ?_⟩
  · intro m ρ
    exact OriginalImplementation.hasSum_retryBranch P τ m ρ
  · intro R _ _ m ρ
    exact OriginalImplementation.branch_with_spectator P τ m ρ
  · intro hI m ρ
    exact OriginalImplementation.actualSuccess_identity P hI τ m ρ

end STS
