-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.OriginalImplementation
import STS.Sampler.RetryProjection
import Mathlib.Topology.Algebra.InfiniteSum.Module

/-! Eventual success of the original measured instrument. The summands below
are compositions of the actual fallback and success maps. For an identity
axis every positive retry count has zero mass; no virtual wait is executed. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.OriginalImplementation

/-- The state after exactly `r` actual fallback outcomes, before success. -/
def afterFallbacks {n : ℕ} (P : PauliString n) (τ : ℝ) : ℕ → Operator n → Operator n
  | 0, ρ => ρ
  | r + 1, ρ => actualFallback P τ (afterFallbacks P τ r ρ)

lemma afterFallbacks_eq {n : ℕ} (P : PauliString n) (τ : ℝ)
    (r : ℕ) (ρ : Operator n) :
    afterFallbacks P τ r ρ = (fallbackScalar P τ : ℂ) ^ r • ρ := by
  induction r with
  | zero => simp [afterFallbacks]
  | succ r ih =>
      rw [afterFallbacks, actualFallback_eq, ih, smul_smul, pow_succ']

lemma branch_smul {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool)
    (c : ℂ) (ρ : Operator n) :
    branch P τ m (c • ρ) = c • branch P τ m ρ := by
  simp only [branch, Matrix.mul_smul, Matrix.smul_mul, smul_smul]
  congr 1
  ring

/-- A physical record with `r` fallbacks followed by direction `m`. -/
def retryBranch {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool)
    (r : ℕ) (ρ : Operator n) : Operator n :=
  actualSuccess P τ m (afterFallbacks P τ r ρ)

lemma retryBranch_eq {n : ℕ} (P : PauliString n) (τ : ℝ) (m : Bool)
    (r : ℕ) (ρ : Operator n) :
    retryBranch P τ m r ρ =
      (Retry.waitMass (fallbackScalar P τ) r : ℂ) • branch P τ m ρ := by
  rw [retryBranch, afterFallbacks_eq, actualSuccess_eq, branch_smul, smul_smul]
  congr 1
  simp only [Retry.waitMass, Complex.ofReal_mul, Complex.ofReal_pow,
    Complex.ofReal_sub, Complex.ofReal_one]
  ring

/-- Summing all actual stopping records gives exactly the thermal-drift
branch. This includes the identity axis, whose fallback probability is zero. -/
theorem hasSum_retryBranch {n : ℕ} (P : PauliString n) (τ : ℝ)
    (m : Bool) (ρ : Operator n) :
    HasSum (fun r : ℕ => retryBranch P τ m r ρ) (branch P τ m ρ) := by
  have hp : fallbackScalar P τ < 1 := lt_of_le_of_lt (fallbackScalar_le_half P τ) (by norm_num)
  have hs := Retry.hasSum_waitMass (fallbackScalar_nonneg P τ) hp
  have hc : HasSum (fun r : ℕ => (Retry.waitMass (fallbackScalar P τ) r : ℂ)) 1 :=
    Complex.hasSum_ofReal.mpr hs
  simpa only [retryBranch_eq, one_smul] using hc.smul_const (branch P τ m ρ)

theorem tsum_retryBranch {n : ℕ} (P : PauliString n) (τ : ℝ)
    (m : Bool) (ρ : Operator n) :
    (∑' r : ℕ, retryBranch P τ m r ρ) = branch P τ m ρ :=
  (hasSum_retryBranch P τ m ρ).tsum_eq

/-- The entire positive-retry part of an identity step has zero mass. -/
lemma retryBranch_identity_succ {n : ℕ} (P : PauliString n)
    (hI : ∀ i, P i = .i) (τ : ℝ) (m : Bool) (r : ℕ) (ρ : Operator n) :
    retryBranch P τ m (r+1) ρ = 0 := by
  rw [retryBranch_eq]
  simp [Retry.waitMass, fallbackScalar, (supportSize_zero_iff P).mpr hI]

lemma retryBranch_identity_zero {n : ℕ} (P : PauliString n)
    (hI : ∀ i, P i = .i) (τ : ℝ) (m : Bool) (ρ : Operator n) :
    retryBranch P τ m 0 ρ = (identityProbability τ m : ℂ) • ρ := by
  rw [retryBranch, afterFallbacks, actualSuccess_identity P hI]

end STS.OriginalImplementation
