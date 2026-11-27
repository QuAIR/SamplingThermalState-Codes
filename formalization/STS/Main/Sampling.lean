-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Sampler.NativeHistories

/-! Sampling precision and a joint runtime guarantee for the original circuit. -/

noncomputable section

set_option backward.isDefEq.respectTransparency false

namespace STS

open Precision

/-- The original SWAP implementation is repeated until success. The two
confidence allowances are `δ/2`: one for the sampling error and one for the
runtime. `nativeHistoryFailure` concerns actual finite completion, not a physical
hard cutoff. Its upper bound follows from the independent padded-clock law;
identity steps execute only a classical direction draw. The subsequent clauses
connect every completed actual history to its counted native gates and give the
coarser main-text resource expression. -/
theorem Theorem1 {n L N : ℕ} (F : PauliFamily n L) (hn : 1 ≤ n) (hN : 0 < N)
    {β δ : ℝ} (hβ : 0 < β) (hδ : 0 < δ) (hδ1 : δ ≤ 1)
    (hlarge : 4 * (β * F.totalWeight) ^ 2 *
      (confidenceOrder ((2 : ℝ) ^ n) (δ / 2) : ℝ) ≤ N) :
    (∀ (u : Initialization.BitWord n)
      (a b : Path L N → Precision.SignWord (Retry.attemptBudget N (δ / 2)) →
        Fin (Retry.attemptBudget N (δ / 2)) → Fin n → Bool),
      F.nativeHistoryFailure β (precisionRate n N F.totalWeight β (δ / 2))
        u N (Retry.attemptBudget N (δ / 2)) a b ≤ δ) ∧
    (∀ (u : Initialization.BitWord n)
      (v : Precision.SignWord (Retry.attemptBudget N (δ / 2))) (w : Path L N)
      (a b : Fin (Retry.attemptBudget N (δ / 2)) → Fin n → Bool),
      F.nativeHistoryTotalGateCount (β * F.totalWeight / N) u
        (Retry.attemptBudget N (δ / 2)) N v w a b ≤
          n + 21 * n * Retry.attemptBudget N (δ / 2)) ∧
    ((n + 21 * n * Retry.attemptBudget N (δ / 2) : ℕ) : ℝ) ≤
      320 * n * N * Real.log (2 / δ) := by
  have hd : 0 < δ / 2 := by positivity
  have hd1 : δ / 2 ≤ 1 := by linarith
  have hevent : F.nativeSamplingFailure β (precisionRate n N F.totalWeight β (δ / 2)) N ≤
      δ / 2 := by
    rw [F.nativeSamplingFailure_eq]
    exact F.samplingError_probability_le_precisionRate hN hn hβ hd hd1 hlarge
  refine ⟨?_, ?_, originalGateBudget_le_log hN hδ hδ1⟩
  · intro u a b
    rw [F.nativeHistoryFailure_eq]
    have h := F.nativeJointFailure_le β (precisionRate n N F.totalWeight β (δ / 2))
      N hd hd.le hevent
    simpa only [add_halves] using h
  · intro u v w a b
    exact F.nativeHistoryTotalGateCount_le _ u _ N v w a b

end STS
