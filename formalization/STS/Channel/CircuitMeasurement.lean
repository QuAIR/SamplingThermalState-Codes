-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Channel.CircuitPauli

/-! Computational PVM coarse graining of every actual measured native block.
`decodeLabels` is an involutive permutation, so the sums cover each ancilla
outcome exactly once. -/

noncomputable section

open QuantumAlg
open scoped BigOperators

set_option backward.isDefEq.respectTransparency false

namespace STS.ThermalDriftAlgebra

lemma fallbackProjector_decodeLabels {k : ℕ} (j b : Word k) :
    fallbackProjector k (decodeLabels (j,b)) (decodeLabels (j,b)) =
      if j.2 = 1 then 1 else 0 := by
  simp [fallbackProjector, decodeLabels, decodeA]

lemma successProjector_decodeLabels {k : ℕ} (j b : Word k) (d : Bit) :
    successProjector k d (decodeLabels (j,b)) (decodeLabels (j,b)) =
      if j.2 = 0 ∧ wordParity b = d then 1 else 0 := by
  simp [successProjector, decodeLabels, decodeA, decodeB]

/-- The standard projector-weighted Kraus sum for computational measurement
and tracing out AB. The involutive ancilla permutation only reindexes outcomes. -/
def nativeMeasuredBranch {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    («Π» : Matrix (Word k × Word k) (Word k × Word k) ℂ)
    (ρ : Matrix (Word k) (Word k) ℂ) : Matrix (Word k) (Word k) ℂ :=
  ∑ j : Word k, ∑ b : Word k,
    «Π» (decodeLabels (j,b)) (decodeLabels (j,b)) •
      sandwich (nativeKraus (ThermalDriftCircuit.rotationAngle τ) P j b) ρ

lemma nativeMeasuredBranch_fallback {k : ℕ} (τ : ℝ) (P : PauliString (k+1))
    (ρ : Matrix (Word k) (Word k) ℂ) :
    nativeMeasuredBranch τ P (fallbackProjector k) ρ = nativeFallbackBranch τ P ρ := by
  unfold nativeMeasuredBranch nativeFallbackBranch
  simp only [fallbackProjector_decodeLabels, ite_smul, one_smul, zero_smul]
  rw [Fintype.sum_prod_type]
  simp only [Finset.sum_ite_irrel, Finset.sum_const_zero,
    Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, if_true]

lemma wordParity_last_eq {k : ℕ} (bits : Prefix k) (v d : Bit) :
    wordParity (bits,v) = d ↔ v = d + parity bits := by
  constructor
  · intro h
    have hh := congrArg (fun t : Bit => t + parity bits) h
    simpa [wordParity, add_assoc, CharTwo.add_self_eq_zero] using hh
  · rintro rfl
    simp [wordParity, add_assoc, CharTwo.add_self_eq_zero]

lemma nativeMeasuredBranch_success {k : ℕ} (τ : ℝ) (P : PauliString (k+1)) (d : Bit)
    (ρ : Matrix (Word k) (Word k) ℂ) :
    nativeMeasuredBranch τ P (successProjector k d) ρ = nativeSuccessBranch τ P d ρ := by
  unfold nativeMeasuredBranch nativeSuccessBranch
  simp only [successProjector_decodeLabels, ite_smul, one_smul, zero_smul, ite_and]
  rw [Fintype.sum_prod_type]
  simp only [Finset.sum_ite_irrel, Finset.sum_const_zero,
    Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  apply Finset.sum_congr rfl
  intro j _
  rw [Fintype.sum_prod_type]
  simp only [wordParity_last_eq, Finset.sum_ite_eq, Finset.sum_ite_eq',
    Finset.mem_univ, if_true, successLabel]

end STS.ThermalDriftAlgebra
