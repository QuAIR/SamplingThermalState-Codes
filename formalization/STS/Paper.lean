-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.Reversal
import STS.Distribution.Moderate

/-! Numbered lemmas from the Supplemental Material. The four literature inputs
used by their proofs are registered in `STS/Util/REFERENCE.json`. -/

noncomputable section

open Filter
open scoped ComplexOrder Matrix.Norms.L2Operator Topology ENNReal

namespace STS

/-- Lemma S1, the Golden–Thompson trace inequality. Literature input. -/
alias LemmaS1 := Util.goldenThompson

/-- Lemma S2, the integer-power Araki–Lieb–Thirring inequality. Literature input. -/
alias LemmaS2 := Util.arakiLiebThirring

/-- Lemma S3, the cubic Schwarz bound for a holomorphic map on a disk. -/
alias LemmaS3 := Precision.norm_le_cubic_of_isBigO

/-- Lemma S4, the symmetric local central limit bound. Literature input. -/
alias LemmaS4 := Util.lawlerLimic_symmetricLocalCLT

/-- Lemma S5, the moderate local central limit theorem. Literature input. -/
alias LemmaS5 := Util.lawlerLimic_moderateLocalCLT

/-- Lemma S9. Normalizing two finite-dimensional positive matrices by their
traces changes their trace distance by at most `‖A − B‖₁ / tr B`. -/
theorem LemmaS9 {ι : Type*} [Fintype ι] [DecidableEq ι] (A B : Matrix ι ι ℂ)
    (hA : A.PosSemidef) (_hB : B.PosSemidef)
    (ha : 0 < A.trace.re) (hb : 0 < B.trace.re) :
    Matrix.traceNorm ((((A.trace.re)⁻¹ : ℝ) : ℂ) • A - (((B.trace.re)⁻¹ : ℝ) : ℂ) • B) / 2 ≤
      Matrix.traceNorm (A - B) / B.trace.re := by
  let a := A.trace.re
  let b := B.trace.re
  have ha' : 0 < a := ha
  have hb' : 0 < b := hb
  have trace_le (C : Matrix ι ι ℂ) : C.trace.re ≤ Matrix.traceNorm C := by
    simpa using Matrix.re_trace_unitary_conjTranspose_mul_le_traceNorm C
      (1 : Matrix.unitaryGroup ι ℂ)
  have hab : |a - b| ≤ Matrix.traceNorm (A - B) := by
    have hp := trace_le (A - B)
    have hm := trace_le (-(A - B))
    simp only [Matrix.trace_sub, Matrix.trace_neg, Complex.sub_re, Complex.neg_re,
      Matrix.traceNorm_neg] at hp hm
    dsimp only [a, b]
    exact abs_le.mpr ⟨by linarith, hp⟩
  have decomp : ((a⁻¹ : ℝ) : ℂ) • A - ((b⁻¹ : ℝ) : ℂ) • B =
      ((b⁻¹ : ℝ) : ℂ) • (A - B) + (((a⁻¹ - b⁻¹ : ℝ) : ℂ)) • A := by
    push_cast
    module
  have hscalar : |a⁻¹ - b⁻¹| * a = |a - b| / b := by
    rw [inv_sub_inv ha'.ne' hb'.ne', abs_div, abs_mul,
      abs_of_pos ha', abs_of_pos hb', abs_sub_comm]
    field_simp
  have upper := Matrix.traceNorm_add_le (((b⁻¹ : ℝ) : ℂ) • (A - B))
    (((a⁻¹ - b⁻¹ : ℝ) : ℂ) • A)
  rw [← decomp] at upper
  simp only [Matrix.traceNorm_smul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hb'), hA.traceNorm_eq_re_trace] at upper
  change Matrix.traceNorm _ ≤ b⁻¹ * Matrix.traceNorm (A - B) + |a⁻¹ - b⁻¹| * a at upper
  rw [hscalar, ← div_eq_inv_mul] at upper
  have hc := div_le_div_of_nonneg_right hab hb'.le
  dsimp [a, b] at upper hc ⊢
  linarith

section FairSigns

open Precision

variable {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]

/-- Lemma S10. The palindrome starts with the last factor, as in `T_w(z)
T_w(conj z)†`. Both moment bounds use uniform independent signs. -/
theorem LemmaS10 (N : ℕ) (H : Fin N → Matrix ι ι ℂ) (hH : ∀ i, (H i).IsHermitian)
    (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1) (z : ℂ) (q : ℕ) (hq : 1 ≤ q) :
    uniformAverage N (fun w => ‖symmetricProduct (signedAxesList H w).reverse z‖ ^ q) ≤
        (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((q : ℝ) * z.re) ^ 2 / 2) ∧
      uniformAverage N (fun w => ‖NormedSpace.exp (z • signedMatrixSum H w)‖ ^ q) ≤
        (Fintype.card ι : ℝ) * Real.exp ((N : ℝ) * ((q : ℝ) * z.re) ^ 2 / 2) := by
  have reverse := uniformAverage_reverseWord N
    (fun w => ‖symmetricProduct (signedAxesList (reverseWord H) w) z‖ ^ q)
  simp only [signedAxesList_reverse] at reverse
  exact ⟨reverse.trans_le (uniformAverage_symmetricProduct_moment_le N (reverseWord H)
    (fun i => hH i.rev) (fun i => hHsq i.rev) z q hq),
    uniformAverage_norm_exp_signedMatrixSum_le_exp N H hH hHsq z q⟩

/-- Lemma S11. The fair-sign Gram remainder has a cubic tail throughout
the paper's full interval `0 < |t| √(Nq) < 1`. -/
theorem LemmaS11 (N : ℕ) (hN : 0 < N) (H : Fin N → Matrix ι ι ℂ)
    (hH : ∀ i, (H i).IsHermitian) (hHsq : ∀ i, H i = 0 ∨ H i * H i = 1)
    (q : ℕ) (hq : 1 ≤ q) {t : ℝ} (ht : t ≠ 0)
    (hsmall : |t| * Real.sqrt ((N : ℝ) * (q : ℝ)) < 1) :
    referenceEventMass (gramTail H t
      (2 * Real.exp (3 / 2) * (|t| * Real.sqrt ((N : ℝ) * (q : ℝ))) ^ 3)) ≤
      (Fintype.card ι : ℝ) * Real.exp (-(q : ℝ)) := by
  let : Fact (1 ≤ (q : ℝ≥0∞)) := ⟨by exact_mod_cast hq⟩
  have hqpos : 0 < q := lt_of_lt_of_le Nat.zero_lt_one hq
  have hsqrt := Real.sqrt_pos.mpr (mul_pos (Nat.cast_pos.mpr hN : 0 < (N : ℝ))
    (Nat.cast_pos.mpr hqpos : 0 < (q : ℝ)))
  have hz : ‖(t : ℂ)‖ < precisionRadius N q := by
    rw [Complex.norm_real, Real.norm_eq_abs, precisionRadius, ← one_div]
    exact (lt_div_iff₀ hsqrt).mpr hsmall
  rw [reference_gramTail_eq_reversed H hH]
  have h := reference_remainderTail_le_exp N (reverseWord H)
    (fun i => hH i.rev) (fun i => hHsq i.rev) q hq
    (by simpa only [Complex.norm_real, Real.norm_eq_abs] using abs_pos.mpr ht) hz
    (precisionRadius_normalization hN hqpos).le
  simpa only [Complex.norm_real, Real.norm_eq_abs, precisionRadius, div_inv_eq_mul] using h

end FairSigns

/-- Lemma S12, change of measure for adapted binary outcomes. -/
alias LemmaS12 := Precision.tiltedEventMass_le_exp_mul_sqrt

/-- Lemma S13, permutation-averaged exponential products in a complete normed algebra. -/
alias LemmaS13 := Distribution.PermutationAverage.norm_average_exp_sub_exp_sum_le

/-- Lemma S14. Reachable endpoints obey a multiplicative estimate. The absolute
estimate applies to every lattice point, including unreachable ones. -/
theorem LemmaS14 {n L N : ℕ} (F : PauliFamily n L) (β : ℝ) (hβ : 0 ≤ β)
    (hN : 0 < N) (x : Fin L → ℤ) :
    (Reachable L N x → ∃ ε : ℝ,
      |ε| ≤ (β * F.totalWeight) ^ 2 * Real.exp (2 * (β * F.totalWeight)) / N ∧
      F.endpointProbability (β * F.totalWeight / N) N x =
        (partitionFunction β (F.endpointHamiltonian N x) * F.referenceEndpointProbability N x /
          ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)) * (1 + ε)) ∧
    |F.endpointProbability (β * F.totalWeight / N) N x -
        F.thermalWeight β N x * F.referenceEndpointProbability N x| ≤
      F.referenceEndpointProbability N x *
        ((β * F.totalWeight) ^ 2 * Real.exp (β * F.totalWeight) / N) :=
  ⟨fun hx => F.finite_endpoint_thermal_reweighting hN hx β hβ,
    F.endpointProbability_thermal_absolute_error_le β hβ hN x⟩

/-- Lemma S15(i,ii). The absolute reference-walk error is uniform over the
lattice. The relative limit holds along parity-compatible moderate sequences. -/
theorem LemmaS15 {n L : ℕ} (F : PauliFamily n L) :
    (∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ,
      |F.referenceEndpointProbability N x - F.gaussianMass N x| ≤
        C / (N : ℝ) ^ (((L : ℝ) + 2) / 2)) ∧
    (∀ x : ℕ → Fin L → ℤ, (∀ N, latticeParity (x N) = (N : ZMod 2)) →
      Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ / (N : ℝ) ^ (3 / 4 : ℝ))
        atTop (𝓝 0) →
      Tendsto (fun N => F.referenceEndpointProbability N (x N) / F.gaussianMass N (x N))
        atTop (𝓝 1)) :=
  ⟨F.referenceWalk_uniform_gaussian_bound, F.referenceWalk_moderate_parity⟩

end STS
