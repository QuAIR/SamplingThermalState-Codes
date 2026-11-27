-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Analysis.Analytic.Basic
import Mathlib.Analysis.Analytic.Order
import Mathlib.Analysis.Asymptotics.Lemmas
import Mathlib.Analysis.Complex.Schwarz
import Mathlib.Analysis.Normed.Lp.PiLp
import Mathlib.Tactic

/-!
Third-order control of analytic remainders. A finite family can be regarded as
one `PiLp`-valued analytic map. The higher-order Schwarz lemma then controls
the complete remainder, without estimating separate BCH orders.
-/

noncomputable section

open scoped BigOperators Topology ENNReal
open Asymptotics

namespace STS.Precision

section Analytic

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℂ E]

/-- Vanishing Taylor coefficients through degree two imply a genuine cubic
local remainder, rather than an assumed global error estimate. -/
lemma isBigO_cubic_of_initial_coefficients_zero {f : ℂ → E}
    {coeff : FormalMultilinearSeries ℂ ℂ E}
    (hf : HasFPowerSeriesAt f coeff 0)
    (hcoeff : ∀ k < 3, coeff k = 0) :
    f =O[𝓝 0] (fun z : ℂ => ‖z‖ ^ 3) := by
  have hsum : ∀ z, coeff.partialSum 3 z = 0 := by
    intro z
    unfold FormalMultilinearSeries.partialSum
    apply Finset.sum_eq_zero
    intro k hk
    simp [hcoeff k (Finset.mem_range.mp hk)]
  simpa only [zero_add, hsum, sub_zero] using hf.isBigO_sub_partialSum_pow 3

/-- A local cubic zero and a bound on a complex ball control all higher orders
at once. This is the Banach-valued higher-order Schwarz lemma. -/
lemma norm_le_cubic_of_isBigO {f : ℂ → E} {radius bound : ℝ} {z : ℂ}
    (hd : DifferentiableOn ℂ f (Metric.ball 0 radius))
    (hzero : f 0 = 0)
    (hlocal : f =O[𝓝 0] (fun w : ℂ => ‖w‖ ^ 3))
    (hbound : ∀ w ∈ Metric.ball 0 radius, ‖f w‖ ≤ bound)
    (hz : ‖z‖ < radius) :
    ‖f z‖ ≤ bound * (‖z‖ / radius) ^ 3 := by
  have hsmall : f =o[𝓝 0] (fun w : ℂ => ‖w‖ ^ 2) :=
    hlocal.trans_isLittleO (isLittleO_norm_pow_norm_pow (by norm_num : 2 < 3))
  have hmaps : Set.MapsTo f (Metric.ball 0 radius) (Metric.closedBall (f 0) bound) := by
    intro w hw
    simpa [Metric.mem_closedBall, dist_eq_norm, hzero] using hbound w hw
  have h := Complex.dist_le_mul_div_pow_of_mapsTo_ball_of_isLittleO
    (n := 2) hd hmaps
    (by simpa only [hzero, sub_zero] using hsmall)
    (by simpa [Metric.mem_ball, dist_eq_norm] using hz)
  simpa [hzero, dist_eq_norm] using h

lemma norm_le_cubic_of_initial_coefficients_zero {f : ℂ → E}
    {coeff : FormalMultilinearSeries ℂ ℂ E} {radius bound : ℝ} {z : ℂ}
    (hd : DifferentiableOn ℂ f (Metric.ball 0 radius))
    (hzero : f 0 = 0) (hf : HasFPowerSeriesAt f coeff 0)
    (hcoeff : ∀ k < 3, coeff k = 0)
    (hbound : ∀ w ∈ Metric.ball 0 radius, ‖f w‖ ≤ bound)
    (hz : ‖z‖ < radius) :
    ‖f z‖ ≤ bound * (‖z‖ / radius) ^ 3 :=
  norm_le_cubic_of_isBigO hd hzero
    (isBigO_cubic_of_initial_coefficients_zero hf hcoeff) hbound hz

/-- Derivative cancellation can be used without choosing a particular
formal multilinear power series. Analyticity supplies the local factor. -/
lemma isBigO_cubic_of_initial_derivatives_zero [CompleteSpace E] {f : ℂ → E}
    (hf : AnalyticAt ℂ f 0) (hderiv : ∀ k < 3, iteratedDeriv k f 0 = 0) :
    f =O[𝓝 0] (fun z : ℂ => ‖z‖ ^ 3) := by
  have horder : (3 : ℕ) ≤ analyticOrderAt f 0 :=
    (natCast_le_analyticOrderAt_iff_iteratedDeriv_eq_zero hf).mpr hderiv
  obtain ⟨g, hg, hfg⟩ := (natCast_le_analyticOrderAt hf).mp horder
  have hgO : g =O[𝓝 0] (fun _ : ℂ => (1 : ℂ)) :=
    hg.continuousAt.isBigO_one ℂ
  have hprod := (isBigO_refl (fun z : ℂ => z ^ 3) (𝓝 0)).smul hgO
  have hfactor : (fun z : ℂ => z ^ 3 • g z) =O[𝓝 0] (fun z : ℂ => ‖z‖ ^ 3) := by
    simpa only [smul_eq_mul, mul_one, norm_pow] using hprod.norm_right
  apply hfactor.congr' ?_ Filter.EventuallyEq.rfl
  filter_upwards [hfg] with z hz
  simpa only [sub_zero] using hz.symm

lemma norm_le_cubic_of_derivatives_zero [CompleteSpace E] {f : ℂ → E}
    {radius bound : ℝ} {z : ℂ}
    (hd : DifferentiableOn ℂ f (Metric.ball 0 radius))
    (hf : AnalyticAt ℂ f 0)
    (hzero : f 0 = 0) (hfirst : deriv f 0 = 0) (hsecond : deriv (deriv f) 0 = 0)
    (hbound : ∀ w ∈ Metric.ball 0 radius, ‖f w‖ ≤ bound)
    (hz : ‖z‖ < radius) :
    ‖f z‖ ≤ bound * (‖z‖ / radius) ^ 3 := by
  apply norm_le_cubic_of_isBigO hd hzero ?_ hbound hz
  apply isBigO_cubic_of_initial_derivatives_zero hf
  intro k hk
  interval_cases k
  · simpa only [iteratedDeriv_zero] using hzero
  · simpa only [iteratedDeriv_one] using hfirst
  · simpa only [iteratedDeriv_succ, iteratedDeriv_one, iteratedDeriv_zero] using hsecond

end Analytic

section FiniteMoments

variable {ι : Type*} [Fintype ι] {E : ι → Type*}
variable [∀ i, NormedAddCommGroup (E i)]

/-- The `PiLp` norm is exactly the finite p-th moment after taking its p-th
power. No measure-space completion or almost-everywhere quotient is involved. -/
lemma piLp_norm_pow (p : ℕ) [Fact (1 ≤ (p : ℝ≥0∞))]
    (v : PiLp (p : ℝ≥0∞) E) : ‖v‖ ^ p = ∑ i, ‖v i‖ ^ p := by
  have hp : p ≠ 0 := by
    intro h
    have hfact : (1 : ℝ≥0∞) ≤ p := Fact.out
    simp [h] at hfact
  rw [PiLp.norm_eq_of_nat p rfl, one_div,
    Real.rpow_inv_natCast_pow (Finset.sum_nonneg fun i _ => pow_nonneg (norm_nonneg _) _) hp]

variable [∀ i, NormedSpace ℂ (E i)]

/-- A uniform finite-moment bound on the ball propagates with the cubic
radius ratio once the local third-order cancellation has been proved. -/
lemma finiteMoment_le_cubic (p : ℕ) [Fact (1 ≤ (p : ℝ≥0∞))]
    {f : ℂ → PiLp (p : ℝ≥0∞) E} {radius bound : ℝ} {z : ℂ}
    (hd : DifferentiableOn ℂ f (Metric.ball 0 radius))
    (hzero : f 0 = 0)
    (hlocal : f =O[𝓝 0] (fun w : ℂ => ‖w‖ ^ 3))
    (hbound_nonneg : 0 ≤ bound)
    (hbound : ∀ w ∈ Metric.ball 0 radius, (∑ i, ‖f w i‖ ^ p) ≤ bound ^ p)
    (hz : ‖z‖ < radius) :
    (∑ i, ‖f z i‖ ^ p) ≤ bound ^ p * (‖z‖ / radius) ^ (3 * p) := by
  have hp : p ≠ 0 := by
    intro h
    have hfact : (1 : ℝ≥0∞) ≤ p := Fact.out
    simp [h] at hfact
  have hnorm : ∀ w ∈ Metric.ball 0 radius, ‖f w‖ ≤ bound := by
    intro w hw
    apply (pow_le_pow_iff_left₀ (norm_nonneg _) hbound_nonneg hp).mp
    simpa only [piLp_norm_pow] using hbound w hw
  have h := pow_le_pow_left₀ (norm_nonneg _)
    (norm_le_cubic_of_isBigO hd hzero hlocal hnorm hz) p
  simpa only [piLp_norm_pow, mul_pow, ← pow_mul] using h

/-- A version stated directly in terms of the moment bound, with the
positive p-th root discharged internally. -/
lemma finiteMoment_le_cubic_of_sum_bound (p : ℕ) [Fact (1 ≤ (p : ℝ≥0∞))]
    {f : ℂ → PiLp (p : ℝ≥0∞) E} {radius momentBound : ℝ} {z : ℂ}
    (hd : DifferentiableOn ℂ f (Metric.ball 0 radius))
    (hzero : f 0 = 0)
    (hlocal : f =O[𝓝 0] (fun w : ℂ => ‖w‖ ^ 3))
    (hbound_nonneg : 0 ≤ momentBound)
    (hbound : ∀ w ∈ Metric.ball 0 radius, (∑ i, ‖f w i‖ ^ p) ≤ momentBound)
    (hz : ‖z‖ < radius) :
    (∑ i, ‖f z i‖ ^ p) ≤ momentBound * (‖z‖ / radius) ^ (3 * p) := by
  have hp : p ≠ 0 := by
    intro h
    have hfact : (1 : ℝ≥0∞) ≤ p := Fact.out
    simp [h] at hfact
  have hroot : (momentBound ^ ((p : ℝ)⁻¹)) ^ p = momentBound :=
    Real.rpow_inv_natCast_pow hbound_nonneg hp
  have h := finiteMoment_le_cubic p hd hzero hlocal
    (Real.rpow_nonneg hbound_nonneg ((p : ℝ)⁻¹))
    (by simpa only [hroot] using hbound) hz
  simpa only [hroot] using h

end FiniteMoments

end STS.Precision
