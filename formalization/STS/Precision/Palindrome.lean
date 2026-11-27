-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Precision.AnalyticRemainder
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Normed.Operator.Asymptotics
import Mathlib.Tactic.NoncommRing

/-! Cancellation through second order in symmetric exponential products. -/

noncomputable section

namespace STS.Precision

variable {A : Type*} [NormedRing A] [NormedAlgebra ℂ A] [CompleteSpace A]

/-- A multiplication rule for second derivatives in a noncommutative algebra. -/
lemma hasDerivAt_deriv_mul {f g : ℂ → A} (hf : Differentiable ℂ f)
    (hg : Differentiable ℂ g) {z : ℂ} {f₂ g₂ : A}
    (hf₂ : HasDerivAt (deriv f) f₂ z) (hg₂ : HasDerivAt (deriv g) g₂ z) :
    HasDerivAt (deriv (fun w => f w * g w))
      (f₂ * g z + deriv f z * deriv g z +
        (deriv f z * deriv g z + f z * g₂)) z := by
  have hfun : deriv (fun w => f w * g w) =
      fun w => deriv f w * g w + f w * deriv g w := by
    funext w
    exact deriv_mul (hf w) (hg w)
  rw [hfun]
  exact (hf₂.mul (hg z).hasDerivAt).add ((hf z).hasDerivAt.mul hg₂)

def symmetricProduct : List A → ℂ → A
  | [], _ => 1
  | a :: l, z => NormedSpace.exp (z • ((2 : ℂ)⁻¹ • a)) *
      symmetricProduct l z * NormedSpace.exp (z • ((2 : ℂ)⁻¹ • a))

@[simp] lemma symmetricProduct_zero (l : List A) : symmetricProduct l 0 = 1 := by
  induction l with
  | nil => rfl
  | cons a l ih => simp [symmetricProduct, ih]

lemma symmetricProduct_differentiable (l : List A) :
    Differentiable ℂ (symmetricProduct l) := by
  induction l with
  | nil => exact differentiable_const _
  | cons a l ih =>
      exact ((differentiable_exp_smul_const ℂ _).mul ih).mul
        (differentiable_exp_smul_const ℂ _)

lemma symmetricProduct_analytic (l : List A) (z : ℂ) :
    AnalyticAt ℂ (symmetricProduct l) z := by
  induction l with
  | nil => exact analyticAt_const
  | cons a l ih =>
      have he : AnalyticAt ℂ (fun w : ℂ => NormedSpace.exp (w • ((2 : ℂ)⁻¹ • a))) z :=
        (NormedSpace.exp_analytic (𝕂 := ℂ) _).comp
          ((analyticAt_id).smul analyticAt_const)
      exact (he.mul ih).mul he

lemma deriv_expLine (a : A) (z : ℂ) :
    deriv (fun w : ℂ => NormedSpace.exp (w • a)) z =
      NormedSpace.exp (z • a) * a :=
  (hasDerivAt_exp_smul_const a z).deriv

lemma expLine_second_zero (a : A) :
    HasDerivAt (deriv (fun w : ℂ => NormedSpace.exp (w • a))) (a * a) 0 := by
  have hfun : deriv (fun w : ℂ => NormedSpace.exp (w • a)) =
      fun w => NormedSpace.exp (w • a) * a := funext (deriv_expLine a)
  rw [hfun]
  simpa using (hasDerivAt_exp_smul_const a (0 : ℂ)).mul_const a

lemma symmetricProduct_first_zero (l : List A) :
    deriv (symmetricProduct l) 0 = l.sum := by
  induction l with
  | nil => simp [symmetricProduct]
  | cons a l ih =>
      have hd := symmetricProduct_differentiable l
      change deriv (fun z =>
        (NormedSpace.exp (z • ((2 : ℂ)⁻¹ • a)) * symmetricProduct l z) *
          NormedSpace.exp (z • ((2 : ℂ)⁻¹ • a))) 0 = _
      rw [deriv_fun_mul, deriv_fun_mul]
      · simp [deriv_expLine, ih]
        module
      all_goals fun_prop

lemma symmetricProduct_second_zero (l : List A) :
    HasDerivAt (deriv (symmetricProduct l)) (l.sum * l.sum) 0 := by
  induction l with
  | nil => simpa [symmetricProduct] using (hasDerivAt_const (0 : ℂ) (0 : A))
  | cons a l ih =>
      let e : ℂ → A := fun z => NormedSpace.exp (z • ((2 : ℂ)⁻¹ • a))
      have he := differentiable_exp_smul_const ℂ ((2 : ℂ)⁻¹ • a)
      have he₂ := expLine_second_zero ((2 : ℂ)⁻¹ • a)
      have hl := symmetricProduct_differentiable l
      have hleft := hasDerivAt_deriv_mul he hl he₂ ih
      have h := hasDerivAt_deriv_mul (he.mul hl) he hleft he₂
      convert h using 1
      · rfl
      · simp only [List.sum_cons, deriv_mul (he 0) (hl 0), Pi.mul_apply,
          symmetricProduct_zero,
          symmetricProduct_first_zero, deriv_expLine, zero_smul, NormedSpace.exp_zero,
          one_mul, mul_one]
        simp only [add_mul, mul_add, smul_mul_assoc, mul_smul_comm, smul_smul]
        module

/-- The exact remainder, with every exponential order retained. -/
def symmetricRemainder (l : List A) (z : ℂ) : A :=
  symmetricProduct l z - NormedSpace.exp (z • l.sum)

lemma symmetricRemainder_analytic (l : List A) (z : ℂ) :
    AnalyticAt ℂ (symmetricRemainder l) z :=
  (symmetricProduct_analytic l z).sub
    ((NormedSpace.exp_analytic (𝕂 := ℂ) _).comp
      (analyticAt_id.smul analyticAt_const))

lemma symmetricRemainder_differentiable (l : List A) :
    Differentiable ℂ (symmetricRemainder l) :=
  (symmetricProduct_differentiable l).sub (differentiable_exp_smul_const ℂ _)

@[simp] lemma symmetricRemainder_zero (l : List A) : symmetricRemainder l 0 = 0 := by
  simp [symmetricRemainder]

lemma symmetricRemainder_first_zero (l : List A) :
    deriv (symmetricRemainder l) 0 = 0 := by
  unfold symmetricRemainder
  rw [deriv_fun_sub (symmetricProduct_differentiable l 0)
    (differentiable_exp_smul_const ℂ _ 0)]
  simp [symmetricProduct_first_zero, deriv_expLine]

lemma symmetricRemainder_second_zero (l : List A) :
    deriv (deriv (symmetricRemainder l)) 0 = 0 := by
  have hfun : deriv (symmetricRemainder l) = fun z =>
      deriv (symmetricProduct l) z - deriv (fun w : ℂ => NormedSpace.exp (w • l.sum)) z := by
    funext z
    exact deriv_fun_sub (symmetricProduct_differentiable l z)
      (differentiable_exp_smul_const ℂ _ z)
  rw [hfun]
  have h := ((symmetricProduct_second_zero l).sub (expLine_second_zero l.sum)).deriv
  change deriv (fun z => deriv (symmetricProduct l) z -
    deriv (fun w : ℂ => NormedSpace.exp (w • l.sum)) z) 0 = l.sum * l.sum - l.sum * l.sum at h
  simpa only [sub_self] using h

open scoped Topology ENNReal in
lemma symmetricRemainder_cubic (l : List A) :
    symmetricRemainder l =O[𝓝 0] (fun z : ℂ => ‖z‖ ^ 3) := by
  apply isBigO_cubic_of_initial_derivatives_zero (symmetricRemainder_analytic l 0)
  intro k hk
  interval_cases k
  · simpa using symmetricRemainder_zero l
  · simpa only [iteratedDeriv_one] using symmetricRemainder_first_zero l
  · simpa only [iteratedDeriv_succ, iteratedDeriv_one, iteratedDeriv_zero] using
      symmetricRemainder_second_zero l

section Families

open scoped ENNReal Topology
open Asymptotics

variable {ι : Type*} [Fintype ι] (p : ℝ≥0∞) [Fact (1 ≤ p)]

/-- Finite collections of path remainders, viewed in the p-moment norm. -/
def remainderFamily (l : ι → List A) (z : ℂ) : PiLp p (fun _ : ι => A) :=
  (PiLp.continuousLinearEquiv p ℂ (fun _ : ι => A)).symm
    (fun i => symmetricRemainder (l i) z)

@[simp] lemma remainderFamily_apply (l : ι → List A) (z : ℂ) (i : ι) :
    remainderFamily p l z i = symmetricRemainder (l i) z := rfl

lemma remainderFamily_analytic (l : ι → List A) (z : ℂ) :
    AnalyticAt ℂ (remainderFamily p l) z :=
  ((PiLp.continuousLinearEquiv p ℂ (fun _ : ι => A)).symm.analyticAt _).comp
    (AnalyticAt.pi fun i => symmetricRemainder_analytic (l i) z)

@[simp] lemma remainderFamily_zero (l : ι → List A) : remainderFamily p l 0 = 0 := by
  unfold remainderFamily
  convert (PiLp.continuousLinearEquiv p ℂ (fun _ : ι => A)).symm.map_zero using 1
  apply congrArg (PiLp.continuousLinearEquiv p ℂ (fun _ : ι => A)).symm
  funext i
  exact symmetricRemainder_zero (l i)

lemma remainderFamily_cubic (l : ι → List A) :
    remainderFamily p l =O[𝓝 0] (fun z : ℂ => ‖z‖ ^ 3) := by
  have hpi : (fun z i => symmetricRemainder (l i) z) =O[𝓝 0]
      (fun z : ℂ => ‖z‖ ^ 3) :=
    Asymptotics.isBigO_pi.mpr fun i => symmetricRemainder_cubic (l i)
  exact ((PiLp.continuousLinearEquiv p ℂ (fun _ : ι => A)).symm.isBigO_comp _ _).trans hpi

end Families

end STS.Precision
