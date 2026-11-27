-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import Mathlib.Analysis.Normed.Algebra.Exponential
public import Mathlib.Analysis.Complex.Trigonometric
import all QuantumAlg.Util.Matrix.ExpInvolution

/-! Public bridge to the proved involution formula in the pinned dependency. -/

public section

namespace STS

lemma exp_smul_involution {A : Type*} [NormedRing A] [NormedAlgebra ℂ A]
    [CompleteSpace A] (z : ℂ) {H : A} (hH : H * H = 1) :
    NormedSpace.exp (z • H) = Complex.cosh z • (1 : A) + Complex.sinh z • H :=
  QuantumAlg.exp_smul_of_mul_self_eq_one z hH

end STS
