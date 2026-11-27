-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace

/-!
Literature inputs for matrix moment estimates.  Each unproved declaration in
this file has an entry in `REFERENCE.json`.  The statements concern arbitrary
finite complex matrices; none assumes a conclusion about the sampler.
-/

noncomputable section

open scoped ComplexOrder

namespace STS.Util

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Golden--Thompson, Forrester--Thompson (2014), equation (1.1), PDF page 1. -/
theorem goldenThompson (A B : Matrix ι ι ℂ)
    (hA : A.IsHermitian) (hB : B.IsHermitian) :
    (NormedSpace.exp (A + B)).trace.re ≤
      (NormedSpace.exp A * NormedSpace.exp B).trace.re := by
  sorry

/-- The integer-power instance (`r = p`, `q = 1`) of the reversed ALT
inequality, Audenaert (2007), Theorem 1, equation (1), PDF page 1. -/
theorem arakiLiebThirring (A B : Matrix ι ι ℂ)
    (hA : A.PosSemidef) (hB : B.PosSemidef) (p : ℕ) (hp : 1 ≤ p) :
    ((B * A * B) ^ p).trace.re ≤ (B ^ p * A ^ p * B ^ p).trace.re := by
  sorry

end STS.Util
