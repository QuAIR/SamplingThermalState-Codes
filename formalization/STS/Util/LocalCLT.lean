-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Topology.Instances.Int

/-!
# Literature local central limit theorems

The increment law is represented by a finite alphabet with explicit weights.
`mass` is the exact independent-increment path sum, not an assumed distribution
with an asymptotic property.  All transfers to the sampler, periodic lattice
coordinates, and parity restrictions are proved outside this file.

Source: Lawler and Limic, *Random Walk: A Modern Introduction*, definitions
on pp. 10--11 and 17, Gaussian (2.2) on p. 25, Theorem 2.1.3 (2.8) on p. 27,
and Theorem 2.3.11 with its stated sequence corollary on pp. 42--43.
-/

noncomputable section

open scoped BigOperators Topology
open Filter

namespace STS.Util

/-- A finite-support lattice increment law, allowing repeated alphabet values. -/
structure FiniteLatticeWalk (d : ℕ) (α : Type*) [Fintype α] where
  step : α → Fin d → ℤ
  weight : α → ℝ
  weight_nonneg : ∀ a, 0 ≤ weight a
  sum_weight : ∑ a, weight a = 1

namespace FiniteLatticeWalk

variable {d : ℕ} {α : Type*} [Fintype α] (W : FiniteLatticeWalk d α)

def pathEndpoint {N : ℕ} (w : Fin N → α) : Fin d → ℤ := ∑ k, W.step (w k)

def pathWeight {N : ℕ} (w : Fin N → α) : ℝ := ∏ k, W.weight (w k)

def mass (N : ℕ) (x : Fin d → ℤ) : ℝ :=
  ∑ w : Fin N → α, if W.pathEndpoint w = x then W.pathWeight w else 0

/-- Irreducibility for a translation-invariant walk started at the origin. -/
def Irreducible : Prop := ∀ x : Fin d → ℤ, ∃ N : ℕ, 0 < W.mass N x

/-- The joint aperiodicity and irreducibility condition defining `P_d^*`, p. 17. -/
def StronglyAperiodic : Prop :=
  ∀ x : Fin d → ℤ, ∃ N₀ : ℕ, ∀ N ≥ N₀, 0 < W.mass N x

/-- Symmetry concerns the increment law, independently of its alphabet encoding. -/
def Symmetric : Prop := ∀ x : Fin d → ℤ, W.mass 1 (-x) = W.mass 1 x

def MeanZero : Prop := ∀ i : Fin d, ∑ a, W.weight a * (W.step a i : ℝ) = 0

def ThirdMomentsZero : Prop := ∀ i j k : Fin d,
  ∑ a, W.weight a * (W.step a i : ℝ) * (W.step a j : ℝ) * (W.step a k : ℝ) = 0

/-- For mean-zero increments this second-moment matrix is the covariance. -/
def covariance : Matrix (Fin d) (Fin d) ℝ :=
  fun i j => ∑ a, W.weight a * (W.step a i : ℝ) * (W.step a j : ℝ)

def realVector (x : Fin d → ℤ) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 (fun i => (x i : ℝ))

def quadratic (x : Fin d → ℤ) : ℝ :=
  ∑ i, ∑ j, (x i : ℝ) * W.covariance⁻¹ i j * (x j : ℝ)

/-- The covariance Gaussian from equation (2.2), with counting-measure mass. -/
def gaussian (N : ℕ) (x : Fin d → ℤ) : ℝ :=
  Real.exp (-W.quadratic x / (2 * N)) /
    ((2 * Real.pi * N) ^ ((d : ℝ) / 2) * Real.sqrt W.covariance.det)

end FiniteLatticeWalk

/-- Lawler--Limic Theorem 2.1.3, equation (2.8), specialized to `k = 4`.
Finite range is supplied by the finite alphabet; symmetry and irreducibility
are the remaining defining conditions of their class `P_d`. -/
theorem lawlerLimic_symmetricLocalCLT {d : ℕ} (hd : 0 < d)
    {α : Type*} [Fintype α] (W : FiniteLatticeWalk d α)
    (hsym : W.Symmetric) (hirr : W.Irreducible) :
    ∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N → ∀ x : Fin d → ℤ,
      |W.mass N x + W.mass (N + 1) x - 2 * W.gaussian N x| ≤
        C / (N : ℝ) ^ (((d : ℝ) + 2) / 2) *
          (((‖FiniteLatticeWalk.realVector x‖ / Real.sqrt N) ^ 4 + 1) *
            Real.exp (-W.quadratic x / (2 * N)) + 1 / Real.sqrt N) := by
  sorry

/-- Lawler--Limic Theorem 2.3.11 and the explicitly stated sequence conclusion
on p. 43. Finite support supplies the exponential-moment assumption. -/
theorem lawlerLimic_moderateLocalCLT {d : ℕ} (hd : 0 < d)
    {α : Type*} [Fintype α] (W : FiniteLatticeWalk d α)
    (haper : W.StronglyAperiodic) (hmean : W.MeanZero) (hthird : W.ThirdMomentsZero)
    (x : ℕ → Fin d → ℤ)
    (hx : Tendsto (fun N => ‖FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => W.mass N (x N) / W.gaussian N (x N)) atTop (𝓝 1) := by
  sorry

end STS.Util
