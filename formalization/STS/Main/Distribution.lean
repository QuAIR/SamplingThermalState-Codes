-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.Moderate
import STS.Distribution.TraceCoordinates

/-! The label-distribution theorem in finite, global, and relative forms. -/

noncomputable section

open scoped Topology
open Filter

namespace STS

/-- Label distribution, corresponding to the topic of Theorem 2.

The first conclusion is a finite-step identity for every reachable endpoint.
The second bounds the Gaussian absolute error on the entire integer lattice,
with only the parity correction in `thermalGaussianMass`. The third is the
relative limit in the moderate region. The last conclusion converts endpoints
to the unnormalized trace coordinates used in the main text.

All system parameters, weights, and the inverse temperature are fixed while
the number of steps tends to infinity. -/
theorem Theorem2 {n L : ℕ} (F : PauliFamily n L) (β : ℝ) (hβ : 0 ≤ β) :
    (∀ N : ℕ, 0 < N → ∀ x : Fin L → ℤ, Reachable L N x →
      ∃ ε : ℝ,
        |ε| ≤ (β * F.totalWeight) ^ 2 * Real.exp (2 * (β * F.totalWeight)) / N ∧
        F.endpointProbability (β * F.totalWeight / N) N x =
          (partitionFunction β (F.endpointHamiltonian N x) * F.referenceEndpointProbability N x /
            ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)) * (1 + ε)) ∧
    (∃ C : ℝ, 0 < C ∧ ∀ N : ℕ, 0 < N →
      4 * (β * F.totalWeight) * L ≤ (N : ℝ) → ∀ x : Fin L → ℤ,
        (N : ℝ) ^ ((L : ℝ) / 2) *
          |F.endpointProbability (β * F.totalWeight / N) N x - F.thermalGaussianMass β N x| ≤
          C / N) ∧
    (∀ x : ℕ → Fin L → ℤ, (∀ N, latticeParity (x N) = (N : ZMod 2)) →
      Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
        (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0) →
      Tendsto (fun N : ℕ => F.endpointProbability (β * F.totalWeight / N) N (x N) /
        F.thermalGaussianMass β N (x N)) atTop (𝓝 1)) ∧
    (∀ N : ℕ, 0 < N → ∀ w : Path L N, ∀ j : Fin L,
      traceMass ((F.label w : Operator n) * F.operator j) / F.totalWeight * N =
        (2 : ℝ) ^ n * endpoint w j) ∧
    (∀ N : ℕ, 0 < N → ∀ w : Path L N,
      F.thermalGaussianMass β N (endpoint w) =
        (2 * ((2 : ℝ) ^ n) ^ L / ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)) *
        partitionFunction β (F.label w) *
        F.paperGaussianDensity N (fun j =>
          traceMass ((F.label w : Operator n) * F.operator j) / F.totalWeight * N)) := by
  refine ⟨?_, F.physical_uniform_gaussian_bound β hβ, ?_, ?_, ?_⟩
  · intro N hN x hx
    exact F.finite_endpoint_thermal_reweighting hN hx β hβ
  · intro x hpar hx
    exact F.physical_moderate_gaussian_limit β hβ x hpar hx
  · intro N hN w j
    exact F.label_paper_trace_coordinate hN w j
  · intro N hN w
    exact F.thermalGaussianMass_paper_coordinates hN β w

end STS
