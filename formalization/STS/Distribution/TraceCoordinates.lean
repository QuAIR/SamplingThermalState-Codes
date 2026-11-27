-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.ThermalGaussian
import STS.Model.Label

/-! Conversion of the lattice Gaussian to the main text's trace coordinates. -/

noncomputable section

open scoped BigOperators

namespace STS.PauliFamily

variable {n L : ℕ} (F : PauliFamily n L)

/-- Gaussian density in the main text's unnormalized trace coordinates.
Its covariance is diagonal with entries `N * (2^n)^2 * p_j`. -/
def paperGaussianDensity (N : ℕ) (y : Fin L → ℝ) : ℝ :=
  Real.exp (-(∑ j, (y j / (2 : ℝ) ^ n) ^ 2 / F.axisProbability j) / (2 * N)) /
    ((2 * Real.pi * N) ^ ((L : ℝ) / 2) * Real.sqrt (∏ j, F.axisProbability j) *
      ((2 : ℝ) ^ n) ^ L)

/-- Scaling a continuous density contributes the coordinate Jacobian. -/
lemma paperGaussianDensity_scaled (N : ℕ) (x : Fin L → ℤ) :
    F.referenceWalk.gaussian N x = ((2 : ℝ) ^ n) ^ L *
      F.paperGaussianDensity N (fun j => (2 : ℝ) ^ n * (x j : ℝ)) := by
  rw [F.referenceWalk_gaussian, paperGaussianDensity]
  simp only [mul_div_cancel_left₀ _ (show (2 : ℝ) ^ n ≠ 0 by positivity)]
  field_simp

/-- Exact transformation for a sampled label. Parity contributes a factor two;
the remaining multiplier is independent of the endpoint. -/
lemma thermalGaussianMass_paper_coordinates {N : ℕ} (hN : 0 < N) (β : ℝ) (w : Path L N) :
    F.thermalGaussianMass β N (endpoint w) =
      (2 * ((2 : ℝ) ^ n) ^ L / ((2 : ℝ) ^ n * Real.cosh (β * F.totalWeight / N) ^ N)) *
      partitionFunction β (F.label w) *
      F.paperGaussianDensity N (fun j =>
        traceMass ((F.label w : Operator n) * F.operator j) / F.totalWeight * N) := by
  simp only [F.label_paper_trace_coordinate hN]
  rw [thermalGaussianMass, gaussianMass, if_pos (latticeParity_endpoint w),
    F.paperGaussianDensity_scaled, ← F.label_eq_endpointHamiltonian]
  ring

end STS.PauliFamily
