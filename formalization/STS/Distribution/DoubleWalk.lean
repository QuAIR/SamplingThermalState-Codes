-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.LatticeWalk

/-! Pairing independent increments before the even-lattice coordinate change. -/

noncomputable section

open scoped BigOperators Matrix

namespace STS.Util.FiniteLatticeWalk

variable {d : ℕ} {α : Type*} [Fintype α] (W : FiniteLatticeWalk d α)

/-- The exact one-step convolution, derived by splitting the first recorded letter. -/
lemma mass_succ (N : ℕ) (x : Fin d → ℤ) :
    W.mass (N + 1) x = ∑ a, W.weight a * W.mass N (x - W.step a) := by
  classical
  calc
    W.mass (N + 1) x = ∑ a : α, ∑ w : Fin N → α,
        if W.pathEndpoint (Fin.cons a w) = x then W.pathWeight (Fin.cons a w) else 0 := by
      unfold mass
      calc
        _ = ∑ aw : α × (Fin N → α),
            if W.pathEndpoint (Fin.cons aw.1 aw.2) = x then
              W.pathWeight (Fin.cons aw.1 aw.2) else 0 :=
          (Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (N + 1) => α)) _).symm
        _ = _ := Fintype.sum_prod_type _
    _ = _ := by
      simp only [W.pathEndpoint_cons, W.pathWeight_cons, mass,
        Finset.mul_sum, mul_ite, mul_zero, eq_sub_iff_add_eq']

/-- Two independent increments constitute one step of the even-time walk. -/
def doubleWalk : FiniteLatticeWalk d (α × α) where
  step s := W.step s.1 + W.step s.2
  weight s := W.weight s.1 * W.weight s.2
  weight_nonneg s := mul_nonneg (W.weight_nonneg s.1) (W.weight_nonneg s.2)
  sum_weight := by
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.mul_sum, W.sum_weight, mul_one]
    exact W.sum_weight

/-- Pairing can use the first and second halves: endpoint sums and reference
weights are invariant under how the independent time slots are ordered. -/
def pairPathEquiv (N : ℕ) : (Fin N → α × α) ≃ (Fin (N + N) → α) where
  toFun w := Fin.append (fun i => (w i).1) (fun i => (w i).2)
  invFun w i := (w (Fin.castAdd N i), w (Fin.natAdd N i))
  left_inv w := by
    funext i
    simp only [Fin.append_left, Fin.append_right, Prod.eta]
  right_inv w := by
    funext i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · exact Fin.append_left _ _ _
    · exact Fin.append_right _ _ _

lemma pathEndpoint_pair {N : ℕ} (w : Fin N → α × α) :
    W.pathEndpoint (pairPathEquiv N w) = W.doubleWalk.pathEndpoint w := by
  simp only [pathEndpoint, pairPathEquiv, Equiv.coe_fn_mk, doubleWalk,
    Fin.sum_univ_add, Fin.append_left, Fin.append_right, Finset.sum_add_distrib]

lemma pathWeight_pair {N : ℕ} (w : Fin N → α × α) :
    W.pathWeight (pairPathEquiv N w) = W.doubleWalk.pathWeight w := by
  simp only [pathWeight, pairPathEquiv, Equiv.coe_fn_mk, doubleWalk,
    Fin.prod_univ_add, Fin.append_left, Fin.append_right, Finset.prod_mul_distrib]

lemma doubleWalk_mass (N : ℕ) (x : Fin d → ℤ) :
    W.doubleWalk.mass N x = W.mass (2 * N) x := by
  classical
  rw [two_mul]
  have h := Equiv.sum_comp (pairPathEquiv N)
    (fun w : Fin (N + N) → α => if W.pathEndpoint w = x then W.pathWeight w else 0)
  simpa only [W.pathEndpoint_pair, W.pathWeight_pair, mass] using h

lemma sum_separated {β : Type*} [Fintype β] (f : α → ℝ) (g : β → ℝ) :
    (∑ a, ∑ b, f a * g b) = (∑ a, f a) * ∑ b, g b := by
  simp_rw [← Finset.mul_sum]
  rw [← Finset.sum_mul]

lemma doubleWalk_covariance (hmean : W.MeanZero) :
    W.doubleWalk.covariance = (2 : ℝ) • W.covariance := by
  classical
  ext i j
  simp only [covariance, doubleWalk, Fintype.sum_prod_type, Pi.add_apply, Int.cast_add,
    Matrix.smul_apply, smul_eq_mul]
  calc
    _ = (∑ a, ∑ b, (W.weight a * (W.step a i : ℝ) * (W.step a j : ℝ)) * W.weight b) +
        (∑ a, ∑ b, (W.weight a * (W.step a i : ℝ)) * (W.weight b * (W.step b j : ℝ))) +
        (∑ a, ∑ b, (W.weight a * (W.step a j : ℝ)) * (W.weight b * (W.step b i : ℝ))) +
        (∑ a, ∑ b, W.weight a * (W.weight b * (W.step b i : ℝ) * (W.step b j : ℝ))) := by
      simp only [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro a _
      apply Finset.sum_congr rfl
      intro b _
      ring
    _ = _ := by
      simp only [sum_separated, W.sum_weight, hmean i, hmean j, mul_one, one_mul, zero_mul, mul_zero,
        add_zero]
      ring

lemma doubleWalk_neg_equiv (e : α ≃ α) (hs : ∀ a, W.step (e a) = -W.step a)
    (s : α × α) :
    W.doubleWalk.step ((e.prodCongr e) s) = -W.doubleWalk.step s := by
  simp [doubleWalk, hs, add_comm]

lemma doubleWalk_weight_equiv (e : α ≃ α) (hw : ∀ a, W.weight (e a) = W.weight a)
    (s : α × α) :
    W.doubleWalk.weight ((e.prodCongr e) s) = W.doubleWalk.weight s := by
  simp [doubleWalk, hw]

lemma covariance_eq_sum_outer : W.covariance =
    ∑ a, W.weight a • Matrix.vecMulVec (fun i => (W.step a i : ℝ))
      (fun i => (W.step a i : ℝ)) := by
  ext i j
  simp only [covariance, Matrix.sum_apply, Matrix.smul_apply, Matrix.vecMulVec_apply,
    smul_eq_mul]
  apply Finset.sum_congr rfl
  intro a _
  ring

/-- Covariance transforms by congruence under a deterministic linear coordinate map. -/
lemma covariance_transform {e : ℕ} (V : FiniteLatticeWalk e α)
    (M : Matrix (Fin e) (Fin d) ℝ) (hw : ∀ a, V.weight a = W.weight a)
    (hs : ∀ a, (fun i => (V.step a i : ℝ)) = M *ᵥ (fun i => (W.step a i : ℝ))) :
    V.covariance = M * W.covariance * M.transpose := by
  rw [V.covariance_eq_sum_outer, W.covariance_eq_sum_outer]
  have hterm (a : α) : V.weight a • Matrix.vecMulVec (fun i => (V.step a i : ℝ))
      (fun i => (V.step a i : ℝ)) =
      M * (W.weight a • Matrix.vecMulVec (fun i => (W.step a i : ℝ))
        (fun i => (W.step a i : ℝ))) * M.transpose := by
    rw [hw a, hs a, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_vecMulVec,
      Matrix.vecMulVec_mul, Matrix.vecMul_transpose]
  simp_rw [hterm]
  rw [← Matrix.sum_mul, ← Matrix.mul_sum]

end STS.Util.FiniteLatticeWalk
