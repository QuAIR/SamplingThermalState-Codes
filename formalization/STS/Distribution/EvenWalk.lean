-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import STS.Distribution.DoubleWalk
import STS.Distribution.ParityLattice
import Mathlib.Analysis.CStarAlgebra.Matrix

/-! The aperiodic walk obtained by pairing steps and coordinatizing the even lattice. -/

noncomputable section

open scoped BigOperators

namespace STS.Util.FiniteLatticeWalk

variable {d : ℕ} {α : Type*} [Fintype α] (W : FiniteLatticeWalk d α)

/-- Explicit axis letters and a holding letter give the precise `P_d^*` condition. -/
lemma stronglyAperiodic_of_axis_letters (hpos : ∀ a, 0 < W.weight a)
    (axis : Step d → α) (haxis : ∀ s, W.step (axis s) = stepVector s)
    (hold : α) (hhold : W.step hold = 0) : W.StronglyAperiodic := by
  intro x
  let l := (endpointWord x).map axis
  have hl : (l.map W.step).sum = x := by
    dsimp [l]
    rw [List.map_map]
    have hm : W.step ∘ axis = stepVector := funext haxis
    rw [hm]
    exact endpointWord_sum x
  refine ⟨l.length, ?_⟩
  intro N hN
  let v := l ++ List.replicate (N - l.length) hold
  have hvlen : v.length = N := by simp [v, Nat.add_sub_of_le hN]
  have hvend : W.pathEndpoint v.get = x := by
    rw [W.pathEndpoint_get]
    simp only [v, List.map_append, List.sum_append, List.map_replicate, List.sum_replicate,
      hhold, nsmul_zero, add_zero, hl]
  have hp := W.mass_pos_of_path v.get (fun _ => hpos _)
  rwa [hvend, hvlen] at hp

end STS.Util.FiniteLatticeWalk

namespace STS.PauliFamily

open Distribution.ParityLattice

variable {n k : ℕ} (F : PauliFamily n (k + 1))

lemma stepPair_even (s : Step (k + 1) × Step (k + 1)) :
    EvenPoint (stepVector s.1 + stepVector s.2) := by
  apply (even_iff_mod_two _).mpr
  simp only [Pi.add_apply, Int.cast_add, Finset.sum_add_distrib]
  change latticeParity (stepVector s.1) + latticeParity (stepVector s.2) = 0
  rw [latticeParity_stepVector, latticeParity_stepVector]
  decide

def evenWalk : Util.FiniteLatticeWalk (k + 1) (Step (k + 1) × Step (k + 1)) :=
  { F.referenceWalk.doubleWalk with
    step := fun s => halve (stepVector s.1 + stepVector s.2) }

lemma evenWalk_weight_pos (s : Step (k + 1) × Step (k + 1)) : 0 < F.evenWalk.weight s :=
  mul_pos (F.referenceStepProbability_pos s.1) (F.referenceStepProbability_pos s.2)

lemma evenWalk_step_flip (s : Step (k + 1) × Step (k + 1)) :
    F.evenWalk.step (((flipStep (k + 1)).prodCongr (flipStep (k + 1))) s) =
      -F.evenWalk.step s := by
  change halve (stepVector (flipStep (k + 1) s.1) + stepVector (flipStep (k + 1) s.2)) =
    -halve (stepVector s.1 + stepVector s.2)
  rw [stepVector_flip, stepVector_flip, ← neg_add]
  exact halve_neg (stepPair_even s)

lemma evenWalk_weight_flip (s : Step (k + 1) × Step (k + 1)) :
    F.evenWalk.weight (((flipStep (k + 1)).prodCongr (flipStep (k + 1))) s) =
      F.evenWalk.weight s := rfl

lemma evenWalk_meanZero : F.evenWalk.MeanZero :=
  F.evenWalk.meanZero_of_equiv ((flipStep (k + 1)).prodCongr (flipStep (k + 1)))
    F.evenWalk_weight_flip F.evenWalk_step_flip

lemma evenWalk_thirdMomentsZero : F.evenWalk.ThirdMomentsZero :=
  F.evenWalk.thirdMomentsZero_of_equiv ((flipStep (k + 1)).prodCongr (flipStep (k + 1)))
    F.evenWalk_weight_flip F.evenWalk_step_flip

lemma evenWalk_covariance :
    F.evenWalk.covariance = (2 : ℝ) •
      (M k * Matrix.diagonal F.axisProbability * (M k).transpose) := by
  have h := F.referenceWalk.doubleWalk.covariance_transform F.evenWalk (M k)
    (fun _ => rfl) (fun s => cast_halve _ (stepPair_even s))
  rw [F.referenceWalk.doubleWalk_covariance F.referenceWalk_meanZero,
    F.referenceWalk_covariance, Matrix.mul_smul, Matrix.smul_mul] at h
  exact h

lemma lift_evenWalk_pathEndpoint {N : ℕ}
    (w : Fin N → Step (k + 1) × Step (k + 1)) :
    lift (F.evenWalk.pathEndpoint w) = F.referenceWalk.doubleWalk.pathEndpoint w := by
  induction N with
  | zero =>
      funext i
      refine Fin.cases ?_ (fun j => ?_) i <;>
        simp [Util.FiniteLatticeWalk.pathEndpoint, lift, Fin.tail]
  | succ N ih =>
      rw [show w = Fin.cons (w 0) (Fin.tail w) from (Fin.cons_self_tail w).symm]
      rw [F.evenWalk.pathEndpoint_cons, F.referenceWalk.doubleWalk.pathEndpoint_cons, lift_add, ih]
      change lift (halve (stepVector (w 0).1 + stepVector (w 0).2)) + _ =
        (stepVector (w 0).1 + stepVector (w 0).2) + _
      rw [lift_halve _ (stepPair_even (w 0))]

lemma evenWalk_mass_lift (N : ℕ) (z : Fin (k + 1) → ℤ) :
    F.evenWalk.mass N z = F.referenceWalk.doubleWalk.mass N (lift z) := by
  classical
  unfold Util.FiniteLatticeWalk.mass
  apply Finset.sum_congr rfl
  intro w _
  have he : F.evenWalk.pathEndpoint w = z ↔
      F.referenceWalk.doubleWalk.pathEndpoint w = lift z := by
    rw [← F.lift_evenWalk_pathEndpoint]
    exact (lift_injective k).eq_iff.symm
  simp only [he]
  rfl

lemma evenWalk_mass_halve (N : ℕ) (x : Fin (k + 1) → ℤ) (hx : EvenPoint x) :
    F.evenWalk.mass N (halve x) = F.referenceEndpointProbability (2 * N) x := by
  rw [F.evenWalk_mass_lift, lift_halve x hx, F.referenceWalk.doubleWalk_mass,
    F.referenceWalk_mass]

/-- A pair that becomes one chosen positive or negative coordinate unit after halving. -/
def axisPair (s : Step (k + 1)) : Step (k + 1) × Step (k + 1) :=
  ((0, if s.1 = 0 then s.2 else !s.2), s)

def holdingPair (k : ℕ) : Step (k + 1) × Step (k + 1) := ((0, true), (0, false))

lemma evenWalk_axisPair (s : Step (k + 1)) : F.evenWalk.step (axisPair s) = stepVector s := by
  rcases s with ⟨j, m⟩
  funext i
  refine Fin.cases ?_ (fun j => ?_) j
  · cases m <;> refine Fin.cases ?_ (fun i => ?_) i <;>
      simp [evenWalk, axisPair, halve, stepVector, Fin.tail, Fin.sum_univ_succ, eq_comm]
  · cases m <;> refine Fin.cases ?_ (fun i => ?_) i <;>
      simp [evenWalk, axisPair, halve, stepVector, Fin.tail, Fin.sum_univ_succ, eq_comm]

lemma evenWalk_holdingPair : F.evenWalk.step (holdingPair k) = 0 := by
  funext i
  refine Fin.cases ?_ (fun i => ?_) i <;>
    simp [evenWalk, holdingPair, halve, stepVector, Fin.tail, Fin.sum_univ_succ, eq_comm]

lemma evenWalk_stronglyAperiodic : F.evenWalk.StronglyAperiodic :=
  F.evenWalk.stronglyAperiodic_of_axis_letters F.evenWalk_weight_pos axisPair
    F.evenWalk_axisPair (holdingPair k) F.evenWalk_holdingPair

end STS.PauliFamily

namespace STS.Distribution.ParityLattice

open Filter
open scoped Topology

lemma norm_realVector_halve_le {k : ℕ} (x : Fin (k + 1) → ℤ) (hx : EvenPoint x) :
    ‖Util.FiniteLatticeWalk.realVector (halve x)‖ ≤
      ‖Matrix.toEuclideanCLM (n := Fin (k + 1)) (𝕜 := ℝ) (M k)‖ *
        ‖Util.FiniteLatticeWalk.realVector x‖ := by
  have hvec : Util.FiniteLatticeWalk.realVector (halve x) =
      Matrix.toEuclideanCLM (n := Fin (k + 1)) (𝕜 := ℝ) (M k)
        (Util.FiniteLatticeWalk.realVector x) := by
    apply WithLp.ofLp_injective 2
    simpa only [Util.FiniteLatticeWalk.realVector, WithLp.ofLp_toLp,
      Matrix.ofLp_toEuclideanCLM] using cast_halve x hx
  rw [hvec]
  exact ContinuousLinearMap.le_opNorm _ _

lemma moderate_halve {k : ℕ} (x : ℕ → Fin (k + 1) → ℤ)
    (heven : ∀ N, EvenPoint (x N))
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (halve (x N))‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0) := by
  let C := ‖Matrix.toEuclideanCLM (n := Fin (k + 1)) (𝕜 := ℝ) (M k)‖
  have hbound : ∀ N, ‖Util.FiniteLatticeWalk.realVector (halve (x N))‖ /
      (N : ℝ) ^ (3 / 4 : ℝ) ≤ C * (‖Util.FiniteLatticeWalk.realVector (x N)‖ /
        (N : ℝ) ^ (3 / 4 : ℝ)) := by
    intro N
    simpa [C, mul_div_assoc] using div_le_div_of_nonneg_right
      (norm_realVector_halve_le (x N) (heven N))
      (Real.rpow_nonneg (Nat.cast_nonneg N) (3 / 4 : ℝ))
  have hlim : Tendsto (fun N => C * (‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ))) atTop (𝓝 0) := by
    simpa using tendsto_const_nhds.mul hx
  exact squeeze_zero (fun N => by positivity) hbound hlim

end STS.Distribution.ParityLattice

namespace STS.PauliFamily

open Filter Distribution.ParityLattice
open scoped Topology

variable {n k : ℕ} (F : PauliFamily n (k + 1))

/-- Moderate-deviation relative local CLT on the even-time lattice. -/
lemma referenceWalk_moderate_even (x : ℕ → Fin (k + 1) → ℤ)
    (heven : ∀ N, EvenPoint (x N))
    (hx : Tendsto (fun N => ‖Util.FiniteLatticeWalk.realVector (x N)‖ /
      (N : ℝ) ^ (3 / 4 : ℝ)) atTop (𝓝 0)) :
    Tendsto (fun N => F.referenceEndpointProbability (2 * N) (x N) /
      (2 * F.referenceWalk.gaussian (2 * N) (x N))) atTop (𝓝 1) := by
  have h := Util.lawlerLimic_moderateLocalCLT (Nat.succ_pos k) F.evenWalk
    F.evenWalk_stronglyAperiodic F.evenWalk_meanZero F.evenWalk_thirdMomentsZero
    (fun N => halve (x N)) (moderate_halve x heven hx)
  apply h.congr'
  filter_upwards [eventually_gt_atTop 0] with N hN
  rw [F.evenWalk_mass_halve N (x N) (heven N),
    paired_walk_gaussian F.referenceWalk F.evenWalk F.axisProbability F.axisProbability_pos
      F.referenceWalk_covariance F.evenWalk_covariance hN (x N) (heven N)]

end STS.PauliFamily
