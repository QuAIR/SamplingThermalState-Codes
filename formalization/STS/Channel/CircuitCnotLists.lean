-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

module

public import STS.Channel.CircuitLayout
import all STS.Channel.CircuitLayout
public import Mathlib.Data.ZMod.Basic
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Tactic

public noncomputable section

namespace STS.ThermalDriftNative

/-- Every coordinate outside all targets is untouched by the complete CNOT list. -/
lemma cnotRowAction_untargeted {n : ℕ} (addresses : List (CnotAddress n))
    (row : PhysicalBasis n) (i : Fin n)
    (hi : ∀ address ∈ addresses, i ≠ address.val.2) :
    cnotRowAction addresses row i = row i := by
  induction addresses with
  | nil => simp [cnotRowAction]
  | cons address rest ih =>
    simp only [cnotRowAction, Function.update_of_ne (hi address (by simp))]
    exact ih (fun a ha => hi a (by simp [ha]))

/-- Fan-in, fan-out and copy banks satisfy this condition: no wire is both a
control and a target anywhere in the bank. Targets may repeat. -/
def ControlsDisjointTargets {n : ℕ} (addresses : List (CnotAddress n)) : Prop :=
  ∀ a ∈ addresses, ∀ b ∈ addresses, a.val.1 ≠ b.val.2

/-- Exact arbitrary-input action of a CNOT bank; addition is in F₂. -/
lemma cnotRowAction_sum {n : ℕ} (addresses : List (CnotAddress n))
    (hdisjoint : ControlsDisjointTargets addresses) (row : PhysicalBasis n) (i : Fin n) :
    (cnotRowAction addresses row i : ZMod 2) = (row i : ZMod 2) +
      (addresses.map fun address => if address.val.2 = i then (row address.val.1 : ZMod 2) else 0).sum := by
  induction addresses generalizing i with
  | nil => simp [cnotRowAction]
  | cons address rest ih =>
    have hrest : ControlsDisjointTargets rest := by
      intro a ha b hb
      exact hdisjoint a (by simp [ha]) b (by simp [hb])
    have hcontrol : cnotRowAction rest row address.val.1 = row address.val.1 := by
      apply cnotRowAction_untargeted
      intro b hb
      exact hdisjoint address (by simp) b (by simp [hb])
    by_cases hi : i = address.val.2
    · subst i
      simp only [cnotRowAction, Function.update_self, hcontrol,
        List.map_cons, if_true, List.sum_cons]
      rw [ih hrest]
      change (row address.val.1 : ZMod 2) + ((row address.val.2 : ZMod 2) + _) = _
      abel
    · simp only [cnotRowAction, Function.update_of_ne hi, List.map_cons,
        if_neg (Ne.symm hi), List.sum_cons, zero_add]
      exact ih hrest i

end STS.ThermalDriftNative
