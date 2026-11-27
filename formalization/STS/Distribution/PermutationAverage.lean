-- Copyright 2026 QuAIR team.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib.Analysis.Normed.Algebra.Exponential
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Ring.Basic
import Mathlib.Data.Fintype.CardEmbedding
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.List.OfFn
import Mathlib.Data.List.Nodup
import Mathlib.Data.List.Sublists
import Mathlib.Algebra.BigOperators.Ring.List
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Tactic

/-!
# Finite ingredients for permutation-averaged exponential products

The order of a product is retained throughout: the factors need not commute.
The collision estimate counts repeated step indices, even when two different
indices happen to carry the same algebra element.
-/

namespace STS.Distribution.PermutationAverage

open scoped BigOperators

noncomputable section

/-- The product in increasing order of the finite index. -/
def orderedProduct {A : Type*} [Monoid A] {N : ℕ} (f : Fin N → A) : A :=
  (List.ofFn f).prod

@[simp]
theorem orderedProduct_zero {A : Type*} [Monoid A] (f : Fin 0 → A) :
    orderedProduct f = 1 := by
  simp [orderedProduct]

theorem orderedProduct_succ {A : Type*} [Monoid A] {N : ℕ} (f : Fin (N + 1) → A) :
    orderedProduct f = f 0 * orderedProduct (fun i : Fin N => f i.succ) := by
  simp [orderedProduct, List.ofFn_succ]

/-- A word in an indexed family, retaining the order of its letters. -/
def word {A : Type*} [Monoid A] {N r : ℕ} (B : Fin N → A) (f : Fin r → Fin N) : A :=
  orderedProduct (fun k => B (f k))

theorem word_cons {A : Type*} [Monoid A] {N r : ℕ}
    (B : Fin N → A) (i : Fin N) (f : Fin r → Fin N) :
    word B (Fin.cons i f) = B i * word B f := by
  simp [word, orderedProduct_succ]

/-- Splitting a word into its first letter and its remaining letters. -/
theorem sum_words_succ {A : Type*} [Semiring A] {N r : ℕ} (B : Fin N → A) :
    (∑ f : Fin (r + 1) → Fin N, word B f) =
      (∑ i, B i) * ∑ f : Fin r → Fin N, word B f := by
  classical
  calc
    (∑ f : Fin (r + 1) → Fin N, word B f) =
        ∑ a : Fin N × (Fin r → Fin N), word B (Fin.cons a.1 a.2) := by
      exact ((Fin.consEquiv (fun _ : Fin (r + 1) => Fin N)).sum_comp (word B)).symm
    _ = ∑ i : Fin N, ∑ f : Fin r → Fin N, B i * word B f := by
      rw [Fintype.sum_prod_type]
      simp only [word_cons]
    _ = (∑ i, B i) * ∑ f : Fin r → Fin N, word B f := by
      simp_rw [← Finset.mul_sum]
      rw [← Finset.sum_mul]

/-- The power of a finite sum expands into ordered, possibly repeated words. -/
theorem sum_words_eq_pow {A : Type*} [Semiring A] {N : ℕ} (B : Fin N → A) (r : ℕ) :
    (∑ f : Fin r → Fin N, word B f) = (∑ i, B i) ^ r := by
  classical
  induction r with
  | zero => simp [word]
  | succ r ih => rw [sum_words_succ, ih, pow_succ']

theorem orderedProduct_smul {A : Type*} [Ring A] [Algebra ℝ A]
    {N : ℕ} (t : ℝ) (f : Fin N → A) :
    orderedProduct (fun k => t • f k) = t ^ N • orderedProduct f := by
  induction N with
  | zero => simp
  | succ N ih =>
      rw [orderedProduct_succ, ih, orderedProduct_succ, smul_mul_smul_comm, pow_succ']

theorem norm_orderedProduct_le_one {A : Type*} [NormedRing A] [NormOneClass A]
    {N : ℕ} (f : Fin N → A) (hf : ∀ i, ‖f i‖ ≤ 1) :
    ‖orderedProduct f‖ ≤ 1 := by
  induction N with
  | zero => simp
  | succ N ih =>
      rw [orderedProduct_succ]
      exact (norm_mul_le _ _).trans
        (by
          simpa using mul_le_mul (hf 0) (ih (fun i => f i.succ) (fun i => hf i.succ))
            (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 1))

theorem norm_word_le_one {A : Type*} [NormedRing A] [NormOneClass A]
    {N r : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (f : Fin r → Fin N) :
    ‖word B f‖ ≤ 1 :=
  norm_orderedProduct_le_one _ (fun k => hB (f k))

/-- The uniform average on a finite type, with the empty average defined as zero. -/
def finiteAverage {ι A : Type*} [Fintype ι] [AddCommGroup A] [Module ℝ A]
    (f : ι → A) : A :=
  (Fintype.card ι : ℝ)⁻¹ • ∑ i, f i

theorem finiteAverage_comp_equiv {ι κ A : Type*} [Fintype ι] [Fintype κ]
    [AddCommGroup A] [Module ℝ A] (e : ι ≃ κ) (f : κ → A) :
    finiteAverage (fun i => f (e i)) = finiteAverage f := by
  classical
  unfold finiteAverage
  rw [Fintype.card_congr e, e.sum_comp]

theorem finiteAverage_const {ι A : Type*} [Fintype ι] [Nonempty ι]
    [AddCommGroup A] [Module ℝ A] (a : A) :
    finiteAverage (fun _ : ι => a) = a := by
  classical
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  simp only [finiteAverage, Finset.sum_const, Finset.card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul, inv_mul_cancel₀ hcard, one_smul]

theorem finiteAverage_sub {ι A : Type*} [Fintype ι]
    [AddCommGroup A] [Module ℝ A] (f g : ι → A) :
    finiteAverage (fun i => f i - g i) = finiteAverage f - finiteAverage g := by
  classical
  simp [finiteAverage, Finset.sum_sub_distrib, smul_sub]

theorem finiteAverage_add {ι A : Type*} [Fintype ι]
    [AddCommGroup A] [Module ℝ A] (f g : ι → A) :
    finiteAverage (fun i => f i + g i) = finiteAverage f + finiteAverage g := by
  classical
  simp [finiteAverage, Finset.sum_add_distrib, smul_add]

theorem finiteAverage_smul {ι A : Type*} [Fintype ι]
    [AddCommGroup A] [Module ℝ A] (t : ℝ) (f : ι → A) :
    finiteAverage (fun i => t • f i) = t • finiteAverage f := by
  classical
  simp only [finiteAverage, ← Finset.smul_sum]
  exact smul_comm _ _ _

theorem finiteAverage_list_sum {ι κ A : Type*} [Fintype ι]
    [AddCommGroup A] [Module ℝ A] (l : List κ) (f : ι → κ → A) :
    finiteAverage (fun i => (l.map (f i)).sum) =
      (l.map (fun j => finiteAverage (fun i => f i j))).sum := by
  induction l with
  | nil => simp [finiteAverage]
  | cons a l ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [finiteAverage_add, ih]

theorem finiteAverage_comm {ι κ A : Type*} [Fintype ι] [Fintype κ]
    [AddCommGroup A] [Module ℝ A] (f : ι → κ → A) :
    finiteAverage (fun i => finiteAverage (fun j => f i j)) =
      finiteAverage (fun j => finiteAverage (fun i => f i j)) := by
  classical
  simp only [finiteAverage, Finset.smul_sum, smul_smul]
  rw [Finset.sum_comm]
  simp only [mul_comm ((Fintype.card ι : ℝ)⁻¹) ((Fintype.card κ : ℝ)⁻¹)]

theorem norm_finiteAverage_le {ι A : Type*} [Fintype ι] [Nonempty ι]
    [NormedAddCommGroup A] [NormedSpace ℝ A]
    (f : ι → A) (C : ℝ) (hf : ∀ i, ‖f i‖ ≤ C) :
    ‖finiteAverage f‖ ≤ C := by
  classical
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have hnonneg : (0 : ℝ) ≤ (Fintype.card ι : ℝ)⁻¹ := by positivity
  calc
    ‖finiteAverage f‖ = (Fintype.card ι : ℝ)⁻¹ * ‖∑ i, f i‖ := by
      rw [finiteAverage, norm_smul, Real.norm_eq_abs, abs_of_nonneg hnonneg]
    _ ≤ (Fintype.card ι : ℝ)⁻¹ * ∑ i, ‖f i‖ :=
      mul_le_mul_of_nonneg_left (norm_sum_le _ _) hnonneg
    _ ≤ (Fintype.card ι : ℝ)⁻¹ * ∑ _ : ι, C :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum (fun i _ => hf i)) hnonneg
    _ = C := by
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rw [← mul_assoc, inv_mul_cancel₀ hcard, one_mul]

theorem norm_finiteAverage_sub_le {ι A : Type*} [Fintype ι] [Nonempty ι]
    [NormedAddCommGroup A] [NormedSpace ℝ A]
    (f : ι → A) (a : A) (C : ℝ) (hf : ∀ i, ‖f i - a‖ ≤ C) :
    ‖finiteAverage f - a‖ ≤ C := by
  rw [← finiteAverage_const (ι := ι) a, ← finiteAverage_sub]
  exact norm_finiteAverage_le _ C hf

/-- Uniform average of ordered products after permuting the index set. -/
def averageProduct {A : Type*} [Ring A] [Algebra ℝ A] {N : ℕ} (B : Fin N → A) : A :=
  finiteAverage (fun π : Equiv.Perm (Fin N) => orderedProduct (fun k => B (π k)))

/-- Permuting the codomain acts bijectively on ordered injective words. -/
def embeddingPermutation {N r : ℕ} (π : Equiv.Perm (Fin N)) :
    (Fin r ↪ Fin N) ≃ (Fin r ↪ Fin N) where
  toFun u := u.trans π.toEmbedding
  invFun u := u.trans π.symm.toEmbedding
  left_inv u := by ext i; simp
  right_inv u := by ext i; simp

@[simp]
theorem embeddingPermutation_apply {N r : ℕ} (π : Equiv.Perm (Fin N))
    (u : Fin r ↪ Fin N) (i : Fin r) :
    embeddingPermutation π u i = π (u i) := rfl

/-- Right composition is a bijection on the finite permutation group. -/
def rightPermutation {N : ℕ} (σ : Equiv.Perm (Fin N)) :
    Equiv.Perm (Equiv.Perm (Fin N)) where
  toFun π := σ.trans π
  invFun π := σ.symm.trans π
  left_inv π := by ext i; simp
  right_inv π := by ext i; simp

theorem injection_average_independent {A : Type*} [AddCommGroup A] [Module ℝ A]
    {N r : ℕ} (F : (Fin r ↪ Fin N) → A) (u v : Fin r ↪ Fin N) :
    finiteAverage (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π u)) =
      finiteAverage (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π v)) := by
  classical
  obtain ⟨σ, hσ⟩ := Equiv.Perm.exists_extending_pair u v u.injective v.injective
  have h := finiteAverage_comp_equiv (rightPermutation σ)
    (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π u))
  apply Eq.trans h.symm
  apply congrArg finiteAverage
  funext π
  apply congrArg F
  apply DFunLike.ext
  intro i
  exact congrArg π (hσ i)

/-- A fixed injective word becomes uniform over all injective words under a
uniform permutation of the ambient index set. No matrix values are compared. -/
theorem injection_average_eq {A : Type*} [AddCommGroup A] [Module ℝ A]
    {N r : ℕ} (F : (Fin r ↪ Fin N) → A) (u : Fin r ↪ Fin N) :
    finiteAverage (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π u)) =
      finiteAverage F := by
  classical
  letI : Nonempty (Fin r ↪ Fin N) := ⟨u⟩
  calc
    finiteAverage (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π u)) =
        finiteAverage (fun v : Fin r ↪ Fin N =>
          finiteAverage (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π v))) := by
      rw [← finiteAverage_const (ι := Fin r ↪ Fin N)
        (finiteAverage (fun π : Equiv.Perm (Fin N) => F (embeddingPermutation π u)))]
      apply congrArg finiteAverage
      funext v
      exact injection_average_independent F u v
    _ = finiteAverage (fun π : Equiv.Perm (Fin N) =>
        finiteAverage (fun v : Fin r ↪ Fin N => F (embeddingPermutation π v))) :=
      finiteAverage_comm _
    _ = finiteAverage (fun _ : Equiv.Perm (Fin N) => finiteAverage F) := by
      apply congrArg finiteAverage
      funext π
      exact finiteAverage_comp_equiv (embeddingPermutation π) F
    _ = finiteAverage F := finiteAverage_const _

/-- A finite product of `1+a` expands over ordered sublists, without commuting
any factors. The prime records the convenient recursive enumeration. -/
theorem prod_one_add_eq_sum_sublists {ι A : Type*} [Semiring A]
    (l : List ι) (f : ι → A) :
    (l.map (fun i => 1 + f i)).prod =
      (l.sublists'.map (fun s => (s.map f).prod)).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
      simp only [List.map_cons, List.prod_cons, List.sublists'_cons, List.map_append,
        List.sum_append, List.map_map, Function.comp_def, List.map_cons, List.prod_cons]
      rw [ih, List.sum_map_mul_left, add_mul, one_mul]

theorem word_get {A : Type*} [Monoid A] {N : ℕ}
    (B : Fin N → A) (l : List (Fin N)) :
    word B l.get = (l.map B).prod := by
  unfold word orderedProduct
  change (List.ofFn (B ∘ l.get)).prod = (l.map B).prod
  rw [← List.map_ofFn, List.ofFn_get]

/-- Every fixed list of distinct step indices has the same permutation average
as all ordered injections of the same length. -/
theorem average_list_product {A : Type*} [Ring A] [Algebra ℝ A] {N : ℕ}
    (B : Fin N → A) (l : List (Fin N)) (hl : l.Nodup) :
    finiteAverage (fun π : Equiv.Perm (Fin N) => (l.map (fun i => B (π i))).prod) =
      finiteAverage (fun u : Fin l.length ↪ Fin N => word B u) := by
  let u : Fin l.length ↪ Fin N := ⟨l.get, hl.injective_get⟩
  calc
    finiteAverage (fun π : Equiv.Perm (Fin N) => (l.map (fun i => B (π i))).prod) =
        finiteAverage (fun π : Equiv.Perm (Fin N) => word B (embeddingPermutation π u)) := by
      apply congrArg finiteAverage
      funext π
      exact (word_get (fun i => B (π i)) l).symm
    _ = finiteAverage (fun v : Fin l.length ↪ Fin N => word B v) :=
      injection_average_eq (fun v : Fin l.length ↪ Fin N => word B v) u

theorem list_product_map_smul {ι A : Type*} [Ring A] [Algebra ℝ A]
    (t : ℝ) (l : List ι) (B : ι → A) :
    (l.map (fun i => t • B i)).prod = t ^ l.length • (l.map B).prod := by
  simpa only [List.map_map, List.length_map, Function.comp_def] using
    (List.smul_prod (l.map B) t).symm

theorem sum_map_flatMap {ι κ A : Type*} [AddCommMonoid A]
    (l : List ι) (g : ι → List κ) (f : κ → A) :
    ((l.flatMap g).map f).sum = (l.map (fun i => ((g i).map f).sum)).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [List.map_append, List.sum_append, ih]

/-- Ordered sublists can be grouped by length; their number is a binomial coefficient. -/
theorem sum_sublists_by_length {ι A : Type*} [AddCommMonoid A]
    (l : List ι) (g : ℕ → A) :
    (l.sublists'.map (fun s => g s.length)).sum =
      ((List.range (l.length + 1)).map (fun r => l.length.choose r • g r)).sum := by
  have hp := (List.range_bind_sublistsLen_perm l).map (fun s => g s.length)
  calc
    (l.sublists'.map (fun s => g s.length)).sum =
        (((List.range (l.length + 1)).flatMap (fun r => l.sublistsLen r)).map
          (fun s => g s.length)).sum := hp.sum_eq.symm
    _ = ((List.range (l.length + 1)).map
        (fun r => ((l.sublistsLen r).map (fun s => g s.length)).sum)).sum :=
      sum_map_flatMap _ _ _
    _ = ((List.range (l.length + 1)).map (fun r => l.length.choose r • g r)).sum := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro r _
      calc
        ((l.sublistsLen r).map (fun s => g s.length)).sum =
            ((l.sublistsLen r).map (fun _ => g r)).sum := by
          apply congrArg List.sum
          apply List.map_congr_left
          intro s hs
          rw [List.length_of_sublistsLen hs]
        _ = l.length.choose r • g r := by simp [List.length_sublistsLen]

/-- The averaged Euler product grouped by the number of selected factors. -/
theorem averageEuler_eq_lengthSum {A : Type*} [Ring A] [Algebra ℝ A]
    {N : ℕ} (B : Fin N → A) (t : ℝ) :
    averageProduct (fun i => 1 + t • B i) =
      ((List.range (N + 1)).map (fun r => N.choose r •
        (t ^ r • finiteAverage (fun u : Fin r ↪ Fin N => word B u)))).sum := by
  classical
  unfold averageProduct orderedProduct
  simp only [List.ofFn_eq_map]
  simp_rw [prod_one_add_eq_sum_sublists]
  rw [finiteAverage_list_sum]
  calc
    _ = ((List.finRange N).sublists'.map (fun s => t ^ s.length •
        finiteAverage (fun u : Fin s.length ↪ Fin N => word B u))).sum := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro s hs
      have hsub : List.Sublist s (List.finRange N) := List.mem_sublists'.mp hs
      have hnodup : s.Nodup := (List.nodup_finRange N).sublist hsub
      simp_rw [list_product_map_smul]
      rw [finiteAverage_smul, average_list_product B s hnodup]
    _ = ((List.range (N + 1)).map (fun r => N.choose r •
        (t ^ r • finiteAverage (fun u : Fin r ↪ Fin N => word B u)))).sum := by
      simpa only [List.length_finRange] using
        sum_sublists_by_length (List.finRange N)
          (fun r => t ^ r • finiteAverage (fun u : Fin r ↪ Fin N => word B u))

/-- The binomial number of position subsets cancels the injection-average
normalizer to the exponential coefficient `1/r!`. -/
theorem choose_smul_injectionAverage {A : Type*} [AddCommGroup A] [Module ℝ A]
    {N r : ℕ} (hr : r ≤ N) (F : (Fin r ↪ Fin N) → A) :
    N.choose r • finiteAverage F = (r.factorial : ℝ)⁻¹ • ∑ u, F u := by
  classical
  have hc : (N.choose r : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos hr).ne'
  rw [finiteAverage, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  congr 1
  simp only [Fintype.card_embedding_eq, Fintype.card_fin]
  rw [Nat.descFactorial_eq_factorial_mul_choose, Nat.cast_mul, mul_inv_rev,
    ← mul_assoc, mul_inv_cancel₀ hc, one_mul]

theorem sum_map_range {A : Type*} [AddCommMonoid A] (f : ℕ → A) (n : ℕ) :
    ((List.range n).map f).sum = ∑ r ∈ Finset.range n, f r := by
  induction n with
  | zero => simp
  | succ n ih =>
      simp [List.range_succ, List.map_append, List.sum_append, Finset.sum_range_succ, ih]

/-- Exact noncommutative Euler-average coefficients. -/
theorem averageEuler_eq {A : Type*} [Ring A] [Algebra ℝ A]
    {N : ℕ} (B : Fin N → A) (t : ℝ) :
    averageProduct (fun i => 1 + t • B i) =
      ∑ r ∈ Finset.range (N + 1),
        (t ^ r / (r.factorial : ℝ)) • ∑ u : Fin r ↪ Fin N, word B u := by
  classical
  rw [averageEuler_eq_lengthSum, sum_map_range]
  apply Finset.sum_congr rfl
  intro r hr
  have hrN : r ≤ N := by simpa using Nat.le_of_lt_succ (Finset.mem_range.mp hr)
  rw [smul_comm, choose_smul_injectionAverage hrN, smul_smul, div_eq_mul_inv]

/-- Packaging an injective function as an embedding does not alter its word. -/
def injectiveWordEquiv (N r : ℕ) :
    {f : Fin r → Fin N // Function.Injective f} ≃ (Fin r ↪ Fin N) where
  toFun f := ⟨f.val, f.property⟩
  invFun u := ⟨u, u.injective⟩
  left_inv _ := rfl
  right_inv _ := rfl

theorem card_injective_words (N r : ℕ) :
    Fintype.card {f : Fin r → Fin N // Function.Injective f} = N.descFactorial r := by
  rw [Fintype.card_congr (injectiveWordEquiv N r)]
  simp

theorem card_noninjective_words (N r : ℕ) :
    Fintype.card {f : Fin r → Fin N // ¬Function.Injective f} =
      N ^ r - N.descFactorial r := by
  classical
  rw [Fintype.card_subtype_compl, card_injective_words]
  simp

theorem sum_injective_words {A : Type*} [Semiring A] {N r : ℕ} (B : Fin N → A) :
    (∑ f : {f : Fin r → Fin N // Function.Injective f}, word B f.val) =
      ∑ u : Fin r ↪ Fin N, word B u := by
  classical
  exact Fintype.sum_equiv (injectiveWordEquiv N r) _ _ (fun _ => rfl)

/-- Only the noninjective words separate a power from its injective-word sum. -/
theorem pow_sub_injective_sum {A : Type*} [Ring A] {N : ℕ} (B : Fin N → A) (r : ℕ) :
    (∑ i, B i) ^ r - (∑ u : Fin r ↪ Fin N, word B u) =
      ∑ f : {f : Fin r → Fin N // ¬Function.Injective f}, word B f.val := by
  classical
  have hs := Fintype.sum_subtype_add_sum_subtype
    (fun f : Fin r → Fin N => Function.Injective f) (word B)
  rw [sum_injective_words, sum_words_eq_pow] at hs
  rw [← hs]
  abel

theorem norm_pow_sub_injective_sum_le {A : Type*} [NormedRing A] [NormOneClass A]
    {N : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (r : ℕ) :
    ‖(∑ i, B i) ^ r - (∑ u : Fin r ↪ Fin N, word B u)‖ ≤
      (N : ℝ) ^ r - (N.descFactorial r : ℝ) := by
  classical
  rw [pow_sub_injective_sum]
  calc
    ‖∑ f : {f : Fin r → Fin N // ¬Function.Injective f}, word B f.val‖ ≤
        ∑ _ : {f : Fin r → Fin N // ¬Function.Injective f}, (1 : ℝ) :=
      (norm_sum_le _ _).trans (Finset.sum_le_sum (fun f _ => norm_word_le_one B hB f.val))
    _ = (N : ℝ) ^ r - (N.descFactorial r : ℝ) := by
      simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
        card_noninjective_words, Nat.cast_sub (Nat.descFactorial_le_pow N r), Nat.cast_pow]

/-- A descending factorial loses at most the next index count at each step. -/
theorem descFactorial_step_lower_bound (N r : ℕ) :
    ((N : ℝ) - (r : ℝ)) * (N.descFactorial r : ℝ) ≤
      (N.descFactorial (r + 1) : ℝ) := by
  by_cases h : r ≤ N
  · rw [Nat.descFactorial_succ, Nat.cast_mul, Nat.cast_sub h]
  · have hle : (N : ℝ) ≤ r := by exact_mod_cast (Nat.le_of_lt (Nat.lt_of_not_ge h))
    exact (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hle) (Nat.cast_nonneg _)).trans
      (Nat.cast_nonneg _)

/-- Birthday collision bound, in a shifted form without truncated exponents. -/
theorem collision_count_le (N r : ℕ) :
    (N : ℝ) ^ (r + 1) - (N.descFactorial (r + 1) : ℝ) ≤
      (r : ℝ) * ((r : ℝ) + 1) / 2 * (N : ℝ) ^ r := by
  induction r with
  | zero => simp
  | succ r ih =>
      have hstep := descFactorial_step_lower_bound N (r + 1)
      have hdesc : (N.descFactorial (r + 1) : ℝ) ≤ (N : ℝ) ^ (r + 1) := by
        exact_mod_cast Nat.descFactorial_le_pow N (r + 1)
      have hmul := mul_le_mul_of_nonneg_left ih (Nat.cast_nonneg N : (0 : ℝ) ≤ N)
      have hmuldesc := mul_le_mul_of_nonneg_left hdesc
        (show (0 : ℝ) ≤ ((r + 1 : ℕ) : ℝ) by positivity)
      simp only [Nat.cast_add, Nat.cast_one, pow_succ] at hstep hmul hmuldesc ⊢
      nlinarith only [hstep, hmul, hmuldesc]

/-- The real exponential series in the coefficient convention used below. -/
theorem real_exp_hasSum (t : ℝ) :
    HasSum (fun r : ℕ => (r.factorial : ℝ)⁻¹ * t ^ r) (Real.exp t) := by
  simpa only [Real.exp_eq_exp_ℝ, smul_eq_mul] using
    (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) t)

/-- The Banach-algebra exponential is bounded by the scalar exponential. -/
theorem norm_exp_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A] (x : A) :
    ‖NormedSpace.exp x‖ ≤ Real.exp ‖x‖ := by
  rw [NormedSpace.exp_eq_tsum ℝ]
  apply tsum_of_norm_bounded (real_exp_hasSum ‖x‖)
  intro r
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  exact mul_le_mul_of_nonneg_left (norm_pow_le x r) (by positivity)

/-- Removing the constant and linear terms leaves the shifted exponential series. -/
theorem exp_sub_one_add_eq_tsum {A : Type*} [NormedRing A]
    [NormedAlgebra ℝ A] [CompleteSpace A] (x : A) :
    NormedSpace.exp x - (1 + x) =
      ∑' r : ℕ, ((r + 2).factorial : ℝ)⁻¹ • x ^ (r + 2) := by
  have hs := (NormedSpace.expSeries_summable' (𝕂 := ℝ) x).sum_add_tsum_nat_add 2
  rw [(NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) x).tsum_eq] at hs
  have heq : (1 + x) + (∑' r : ℕ, ((r + 2).factorial : ℝ)⁻¹ • x ^ (r + 2)) =
      NormedSpace.exp x := by
    simpa [Finset.sum_range_succ] using hs
  rw [← heq]
  abel

theorem factorial_add_two_inv_le (r : ℕ) :
    ((r + 2).factorial : ℝ)⁻¹ ≤ (1 / 2 : ℝ) * (r.factorial : ℝ)⁻¹ := by
  have hf : (2 : ℝ) * (r.factorial : ℝ) ≤ ((r + 2).factorial : ℝ) := by
    rw [Nat.factorial_succ, Nat.factorial_succ, Nat.cast_mul, Nat.cast_mul]
    push_cast
    have hr : (0 : ℝ) ≤ r := Nat.cast_nonneg r
    have hp : (0 : ℝ) ≤ (r.factorial : ℝ) := Nat.cast_nonneg _
    have hcoeff : (2 : ℝ) ≤ ((r : ℝ) + 2) * ((r : ℝ) + 1) := by nlinarith [sq_nonneg (r : ℝ)]
    have hm := mul_le_mul_of_nonneg_right hcoeff hp
    nlinarith only [hm]
  calc
    ((r + 2).factorial : ℝ)⁻¹ ≤ (2 * (r.factorial : ℝ))⁻¹ :=
      (inv_le_inv₀ (by positivity) (by positivity)).mpr hf
    _ = (1 / 2 : ℝ) * (r.factorial : ℝ)⁻¹ := by rw [mul_inv_rev]; ring

/-- A global quadratic Taylor bound; there is no small-argument assumption. -/
theorem norm_exp_sub_one_add_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A] (x : A) :
    ‖NormedSpace.exp x - (1 + x)‖ ≤ ‖x‖ ^ 2 * Real.exp ‖x‖ / 2 := by
  rw [exp_sub_one_add_eq_tsum]
  have hm := (real_exp_hasSum ‖x‖).mul_left (‖x‖ ^ 2 / 2)
  have hbound : ∀ r : ℕ,
      ‖((r + 2).factorial : ℝ)⁻¹ • x ^ (r + 2)‖ ≤
        (‖x‖ ^ 2 / 2) * ((r.factorial : ℝ)⁻¹ * ‖x‖ ^ r) := by
    intro r
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    calc
      ((r + 2).factorial : ℝ)⁻¹ * ‖x ^ (r + 2)‖ ≤
          ((1 / 2 : ℝ) * (r.factorial : ℝ)⁻¹) * ‖x‖ ^ (r + 2) :=
        mul_le_mul (factorial_add_two_inv_le r) (norm_pow_le x (r + 2))
          (norm_nonneg _) (by positivity)
      _ = (‖x‖ ^ 2 / 2) * ((r.factorial : ℝ)⁻¹ * ‖x‖ ^ r) := by
        rw [pow_add]
        ring
  convert tsum_of_norm_bounded hm hbound using 1 <;> ring

theorem norm_orderedProduct_le_pow {A : Type*} [NormedRing A] [NormOneClass A]
    {N : ℕ} (f : Fin N → A) {M : ℝ} (hM : 0 ≤ M) (hf : ∀ i, ‖f i‖ ≤ M) :
    ‖orderedProduct f‖ ≤ M ^ N := by
  induction N with
  | zero => simp
  | succ N ih =>
      rw [orderedProduct_succ, pow_succ']
      exact (norm_mul_le _ _).trans
        (mul_le_mul (hf 0) (ih (fun i => f i.succ) (fun i => hf i.succ))
          (norm_nonneg _) hM)

/-- Telescoping a noncommutative ordered product with a uniform factor bound. -/
theorem norm_orderedProduct_sub_le {A : Type*} [NormedRing A] [NormOneClass A]
    {N : ℕ} (f g : Fin N → A) {M D : ℝ} (hM : 0 ≤ M) (hD : 0 ≤ D)
    (hf : ∀ i, ‖f i‖ ≤ M) (hg : ∀ i, ‖g i‖ ≤ M)
    (hfg : ∀ i, ‖f i - g i‖ ≤ D) :
    ‖orderedProduct f - orderedProduct g‖ ≤ (N : ℝ) * D * M ^ (N - 1) := by
  induction N with
  | zero => simp
  | succ N ih =>
      rw [orderedProduct_succ, orderedProduct_succ]
      have heq : f 0 * orderedProduct (fun i : Fin N => f i.succ) -
          g 0 * orderedProduct (fun i : Fin N => g i.succ) =
          (f 0 - g 0) * orderedProduct (fun i : Fin N => f i.succ) +
            g 0 * (orderedProduct (fun i : Fin N => f i.succ) -
              orderedProduct (fun i : Fin N => g i.succ)) := by noncomm_ring
      rw [heq]
      calc
        _ ≤ ‖(f 0 - g 0) * orderedProduct (fun i : Fin N => f i.succ)‖ +
            ‖g 0 * (orderedProduct (fun i : Fin N => f i.succ) -
              orderedProduct (fun i : Fin N => g i.succ))‖ := norm_add_le _ _
        _ ≤ D * M ^ N + M * ((N : ℝ) * D * M ^ (N - 1)) := by
          apply add_le_add
          · exact (norm_mul_le _ _).trans (mul_le_mul (hfg 0)
              (norm_orderedProduct_le_pow _ hM (fun i => hf i.succ))
              (norm_nonneg _) hD)
          · exact (norm_mul_le _ _).trans (mul_le_mul (hg 0)
              (ih (fun i => f i.succ) (fun i => g i.succ)
                (fun i => hf i.succ) (fun i => hg i.succ) (fun i => hfg i.succ))
              (norm_nonneg _) hM)
        _ = ((N + 1 : ℕ) : ℝ) * D * M ^ (N + 1 - 1) := by
          cases N with
          | zero => simp
          | succ N => simp only [Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel, pow_succ]; ring

/-- Embeddings, and hence their word sums, vanish past the number of indices. -/
theorem injection_word_sum_eq_zero {A : Type*} [Semiring A] {N r : ℕ}
    (B : Fin N → A) (hr : N < r) :
    (∑ u : Fin r ↪ Fin N, word B u) = 0 := by
  classical
  have hc : Fintype.card (Fin r ↪ Fin N) = 0 := by
    simpa using Nat.descFactorial_of_lt hr
  letI : IsEmpty (Fin r ↪ Fin N) := Fintype.card_eq_zero_iff.mp hc
  simp

/-- The finite Euler sum, regarded as an infinite series with finite support. -/
theorem averageEuler_hasSum {A : Type*} [NormedRing A] [NormedAlgebra ℝ A]
    {N : ℕ} (B : Fin N → A) (t : ℝ) :
    HasSum (fun r : ℕ => (t ^ r / (r.factorial : ℝ)) •
      ∑ u : Fin r ↪ Fin N, word B u) (averageProduct (fun i => 1 + t • B i)) := by
  classical
  rw [averageEuler_eq]
  apply hasSum_sum_of_ne_finset_zero
  intro r hr
  rw [injection_word_sum_eq_zero B (by simpa using hr), smul_zero]

theorem exp_sum_hasSum {A : Type*} [NormedRing A] [NormedAlgebra ℝ A] [CompleteSpace A]
    {N : ℕ} (B : Fin N → A) (t : ℝ) :
    HasSum (fun r : ℕ => (t ^ r / (r.factorial : ℝ)) • (∑ i, B i) ^ r)
      (NormedSpace.exp (t • ∑ i, B i)) := by
  have hs := NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (t • ∑ i, B i)
  simpa only [smul_pow, smul_smul, div_eq_mul_inv, mul_comm] using hs

/-- The first two exponential/Euler coefficients coincide exactly. -/
theorem low_degree_word_difference_eq_zero {A : Type*} [NormedRing A] [NormOneClass A]
    {N r : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (hr : r ≤ 1) :
    (∑ i, B i) ^ r - (∑ u : Fin r ↪ Fin N, word B u) = 0 := by
  apply norm_eq_zero.mp
  apply le_antisymm _ (norm_nonneg _)
  refine (norm_pow_sub_injective_sum_le B hB r).trans ?_
  interval_cases r <;> simp

/-- Cancellation of the quadratic collision coefficient against the factorial. -/
theorem collision_coefficient_eq (N r : ℕ) (t : ℝ) :
    (t ^ (r + 2) / ((r + 2).factorial : ℝ)) *
        (((r + 1 : ℕ) : ℝ) * (((r + 1 : ℕ) : ℝ) + 1) / 2 * (N : ℝ) ^ (r + 1)) =
      ((N : ℝ) * t ^ 2 / 2) * ((r.factorial : ℝ)⁻¹ * ((N : ℝ) * t) ^ r) := by
  rw [Nat.factorial_succ, Nat.factorial_succ]
  push_cast
  rw [pow_add, pow_succ, mul_pow]
  field_simp
  <;> ring

/-- Collision words account for half of the averaged exponential-product error. -/
theorem norm_exp_sub_averageEuler_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A]
    {N : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (t : ℝ) (ht : 0 ≤ t) :
    ‖NormedSpace.exp (t • ∑ i, B i) - averageProduct (fun i => 1 + t • B i)‖ ≤
      (N : ℝ) * t ^ 2 * Real.exp ((N : ℝ) * t) / 2 := by
  classical
  let d : ℕ → A := fun r => (t ^ r / (r.factorial : ℝ)) •
    ((∑ i, B i) ^ r - ∑ u : Fin r ↪ Fin N, word B u)
  have hd : HasSum d
      (NormedSpace.exp (t • ∑ i, B i) - averageProduct (fun i => 1 + t • B i)) := by
    simpa only [d, smul_sub] using (exp_sum_hasSum B t).sub (averageEuler_hasSum B t)
  have hhead : ∑ r ∈ Finset.range 2, d r = 0 := by
    apply Finset.sum_eq_zero
    intro r hr
    dsimp [d]
    rw [low_degree_word_difference_eq_zero B hB (by simpa using hr), smul_zero]
  have htail : (∑' r : ℕ, d (r + 2)) =
      NormedSpace.exp (t • ∑ i, B i) - averageProduct (fun i => 1 + t • B i) := by
    have hs := hd.summable.sum_add_tsum_nat_add 2
    rwa [hhead, zero_add, hd.tsum_eq] at hs
  rw [← htail]
  have hm := (real_exp_hasSum ((N : ℝ) * t)).mul_left ((N : ℝ) * t ^ 2 / 2)
  have hbound : ∀ r : ℕ, ‖d (r + 2)‖ ≤
      ((N : ℝ) * t ^ 2 / 2) * ((r.factorial : ℝ)⁻¹ * ((N : ℝ) * t) ^ r) := by
    intro r
    dsimp [d]
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    calc
      _ ≤ (t ^ (r + 2) / ((r + 2).factorial : ℝ)) *
          (((r + 1 : ℕ) : ℝ) * (((r + 1 : ℕ) : ℝ) + 1) / 2 * (N : ℝ) ^ (r + 1)) := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        exact (norm_pow_sub_injective_sum_le B hB (r + 2)).trans
          (collision_count_le N (r + 1))
      _ = _ := collision_coefficient_eq N r t
  convert tsum_of_norm_bounded hm hbound using 1 <;> ring

/-- Replacing every exponential factor by its Euler factor gives the other half. -/
theorem norm_ordered_exp_sub_Euler_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A]
    {N : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (t : ℝ) (ht : 0 ≤ t) :
    ‖orderedProduct (fun i => NormedSpace.exp (t • B i)) -
        orderedProduct (fun i => 1 + t • B i)‖ ≤
      (N : ℝ) * t ^ 2 * Real.exp ((N : ℝ) * t) / 2 := by
  cases N with
  | zero => simp
  | succ N =>
      have hnorm : ∀ i, ‖t • B i‖ ≤ t := by
        intro i
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht]
        simpa using mul_le_mul_of_nonneg_left (hB i) ht
      have hf : ∀ i, ‖NormedSpace.exp (t • B i)‖ ≤ Real.exp t := fun i =>
        (norm_exp_le _).trans (Real.exp_le_exp.mpr (hnorm i))
      have hg : ∀ i, ‖1 + t • B i‖ ≤ Real.exp t := by
        intro i
        calc
          _ ≤ ‖(1 : A)‖ + ‖t • B i‖ := norm_add_le _ _
          _ ≤ 1 + t := by simpa using add_le_add_left (hnorm i) 1
          _ ≤ Real.exp t := by simpa [add_comm] using Real.add_one_le_exp t
      have hfg : ∀ i, ‖NormedSpace.exp (t • B i) - (1 + t • B i)‖ ≤
          t ^ 2 * Real.exp t / 2 := by
        intro i
        apply (norm_exp_sub_one_add_le _).trans
        apply div_le_div_of_nonneg_right _ (by norm_num)
        exact mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) (hnorm i) 2)
          (Real.exp_le_exp.mpr (hnorm i)) (Real.exp_pos _).le (sq_nonneg t)
      have hp := norm_orderedProduct_sub_le
        (fun i => NormedSpace.exp (t • B i)) (fun i => 1 + t • B i)
        (Real.exp_pos t).le (by positivity) hf hg hfg
      refine hp.trans_eq ?_
      rw [Real.exp_nat_mul]
      simp only [Nat.add_sub_cancel, pow_succ]
      ring

theorem norm_average_exp_sub_averageEuler_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A]
    {N : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (t : ℝ) (ht : 0 ≤ t) :
    ‖averageProduct (fun i => NormedSpace.exp (t • B i)) -
        averageProduct (fun i => 1 + t • B i)‖ ≤
      (N : ℝ) * t ^ 2 * Real.exp ((N : ℝ) * t) / 2 := by
  unfold averageProduct
  rw [← finiteAverage_sub]
  apply norm_finiteAverage_le
  intro π
  exact norm_ordered_exp_sub_Euler_le (fun i => B (π i)) (fun i => hB (π i)) t ht

/-- A permutation average removes all first-order ordering error, uniformly over
the entire indexed multiset. No independence assumption on the factors is needed. -/
theorem norm_average_exp_sub_exp_sum_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A]
    {N : ℕ} (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1) (t : ℝ) (ht : 0 ≤ t) :
    ‖averageProduct (fun i => NormedSpace.exp (t • B i)) -
        NormedSpace.exp (t • ∑ i, B i)‖ ≤
      (N : ℝ) * t ^ 2 * Real.exp ((N : ℝ) * t) := by
  calc
    _ ≤ ‖averageProduct (fun i => NormedSpace.exp (t • B i)) -
          averageProduct (fun i => 1 + t • B i)‖ +
        ‖averageProduct (fun i => 1 + t • B i) - NormedSpace.exp (t • ∑ i, B i)‖ :=
      norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ (N : ℝ) * t ^ 2 * Real.exp ((N : ℝ) * t) / 2 +
        (N : ℝ) * t ^ 2 * Real.exp ((N : ℝ) * t) / 2 := by
      apply add_le_add (norm_average_exp_sub_averageEuler_le B hB t ht)
      rw [norm_sub_rev]
      exact norm_exp_sub_averageEuler_le B hB t ht
    _ = _ := by ring

/-- The finite-step form used for thermal drift: the error is uniform in all
step multisets, with the inverse-step factor displayed explicitly. -/
theorem norm_average_exp_div_sub_exp_sum_le {A : Type*} [NormedRing A] [NormOneClass A]
    [NormedAlgebra ℝ A] [CompleteSpace A]
    {N : ℕ} (hN : 0 < N) (B : Fin N → A) (hB : ∀ i, ‖B i‖ ≤ 1)
    (b : ℝ) (hb : 0 ≤ b) :
    ‖averageProduct (fun i => NormedSpace.exp ((b / N) • B i)) -
        NormedSpace.exp ((b / N) • ∑ i, B i)‖ ≤ b ^ 2 * Real.exp b / N := by
  have hNr : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  have he : (N : ℝ) * (b / N) = b := by field_simp
  have h := norm_average_exp_sub_exp_sum_le B hB (b / N) (by positivity)
  rw [he] at h
  convert h using 1 <;> field_simp <;> ring

end

end STS.Distribution.PermutationAverage
