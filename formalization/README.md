# Thermal-drift sampling in Lean

The main text and Supplemental Material have 17 distinct theorem and lemma
numbers. Importing `STS` provides a Lean theorem for each number. The complete
versions of Theorems 1, 2 and S6 in the supplement use the same names as their
short statements. The index links each number to its public declaration,
source file, mathematical scope and, for results with several parts, the
individual supporting declarations. [Paper-to-Lean index](THEORY.json)

| Paper | Lean declaration | Result |
|---|---|---|
| Theorem 1 | `STS.Theorem1` | Joint sampling precision and gate-count guarantee |
| Theorem 2 | `STS.Theorem2` | Label distribution, parts (i)–(iii) and trace coordinates |
| Lemmas S1, S2 | `STS.LemmaS1`, `STS.LemmaS2` | Golden–Thompson and Araki–Lieb–Thirring inequalities (literature inputs) |
| Lemma S3 | `STS.LemmaS3` | Cubic Schwarz bound |
| Lemmas S4, S5 | `STS.LemmaS4`, `STS.LemmaS5` | Local central limit and moderate-deviation results (literature inputs) |
| Theorems S6, S7 | `STS.TheoremS6`, `STS.TheoremS7` | Explicit drift circuit and its repeat-until-success implementation |
| Lemmas S8, S9 | `STS.LemmaS8`, `STS.LemmaS9` | SWAP encoding and trace normalization |
| Lemmas S10, S11 | `STS.LemmaS10`, `STS.LemmaS11` | Two fair-sign moments and the remainder tail on `0 < abs(t) √(Nq) < 1` |
| Lemmas S12, S13 | `STS.LemmaS12`, `STS.LemmaS13` | Change of measure and the permutation-average bound |
| Lemma S14 | `STS.LemmaS14` | Reachable-endpoint reweighting and absolute error on the entire lattice |
| Lemma S15 | `STS.LemmaS15` | (i) Uniform absolute Gaussian approximation and (ii) moderate relative limit |

## Build and inspect a statement

From this directory, use Lean 4.33.1 and Lake. The included toolchain and
manifest select Lean-QuantumAlg 3.4.1 at
`971dc8be8a153a116b6d7cd748f984d545861b00` and pin its dependencies.

```bash
lake build STS
printf 'import STS\n#check STS.LemmaS11\n#print STS.Theorem2\n' | lake env lean --stdin
python3 tools/audit.py
```

Replace the identifiers in the middle command with any names from the table.
`#check` displays the formal statement, and `#print` includes the proof.
The Python command builds all production modules, checks the compiled
declaration graph, and reports the literature inputs reachable from each of
the 17 numbered theorems. A successful full run records `status=passed` and
`paper_roots_checked=true` in the reported JSON file.

## Statements and conventions

`PauliFamily n L` consists of distinct phase-free Pauli strings and strictly
positive weights. Write `λ = F.totalWeight`, `pⱼ = F.axisProbability j`, and
`τ = βλ/N`. The sampler chooses an axis with probability `pⱼ`, applies the
thermal-drift instrument, and records its measured sign. Its actual branch
probabilities and normalized output matrices are defined by finite sums and
matrix products. No bound on each sampled coefficient is imposed as an
unproved invariant: the output label is exactly `λ/N` times its signed counts.

For `n ≥ 1`, `β > 0`, and `0 < δ ≤ 1`, Theorem 1 gives a joint guarantee for
sampling precision and the random gate cost of the original SWAP implementation.
The precision threshold is

\[
  2e^{3/2}n^{3/2}\lambda^3\beta^3N^{-3/2}
     (3+2\log(2/\delta))^{3/2}
\]

and the gate budget is `n + 21nM`, where
`M = ceil((N log 2 + log(2/δ))/log(4/3))`.
The probability of exceeding either bound is at most `δ`, assuming the explicit
step condition `4(βλ)² confidenceOrder(2ⁿ,δ/2) ≤ N`. Each bad event receives
an allowance of `δ/2`. The attempt budget is a runtime tail threshold, not a
stopping rule: the implementation continues until all `N` drift steps succeed.
The registered declaration bounds a stronger finite-history certificate:
histories not completed within `M` attempts are counted as failures, alongside
completed histories violating the precision or actual gate bound. Summing the
completed native histories gives the finite-completion instrument, whose limit
is the ideal successful-path instrument. Thus this certificate does not add a
cutoff to the algorithm.
The rate has no hidden dependence on
temperature, dimension, or the number of Pauli terms. The proof uses exact
third-order cancellation, analytic remainder control, matrix moments, and a
change of measure to the physical measurement law.
Trace distance is half the trace norm, so a trace-norm bound uses twice the
displayed threshold. The proof bounds the complete analytic remainder.
The finite distribution proof
uses an endpoint-conditioned permutation average to establish thermal
reweighting.

Theorem 2 fixes the system, weights, and `β ≥ 0`, and includes:

- A finite-step thermal reweighting identity at every reachable endpoint,
  with relative error at most `(βλ)² exp(2βλ)/N`.
- A global absolute Gaussian error bound, uniform over all integer endpoints.
  The Gaussian has covariance `N diag(p)` and an index-two parity correction.
- Relative convergence for every parity-compatible sequence with
  `‖x_N‖/N^(3/4) → 0`. Reachability is proved eventually, rather than assumed.
- The exact transformation to the main text's unnormalized trace coordinates,
  `yⱼ = tr(Hσⱼ)N/λ = 2ⁿxⱼ`. In these coordinates the Gaussian covariance is
  `N(2ⁿ)² diag(p)`; the density Jacobian and parity factor are explicit.

The global estimate is an absolute approximation. The relative assertion is
restricted to the stated moderate region; it does not assert a global relative
Gaussian approximation in the large-deviation tails.

## Circuits and resources

`TheoremS6` verifies the `U`, SWAP, `U†`, and decoder circuit
for strings without local identity factors. It identifies the computational
projectors, the input-restoring failure branch, and both thermal branches.
The retry module bounds the total attempts needed for `N` successful steps.
The final fan-in uses only the wires preceding its target, so every CNOT has
distinct control and target wires.

`TheoremS7` extends the original circuit to arbitrary Pauli strings by placing
the same native gates on the nonidentity support. The placement preserves the
complete matrix semantics, including coherences with the untouched subsystem;
it does not execute a permutation network. A support of size `r` uses at most
`2r ≤ 2n` ancillas and `21r ≤ 21n` single-qubit gates and CNOTs per attempt,
including the conditional resets. The failure branch is `p` times the input,
where `p = 1/(2 cosh(τ/2)^2) ≤ 1/2`. Repeating the same axis until success
therefore gives the exact thermal-drift instrument. For the all-identity
Pauli string, the direction is sampled classically with probabilities
`exp(-mτ)/(2 cosh τ)` and the state is unchanged; no quantum gates are executed.

The retry proof may pad an all-identity step with virtual geometric waiting.
Marginalizing that waiting preserves the successful record, and removing it
can only decrease the actual gate count. These virtual attempts are solely
part of the runtime proof, not operations of the algorithm.
These are the paper's arbitrary-angle elementary gates;
discrete gate-set synthesis and classical random-number generation are outside
this resource model.
The complete sampler also prepares `I/2ⁿ` using independent fair bits and at
most `n` X gates. Theorem 1 includes this preparation in `n + 21nM`.
The global attempt bound is `M ≤ 5(N + log(2/δ))`, which also implies the
main text's looser `O(nN log(2/δ))` gate bound. The comparison table retains
the initialization and integer-step baseline: for target precision
`0 < ε ≤ 1`, its bound is
`O((n + n²λ²β²ε^(-2/3)) log(2/δ))`.
The preparation bits are averaged out and are not part of the returned record.

## Proof dependencies

There are four deliberately unproved literature declarations, all in
`STS/Util`: Golden–Thompson, Araki–Lieb–Thirring, and two Lawler–Limic local
limit results. Every declaration is listed in `STS/Util/REFERENCE.json` with
its exact source, page, and theorem or equation. Lattice changes, periodicity,
sampler-specific estimates, and both main theorems are proved from these inputs
and the pinned libraries. The audit rejects unregistered proof holes and custom
axioms, as well as a missing main theorem.

The module directories follow their mathematical roles: `Model`, `Channel`,
`Sampler`, `Precision`, `Distribution`, `Main`, and `Util`.
