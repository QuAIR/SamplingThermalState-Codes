# Thermal-Drift Sampling

Numerical experiments and Lean 4 formalization for *Thermal-Drift Sampling: Generating Thermal Ensembles for Learning Many-Body Systems*. [Paper on arXiv](https://arxiv.org/abs/2602.05912)

## Find the data behind a paper result

The application tables use CSV files that you can open directly on GitHub. Each numerical figure has a downloadable NumPy data file. The links below lead to the data and the code that produced them.

| Paper result | Numerical task | Experiment entrypoint | Numerical inputs |
|---|---|---|---|
| Table I | TF-chain prediction, discrimination and single-query speedup | [learning applications](experiments/run_applications.py) | [metrics.csv](experiments/data/applications/metrics.csv), [classical.csv](experiments/data/applications/classical.csv), [timings.csv](experiments/data/applications/timings.csv) |
| Table S2 | Training budgets and sampled, shuffled and ideal controls | [learning applications](experiments/run_applications.py) | [metrics.csv](experiments/data/applications/metrics.csv) |
| Table S3 | Regional and broad prediction, and broad discrimination | [learning applications](experiments/run_applications.py) | [metrics.csv](experiments/data/applications/metrics.csv), [classical.csv](experiments/data/applications/classical.csv) |
| Table S4 | Single and batched query times | [benchmark stage](experiments/applications/benchmark.py) | [timings.csv](experiments/data/applications/timings.csv) |
| Table S5 | Predicting time evolution after a quench | [learning applications](experiments/run_applications.py) | [quench.csv](experiments/data/applications/quench.csv) |
| Fig. 2(a) | Maximum sampled trace-distance error versus inverse temperature | [error_beta](experiments/error_beta.py) | [error_vs_beta.npz](experiments/data/legacy/error_vs_beta.npz) |
| Fig. 2(b) | Empirical and theoretical probabilities for one label coefficient | [distribution](experiments/distribution.py) | [compare_terms_full_dim_mc_data.npz](experiments/data/legacy/compare_terms_full_dim_mc_data.npz) |
| Fig. 2(c) | Inverse sampled error and mean Hamiltonian operator norm | [tradeoff](experiments/tradeoff.py) | [tradeoff.npz](experiments/data/legacy/tradeoff.npz) |
| Fig. S2 | Modular gap-ratio distributions | [level_statistics](experiments/level_statistics.py) | [level_statistic.npz](experiments/data/legacy/level_statistic.npz) |
| Fig. S3 | Two-qubit classification, loss and Helstrom bounds | [classification](experiments/classification.py) | [spsa_exp_results.npz](experiments/data/legacy/spsa_exp_results.npz) |

Table S1 compares theoretical resource bounds. In the supplemental text, source and fitting costs use [source_costs.csv](experiments/data/applications/source_costs.csv) and [fit_costs.csv](experiments/data/applications/fit_costs.csv). The eight-qubit broad-ensemble quench results use `quench.csv`. The finite check of 128-step time evolution uses 32 regional test inputs per repetition. The plotting indexes identify the generating functions, input arrays, row filters, aggregation rules and units for the published results. [Figure inputs](experiments/plotting/figure_inputs.json) · [Table and text inputs](experiments/plotting/table_inputs.json)

**Tracing a Table I cell.** For the learned MSE at four qubits, select `task=p3`, `family=tfim`, `n=4`, `budget=131072`, `control=physical`, `distribution=regional` and `metric=learned/mse` in `metrics.csv`. Average the three `value` entries and multiply by 1000 for the table units. The result rounds from 1.68536 to **1.69**. The parenthesized baseline uses the mean of the corresponding three `nlce3` MSE values in `classical.csv`. For the **6.49×** speedup, filter `timings.csv` to `tfim`, four qubits, `p3`, source repetition zero and batch one. Divide the median of the 21 `nlce3` times by the median of the 21 `nn` times. [Table calculation](experiments/plotting/tables.py)

## Reproduce the five tables and three figures locally

After cloning the repository, run the following from its root with Python 3.12. Install the plotting packages once. The second command runs offline on a CPU.

```bash
python -m pip install numpy==2.5.2 matplotlib==3.11.1
python experiments/paper_results.py --output ./paper-results
```

Choose any local folder for `--output`. The command prints the paths to the Markdown document containing all five formatted tables and to the three figure PDFs. To generate the tables alone, add `--skip-figures`. That mode uses only the Python standard library.

## Environment for generating new data

The tested simulation environment uses Python 3.12, PyTorch 2.11.0, QuAIRKit 0.5.1, NumPy 2.5.2, SciPy 1.18.1 and Matplotlib 3.11.1. The following installs the CPU version. For a compatible NVIDIA GPU, use `cu130` in place of `cpu` in the PyTorch wheel URL.

```bash
conda create -n thermal python=3.12 pip
conda activate thermal
export PYTHONNOUSERSITE=1
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install quairkit==0.5.1 numpy==2.5.2 scipy==1.18.1 matplotlib==3.11.1
```

The stages save datasets, model checkpoints and evaluations separately. Choose a fresh output directory for each configuration. Keep it across stages. Relative paths supplied on the command line resolve from the current working directory. Each entrypoint supports `--help`.

## Run a reduced experiment from scratch

These CPU commands exercise every state-based task and the three learning applications. The small state profile uses a 2×2 grid for the lattice experiments. The small application profile uses one source repetition, 128 training records, 64 validation records and 128 independent test inputs. The application stages write their measured CSVs under the local application directory you choose.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_dir=./small-run
states="$run_dir/states"
apps="$run_dir/apps"
for task in error_beta distribution tradeoff level_statistics classification; do
  python "experiments/$task.py" generate --mode small --output "$states" --device cpu
done
python experiments/classification.py train --mode small --output "$states" --device cpu
for task in error_beta distribution tradeoff level_statistics classification; do
  python "experiments/$task.py" evaluate --mode small --output "$states" --device cpu
done
python experiments/paper_results.py --legacy-data "$states" --skip-tables --output "$run_dir"
python experiments/run_applications.py generate --mode small --families tfim --sizes 4 --output "$apps" --device cpu
python experiments/run_applications.py train --mode small --output "$apps" --device cpu
python experiments/run_applications.py evaluate --mode small --output "$apps" --device cpu
python experiments/run_applications.py benchmark --mode small --output "$apps" --device cpu
```

## Run the paper-scale experiments from scratch

Set `device=cuda:0` for a GPU or `device=cpu` for a CPU. Keep the unfiltered application generation command to run both Hamiltonian families, all three sizes, all controls and all source repetitions. The final command reads only your freshly generated numerical inputs. A complete application run produces the data for all five tables.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
device=cuda:0
run_dir=./paper-run
states="$run_dir/states"
apps="$run_dir/apps"

for task in error_beta distribution tradeoff level_statistics classification; do
  python "experiments/$task.py" generate --mode paper --output "$states" --device "$device"
done
python experiments/classification.py train --mode paper --output "$states" --device "$device"
for task in error_beta distribution tradeoff level_statistics classification; do
  python "experiments/$task.py" evaluate --mode paper --output "$states" --device "$device"
done

python experiments/run_applications.py generate --mode paper --output "$apps" --device "$device"
python experiments/run_applications.py train --mode paper --output "$apps" --device "$device"
python experiments/run_applications.py evaluate --mode paper --output "$apps" --device "$device"
python experiments/run_applications.py benchmark --mode paper --output "$apps" --device cpu
python experiments/paper_results.py --legacy-data "$states" --application-data "$apps/tables" --output "$run_dir"
```

For results from one family or size, supply `--families`, `--sizes`, `--tasks` or `--repetitions` during application generation and reuse its output directory. Inspect the resulting CSVs directly. The five-table renderer checks that all paper settings are present. For a complete application run, `python experiments/run_applications.py plot --mode paper --output "$apps"` also renders the tables.

**Storage and restart.** One nine-qubit complex128 density matrix is 4 MiB. The 3,000 states for Fig. 2(a) and 1,000 states for Fig. 2(c) require about 15.6 GiB together. Fig. S3 stores 43 million two-qubit training states across ten trials, with about 10.3 GiB for those density matrices alone. Allow additional space for coefficients, labels, application datasets, test sets and checkpoints. Fig. 2(b) generation streams states and stores coefficients. The state scripts support `--resume` for matching generation and training settings. Application generation can be split with `--generate-part sources`, `learning` and `references`, in that order. Use a common output directory and configuration.

## Experimental settings

| State experiment | Paper configuration |
|---|---|
| Fig. 2(a) | 3×3 Heisenberg, β=1,…,10, exponents 1.5, 2 and 2.5, 100 samples per point |
| Fig. 2(b) | Same model at β=2, 10,000 empirical and 10,000 theory samples |
| Fig. 2(c) | Same model at β=2, ten exponents from 1 to 3, 100 samples per point |
| Fig. S2 | 3×3 TFIM at β=2, 20 conditional output states |
| Fig. S3 | Two qubits at β=2, 360 steps, ten repetitions of 100 training iterations |

The Fig. 2 sampling weights are `Jxy=0.05` and `Jz=0.04`, with `error=0.001` and `N=ceil(xi² beta^k / error^(2/3))`, where xi is the sum of the absolute input weights. The weights determine axis probabilities. Panel (b) uses bin width 0.0025 and Gaussian smoothing of one bin. Panel (c) averages the operator norm over 100 samples and shows its standard error. Inverse precision is the reciprocal of the maximum sampled trace distance.

Fig. S2 starts from the Gibbs state of the open-grid model with `Jz=1`, `Jxy=0`, `hz=0.3`, `hx=0.5` at inverse temperature one. TFIM sampling weights are `J=0.1`, `h=0.025`. The calculation discards eigenvalues at or below 1e-12 times the largest, merges modular levels within 1e-6 times the median positive adjacent gap, and normalizes the data and reference curves on r ≥ 0.05.

Fig. S3 uses all 21 circuit parameters, Adam, fresh-batch parameter-shift estimates and the training cutoff |h₁| ≥ 0.03. Here h₁ is the XX coefficient, the final column in the generated coefficient array. Each trial has a fixed independent test set of 3,000 Gibbs states with coefficients uniform in the outer cube [-1,1]³ minus the inner cube [-0.01,0.01]³. The base seed is 20261109. Each trial records separate source, test and training seeds. Evaluation uses every saved iteration.

The applications use open transverse-field (TF) and mixed-field (MF) chains with 4, 6 or 8 qubits, β=2 and N=L² source rounds. L is 2n−1 for TF and 3n−1 for MF. The full design comprises 36 shared sources, 216 fits and 240 evaluations. Each fit selects among six Adam trials using 4,096 validation records. Each test ensemble uses 8,192 independently drawn inputs.

| Task | Training records and controls | Test domain |
|---|---|---|
| Expectation prediction (`p3`) | Sampled 8192/32768/131072, ideal and shuffled 131072 | Regional for all fits, broad for the largest sampled fit |
| Discrimination (`p5`) | Same budgets and controls | Broad |
| Time evolution (`quench`) | Sampled and shuffled 131072 | Regional, plus broad for eight-qubit sampled fits |

Regional coefficients are uniform in [-a,a] with a=min(1,2/√L), broad coefficients in [-1,1]. A rational-label hash assigns training, validation and reserved partitions in an 8:1:1 ratio. Repeated labels remain together. Discrimination uses complete balanced pairs. The independently generated test Hamiltonians serve the reported accuracy evaluation. Learners receive single-shot records through `x`, `y` and `mask`. Global X/Z measurements use q0 as the least significant bit. Quench times cover [0,2] with 128 symmetric product-formula steps.

The classical comparisons use third-order open-chain NLCE and the free-fermion calculation for TF. Discrimination uses the minimum-error decision rule for the specified X/Z measurement, evaluated with exact thermal probabilities. Table S4 reports median query time from 21 interleaved blocks after five warmups, on one CPU thread in float64. The published query benchmark used PyTorch 2.13.0. New measurements depend on hardware and software. The published GPU fitting times in `fit_costs.csv` include process overhead. New runs export the time spent preparing learning inputs and completing the optimization trials separately.

## Lean formalization

The formalization verifies the thermal-drift circuit, sampling precision and label distribution. The two main statements are `STS.Theorem1` and `STS.Theorem2`. Use the formalization README for the build and declaration checks, and the theory index to locate each numbered result, its component declarations and the registered literature inputs. [Lean instructions](formalization/README.md) · [Paper-to-Lean index](formalization/THEORY.json)
