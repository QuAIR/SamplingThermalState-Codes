# Copyright (c) 2026 QuAIR team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate independently generated states and training checkpoints for Fig. 2(a–c), Fig. S2 and Fig. S3."""

import argparse
import hashlib
import json
from pathlib import Path

from .common import build_model, classifier_circuit, load_dataset, set_classifier_parameters, write_json
from .config import DEFAULT_OUTPUT, TASKS


def _point_errors(directory, point, metadata, device, chunk_size, operators):
    import numpy as np
    from gibbs.property import sampling_trace_errors

    directory = directory / point["name"]
    coefficients = np.load(directory / "coef.npy", mmap_mode="r", allow_pickle=False)
    rho = np.load(directory / "rho.npy", mmap_mode="r", allow_pickle=False)
    errors = np.empty(len(coefficients), dtype=np.float64)
    for start in range(0, len(coefficients), chunk_size):
        stop = min(start + chunk_size, len(coefficients))
        errors[start:stop] = sampling_trace_errors(
            np.array(rho[start:stop]), np.array(coefficients[start:stop]), metadata["pauli_words"],
            point["beta"], device=device, operators=operators,
        )
    return coefficients, errors


def _evaluate_error_beta(directory, metadata, output, device, chunk_size):
    """Fig. 2(a). Save the largest trace distance at each β and step exponent."""
    import numpy as np
    import torch
    from gibbs.property import build_pauli_ops

    config = metadata["config"]
    operators = torch.as_tensor(np.stack(build_pauli_ops(metadata["pauli_words"])), device=device)
    maxima = np.empty((len(config["exponents"]), len(config["betas"])))
    for point in metadata["points"]:
        _, errors = _point_errors(directory, point, metadata, device, chunk_size, operators)
        maxima[point["exponent_index"], point["beta_index"]] = errors.max()
    path = output / "error_vs_beta.npz"
    np.savez_compressed(path, list_beta=np.array(config["betas"]), max_errors_by_scaling=maxima)
    return path, dict(maximum_trace_distance=float(maxima.max()), samples_per_point=config["samples"])


def _evaluate_tradeoff(directory, metadata, output, device, chunk_size):
    """Fig. 2(c). Save inverse maximum error, mean operator norm and SEM at each step count."""
    import numpy as np
    import torch
    from gibbs.property import build_pauli_ops

    operators = torch.as_tensor(np.stack(build_pauli_ops(metadata["pauli_words"])), device=device)
    records, sample_errors, sample_norms, sample_coefficients = [], [], [], []
    for point in metadata["points"]:
        coefficients, errors = _point_errors(directory, point, metadata, device, chunk_size, operators)
        norms = []
        for start in range(0, len(coefficients), chunk_size):
            block = torch.as_tensor(np.array(coefficients[start:start + chunk_size]), dtype=torch.complex128, device=device)
            hamiltonians = torch.einsum("bk,kij->bij", block, operators)
            hamiltonians = (hamiltonians + hamiltonians.conj().transpose(-2, -1)) / 2
            norms.append(torch.linalg.eigvalsh(hamiltonians).abs().amax(dim=-1).cpu().numpy())
        values = np.concatenate(norms)
        sample_errors.append(errors)
        sample_norms.append(values)
        sample_coefficients.append(np.asarray(coefficients))
        standard_deviation = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        records.append((point["exponent"], point["num_step"], float(1 / errors.max()),
                        float(values.mean()), standard_deviation, standard_deviation / len(values)**0.5))
    path = output / "tradeoff.npz"
    dtype = [("p", "f8"), ("N", "i8"), ("err_max", "f8"), ("Hmax_mean", "f8"),
             ("Hmax_std", "f8"), ("Hmax_sem", "f8")]
    np.savez_compressed(path, records=np.array(records, dtype=dtype))
    np.savez_compressed(output / "tradeoff_samples.npz",
                        exponents=np.array([point["exponent"] for point in metadata["points"]]),
                        steps=np.array([point["num_step"] for point in metadata["points"]]),
                        trace_errors=np.stack(sample_errors), operator_norms=np.stack(sample_norms),
                        coefficients=np.stack(sample_coefficients))
    return path, dict(range_statistic="operator_norm", samples_per_point=metadata["config"]["samples"],
                      point_count=len(records))


def _save_distribution(out, path):
    import numpy as np

    payload = {"meta_" + ("N" if key == "N_num_step" else key): value for key, value in out["meta"].items()}
    for short, name in (("emp", "emp_heat"), ("th", "th_heat")):
        for target, source in (("P", "P_plot"), ("cx", "cX_unique"), ("cy", "cY_unique"),
                               ("x_edges", "x_edges"), ("y_edges", "y_edges"), ("extent", "extent")):
            payload[f"{short}_{target}"] = np.asarray(out[name][source])
    for short, name in (("emp", "emp_slice"), ("th", "th_slice")):
        for key in ("centers", "prob", "prob_plot", "edges"):
            payload[f"{short}_slice_{key}"] = out[name][key]
    payload.update(color_log=int(out["color_scale"]["log_color"]),
                   color_vmin=out["color_scale"]["vmin"], color_vmax=out["color_scale"]["vmax"])
    np.savez_compressed(path, **payload)


def _evaluate_distribution(directory, metadata, output, device, chunk_size, workers):
    """Fig. 2(b). Save empirical and theory bin probabilities of the plotted Pauli term."""
    import numpy as np
    import gibbs.property as analysis

    config = metadata["config"]
    _, hamiltonian, _ = build_model(config)
    coefficients = np.load(directory / metadata["points"][0]["name"] / "coef.npy", allow_pickle=False)
    intermediate = output / "distribution" / "analysis_coefficients.npz"
    np.savez_compressed(intermediate, sample_coef=coefficients)
    if config["grid"] == [3, 3]:
        term_x, term_y, slice_term = "IZIIZIIII", "IIIIYIIYI", "IIIYIIYII"
    else:
        term_x, term_y, slice_term = metadata["pauli_words"][2], metadata["pauli_words"][1], metadata["pauli_words"][4]
    analysis.MAX_WORKERS = workers
    out = analysis.compare_terms_full_dim_mc(
        hamiltonian, term_x=term_x, term_y=term_y, slice_term=slice_term,
        beta=config["beta"], row_key="beta2", error_level=3, path=str(intermediate),
        max_empirical_samples=config["samples"], D_heat=config["heatmap_bins"], sigma_heat=1.0,
        D_slice=config["histogram_bins"], sigma_slice=1.0, M_theory=config["theory_samples"],
        seed=config["theory_seed"], crop_zeros=True, crop_thresh_rel=0.0, crop_pad=1, log_color=True,
        num_step=metadata["points"][0]["num_step"],
    )
    path = output / "compare_terms_full_dim_mc_data.npz"
    _save_distribution(out, path)
    return path, dict(empirical_samples=len(coefficients), theory_samples=config["theory_samples"],
                      theory_seed=config["theory_seed"], slice_term=slice_term)


def _merge_statistics(statistics):
    import numpy as np
    import torch

    result = {}
    for key in ("r_all", "r_per_state", "levels_kept_per_state", "levels_after_dedup_per_state"):
        result[key] = np.concatenate([part[key].cpu().numpy() for part in statistics])
    all_ratios = torch.as_tensor(result["r_all"], dtype=torch.float64, device="cpu")
    edges = statistics[0]["hist_edges"].cpu()
    indices = (torch.bucketize(all_ratios, edges, right=False) - 1).clamp(0, len(edges) - 2)
    counts = torch.bincount(indices, minlength=len(edges) - 1).double()
    result["hist_counts"] = (counts / (counts.sum() * (edges[1] - edges[0]) + 1e-30)).numpy()
    result["hist_edges"] = edges.numpy()
    result["r_mean"] = np.array(float(all_ratios.mean()))
    return result


def _evaluate_level_statistics(directory, metadata, output, device, chunk_size):
    """Fig. S2. Save initial-state and output-state gap-ratio histograms on a common bin grid."""
    import numpy as np
    import torch
    from gibbs.property import r_stats_from_gibbs_states

    rho = np.load(directory / "samples" / "rho.npy", mmap_mode="r", allow_pickle=False)
    initial = np.load(directory / "initial_state.npy", allow_pickle=False)
    output_statistics, initial_statistics = [], []
    settings = dict(bulk_keep=1.0, drop_small_eigs=True, rank_tol_rel=1e-12,
                    dedup=True, dedup_on="mu", dedup_keep="first", dedup_tol_rel=1e-6, return_debug=True)
    for start in range(0, len(rho), chunk_size):
        states = torch.as_tensor(np.array(rho[start:start + chunk_size]), device=device)
        output_statistics.append(r_stats_from_gibbs_states(states, **settings))
        initial_states = torch.as_tensor(initial, device=device).expand(len(states), -1, -1)
        initial_statistics.append(r_stats_from_gibbs_states(initial_states, **settings))
    stats = _merge_statistics(output_statistics)
    stats_initial = _merge_statistics(initial_statistics)
    path = output / "level_statistic.npz"
    arrays = {f"initial_{key}": value for key, value in stats_initial.items()}
    arrays.update({f"output_{key}": value for key, value in stats.items()})
    np.savez_compressed(path, meta_grid=np.asarray(metadata["config"]["grid"], dtype=int), **arrays)
    return path, dict(sample_count=len(rho), output_ratio_count=len(stats["r_all"]),
                      initial_ratio_count=len(stats_initial["r_all"]), deduplication=settings)


def _evaluate_classification(directory, metadata, output, device, chunk_size, trained):
    """Fig. S3. Evaluate all iteration checkpoints on each trial’s fixed exact test set."""
    import numpy as np
    import torch
    from quairkit import to_state
    from quairkit.database import zero_state
    from quairkit.loss import Measure

    training_directory = Path(trained) / "classification" / "training"
    training = json.loads((training_directory / "training.json").read_text())
    if not training.get("complete"):
        raise ValueError("Training has not completed.")
    if training.get("parameter_binding") != "registered_tensor_copy_v1":
        raise ValueError("Re-train with the explicit 21-parameter binding implementation before evaluation.")
    digest = hashlib.sha256((directory / "dataset.json").read_bytes()).hexdigest()
    if training["dataset_sha256"] != digest:
        raise ValueError("The checkpoint belongs to a different generated dataset.")
    losses, accuracies, helstrom = [], [], []
    for run in metadata["runs"]:
        source = directory / run["directory"]
        checkpoint = training_directory / run["directory"]
        parameters = np.load(checkpoint / "parameters.npy", allow_pickle=False)
        losses.append(np.load(checkpoint / "losses.npy", allow_pickle=False))
        rho = np.load(source / "test_rho.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(source / "test_labels.npy", allow_pickle=False)
        positive, negative = labels > 0, labels < 0
        if not positive.any() or not negative.any():
            raise ValueError("Both classes are required in the classifier test set.")
        difference = np.asarray(rho[positive]).mean(0) - np.asarray(rho[negative]).mean(0)
        helstrom.append(float(0.5 * (1 + 0.5 * np.abs(np.linalg.eigvalsh(difference)).sum())))
        circuit, measure, ancilla = classifier_circuit(), Measure(), zero_state(1)
        trial = []
        with torch.no_grad():
            for theta in parameters:
                set_classifier_parameters(circuit, theta)
                positive_sum = negative_sum = 0.0
                for start in range(0, len(rho), chunk_size):
                    stop = min(start + chunk_size, len(rho))
                    states = to_state(torch.as_tensor(np.array(rho[start:stop]), device=device), eps=None)
                    probabilities = measure(circuit(ancilla.kron(states)), 0).cpu().numpy()
                    positive_sum += float(probabilities[positive[start:stop], 1].sum())
                    negative_sum += float(probabilities[negative[start:stop], 0].sum())
                trial.append(0.5 * (positive_sum / positive.sum() + negative_sum / negative.sum()))
        accuracies.append(trial)
    path = output / "spsa_exp_results.npz"
    np.savez_compressed(path, losses=np.asarray(losses), fidelities=np.asarray(accuracies), ideal_fidelity_list=np.asarray(helstrom))
    return path, dict(metric="balanced classification accuracy", repetitions=len(accuracies),
                      final_accuracy_mean=float(np.asarray(accuracies)[:, -1].mean()))


def evaluate(task, *, input=DEFAULT_OUTPUT, output=None, device="cpu", chunk_size=None, workers=1, trained=None):
    from gibbs.runtime import configure_runtime

    configure_runtime(device)
    directory, metadata = load_dataset(input, task)
    output = Path(output if output is not None else input)
    (output / task).mkdir(parents=True, exist_ok=True)
    chunk_size = metadata["config"]["chunk_size"] if chunk_size is None else chunk_size
    if chunk_size < 1 or workers < 1:
        raise ValueError("chunk_size and workers must be positive.")
    if task == "classification":
        path, metrics = _evaluate_classification(directory, metadata, output, device, chunk_size,
                                                  trained if trained is not None else input)
    elif task == "distribution":
        path, metrics = _evaluate_distribution(directory, metadata, output, device, chunk_size, workers)
    else:
        evaluator = {"error_beta": _evaluate_error_beta, "tradeoff": _evaluate_tradeoff,
                     "level_statistics": _evaluate_level_statistics}[task]
        path, metrics = evaluator(directory, metadata, output, device, chunk_size)
    write_json(output / task / "metrics.json", dict(task=task, profile=metadata["config"]["profile"],
               source_dataset_sha256=hashlib.sha256((directory / "dataset.json").read_bytes()).hexdigest(),
               result_file=path.name, evaluation_device=device, metrics=metrics))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--workers", type=int, default=1, help="Theory-Monte-Carlo CPU workers; also limit BLAS threads externally.")
    parser.add_argument("--trained", type=Path, help="Training result root if different from --input.")
    print(evaluate(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
