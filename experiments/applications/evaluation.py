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

"""Evaluate Table I and Tables S2, S3 and S5, including the baseline and supplementary text checks."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
import time

import numpy as np
import torch

from gibbs.applications.io import (atomic_bytes, checked_npz, digest, object_digest, read_json,
                                   require_binding, synchronize, write_json, write_npz)
from gibbs.applications.physics import gibbs_evaluate
from .baselines import (make_fermion, make_nlce, measurement_probabilities, quench_response,
                        screening_features, trotter_response)
from .models import load_model
from .config import evaluation_pairs, load_profile, read_run


def test_inputs(config, source_directory):
    size, n, family, task = config["instances"], config["n"], config["family"], config["task"]
    lam = 2 * n - 1 if family == "tfim" else 3 * n - 1
    if config["distribution"] not in {"regional", "broad_uniform"}:
        raise ValueError("Unknown manuscript test ensemble")
    rng = np.random.default_rng(config["seed"])
    width = min(1.0, 2 / math.sqrt(lam)) if config["distribution"] == "regional" else 1.0
    c = rng.uniform(-width, width, (size, lam))
    if task == "quench":
        return c, rng.uniform(0, 2, size)
    if task == "p5":
        if config["distribution"] != "broad_uniform":
            raise ValueError("The declared discrimination test uses the broad ensemble")
        other = rng.uniform(-1, 1, (size, lam))
        choose = rng.integers(2, size=size)
        return np.where(choose[:, None] == 0, c, other), np.where(choose[:, None] == 0, other, c)
    return c, None


def generate_reference(config, source_directory, directory, device):
    """Generate the exact evaluator inputs and classical comparisons for Tables I, S2, S3 and S5."""
    directory = Path(directory)
    path = directory / "reference.json"
    binding = dict(config=config, source_manifest_sha256=digest(Path(source_directory) / "dataset.json"))
    if path.exists():
        manifest = read_json(path)
        require_binding(manifest, binding)
        for row in manifest["chunks"]:
            if digest(directory / row["file"]) != row["sha256"]:
                raise ValueError("Changed reference chunk")
        if manifest["status"] == "completed":
            return manifest
    else:
        manifest = dict(schema="gibbs.evaluation-reference/v2", config_sha256=object_digest(binding),
                        binding=binding, chunks=[], status="generating", trotter_audit=None,
                        access="Evaluator only; never read by the training stage")
    coefficients, extra = test_inputs(config, source_directory)
    n, family, task = config["n"], config["family"], config["task"]
    methods = {f"nlce{k}": make_nlce(n, family, k, str(device)) for k in (3,)} if task == "p3" else {}
    if task == "p3" and family == "tfim":
        methods["free_fermion"] = make_fermion(n, str(device))
    cursor = sum(row["records"] for row in manifest["chunks"])
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(cursor, len(coefficients), config["batch_size"]):
            end = min(start + config["batch_size"], len(coefficients))
            c = torch.as_tensor(coefficients[start:end], dtype=torch.float64, device=device)
            exact = gibbs_evaluate(c, n, family, 2.0)
            arrays = {"coeff": coefficients[start:end]}
            if task == "p3":
                arrays["truth/response"] = exact["response"].cpu().numpy()
                for name, method in methods.items():
                    predicted = method(c)
                    arrays["metric/" + name + "/mse"] = (predicted - exact["response"]).square().mean(1).cpu().numpy()
                    arrays["metric/" + name + "/outside_physical_range"] = (predicted.abs() > 1 + 1e-10).sum(1).cpu().numpy()
            elif task == "quench":
                t = torch.as_tensor(extra[start:end], dtype=torch.float64, device=device)
                response = quench_response(exact["rho"], n, t)
                arrays.update(time=extra[start:end], **{"truth/response": response.cpu().numpy()})
                if config["distribution"] == "regional" and manifest["trotter_audit"] is None:
                    take = min(32, len(c))
                    error = trotter_response(exact["rho"][:take], n, t[:take]) - response[:take]
                    manifest["trotter_audit"] = dict(instances=take, max_response_error=float(error.abs().max()),
                        response_rmse=float(error.square().mean().sqrt()),
                        scope="First up to 32 fixed test instances; finite diagnostic, not a uniform bound")
            else:
                negative = torch.as_tensor(extra[start:end], dtype=torch.float64, device=device)
                other = gibbs_evaluate(negative, n, family, 2.0)
                arrays["truth/probability/1"] = measurement_probabilities(exact["rho"], n).cpu().numpy()
                arrays["truth/probability/0"] = measurement_probabilities(other["rho"], n).cpu().numpy()
            filename = f"reference-{len(manifest['chunks']):05d}.npz"
            sha = write_npz(directory / filename, arrays)
            manifest["chunks"].append(dict(file=filename, sha256=sha, records=len(c)))
            write_json(path, manifest)
    synchronize(device)
    manifest.update(status="completed", last_invocation_seconds=time.perf_counter() - started)
    write_json(path, manifest)
    return manifest


def reference_chunks(directory):
    directory = Path(directory)
    manifest = read_json(directory / "reference.json")
    if manifest["status"] != "completed":
        raise ValueError("Incomplete evaluation references")
    for row in manifest["chunks"]:
        yield checked_npz(directory / row["file"], row["sha256"])


def evaluate(config, reference_config, model_directory, reference_directory, directory, device):
    """Compute test metrics for one model/domain pair for Tables I, S2, S3 and S5."""
    model_directory, reference_directory, directory = map(Path, (model_directory, reference_directory, directory))
    model_info = read_json(model_directory / "model.json")
    ref_info = read_json(reference_directory / "reference.json")
    if ref_info["binding"]["config"] != reference_config:
        raise ValueError("Reference data do not match the requested test ensemble")
    if model_info["binding"]["fit"] != config or model_info["status"] != "trained":
        raise ValueError("Model does not match the requested fit")
    if digest(model_directory / model_info["model_file"]) != model_info["model_sha256"]:
        raise ValueError("Changed model weights")
    binding = dict(fit=config, reference=reference_config, model_sha256=model_info["model_sha256"],
                   reference_manifest_sha256=digest(reference_directory / "reference.json"))
    path = directory / "result.json"
    if path.exists():
        saved = read_json(path)
        require_binding(saved, binding)
        checked_npz(directory / saved["arrays_file"], saved["arrays_sha256"])
        return saved
    model = load_model(model_directory / model_info["model_file"], device)
    task, n, family = config["task"], config["n"], config["family"]
    pieces = {}
    def append(name, value):
        pieces.setdefault(name, []).append(value.detach().cpu().numpy())
    started = time.perf_counter()
    with torch.inference_mode():
        for chunk in reference_chunks(reference_directory):
            c = torch.as_tensor(chunk["coeff"], dtype=torch.float64, device=device)
            if task in ("p3", "quench"):
                truth = torch.as_tensor(chunk["truth/response"], dtype=torch.float64, device=device)
                x = c if task == "p3" else torch.cat([c, torch.as_tensor(chunk["time"], device=device)[:, None]], 1)
                append("learned/mse", (model(x) - truth).square().mean(1))
                append("target/mean_square", truth.square().mean(1))
                for name, values in chunk.items():
                    if name.startswith("metric/"):
                        pieces.setdefault(name[7:], []).append(values)
            else:
                dim = 2**n
                basis = torch.arange(2, device=device).repeat_interleave(dim).repeat(len(c))
                outcome = torch.arange(dim, device=device).repeat(2 * len(c))
                expanded = c.repeat_interleave(2 * dim, 0)
                scores = model(screening_features(expanded, basis, outcome, n, family)).reshape(len(c), 2 * dim)
                positive = torch.as_tensor(chunk["truth/probability/1"], device=device)
                negative = torch.as_tensor(chunk["truth/probability/0"], device=device)
                decision = scores >= 0
                optimal = positive >= 1 / (2 * dim)
                append("learned/correct", ((positive * decision).sum(1) + (negative * ~decision).sum(1)) / 2)
                append("exact_measurement_Bayes/correct", ((positive * optimal).sum(1) + (negative * ~optimal).sum(1)) / 2)
    arrays = {k: np.concatenate(v) for k, v in pieces.items()}
    sha = write_npz(directory / "per-instance.npz", arrays)
    synchronize(device)
    result = dict(schema="gibbs.application-evaluation/v2", config_sha256=object_digest(binding),
                  binding=binding, status="evaluated", summary={k: dict(mean=float(v.mean()), instances=len(v))
                                                              for k, v in arrays.items()},
                  arrays_file="per-instance.npz", arrays_sha256=sha,
                  elapsed_seconds=time.perf_counter() - started,
                  exact_access="Evaluator only; discrimination averages exact measurement probabilities",
                  trotter_audit=read_json(reference_directory / "reference.json").get("trotter_audit"))
    write_json(path, result)
    return result


def write_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode())


def export_metrics(root):
    """Export precisely the results used in the manuscript tables and text."""
    root = Path(root)
    run = read_run(root)
    static, quench, classical = [], [], []
    seen_classical = set()
    for fit, reference in evaluation_pairs(run):
        path = root / "evaluations" / fit["id"] / reference["distribution"] / "result.json"
        result = read_json(path)
        cfg, ref = result["binding"]["fit"], result["binding"]["reference"]
        key = {k: cfg[k] for k in ("family", "n", "budget", "source_rep", "control")}
        key["distribution"] = ref["distribution"]
        if cfg["task"] == "quench":
            mse, signal = (result["summary"][k]["mean"] for k in ("learned/mse", "target/mean_square"))
            quench.append(dict(**key, mse=mse, target_mean_square=signal,
                               relative_rmse=math.sqrt(mse / signal) if signal > 0 else ""))
        else:
            names = ["learned/mse"] if cfg["task"] == "p3" else ["learned/correct"]
            if cfg["task"] == "p5" and cfg["control"] == "physical" and cfg["budget"] == max(run["profile"]["budgets"]):
                names.append("exact_measurement_Bayes/correct")
            for name in names:
                item = result["summary"][name]
                static.append(dict(task=cfg["task"], **key, metric=name, value=item["mean"],
                                   test_instances=item["instances"]))
        if cfg["task"] == "p3":
            ck = tuple(ref[k] for k in ("family", "n", "source_rep", "distribution"))
            if ck not in seen_classical:
                for method in ("nlce3", "free_fermion"):
                    if method + "/mse" not in result["summary"]:
                        continue
                    value = result["summary"][method + "/mse"]
                    violations = result["summary"][method + "/outside_physical_range"]
                    classical.append(dict(**{k: ref[k] for k in ("family", "n", "source_rep", "distribution")},
                        method=method, mse=value["mean"], instances=value["instances"],
                        outside_physical_range=round(violations["mean"] * violations["instances"])))
                seen_classical.add(ck)
    for name, rows in [("metrics.csv", static), ("quench.csv", quench), ("classical.csv", classical)]:
        write_csv(root / "tables" / name, rows)
    export_costs(root)
    update_provenance(root)


def export_costs(root):
    """Static-source counts and largest-budget physical-fit component timers."""
    root = Path(root)
    run = read_run(root)
    sources, fits = [], []
    for cfg in run["sources"]:
        if cfg["source_kind"] != "static":
            continue
        path = root / "sources" / cfg["id"] / "dataset.json"
        row = read_json(path)
        if row["status"] != "completed":
            continue
        lam = row["lam"]
        sources.append(dict(family=cfg["family"], n=cfg["n"], source_rep=cfg["source_rep"],
            attempts=row["attempts"], accepted_train=row["accepted"][0],
            accepted_validation=row["accepted"][1],
            rounds_per_output=cfg["N"], expected_cnot_per_output=cfg["N"] * (2 + 2 * (cfg["n"] - 1) / lam),
            source_kernel_seconds=row["source_seconds"], measurement_seconds=row["readout_seconds"]))
    for cfg in run["fits"]:
        if cfg["task"] == "quench" or cfg["control"] != "physical" or cfg["budget"] != max(run["profile"]["budgets"]):
            continue
        row = read_json(root / "models" / cfg["id"] / "model.json")
        data = read_json(root / "learning-inputs" / cfg["id"] / "learning-data.json")
        fits.append(dict(task=cfg["task"], family=cfg["family"], n=cfg["n"], budget=cfg["budget"],
            source_rep=cfg["source_rep"], control=cfg["control"], trial_count=row["trial_count"],
            learning_record_preparation_seconds=data["generation_seconds"],
            completed_trials_seconds=row["completed_trials_seconds"]))
    write_csv(root / "tables/source_costs.csv", sources)
    write_csv(root / "tables/fit_costs.csv", fits)


def update_provenance(root):
    root = Path(root)
    run = read_run(root)
    tables = root / "tables"
    snapshots = {}
    for directory, pattern in [("sources", "*/dataset.json"), ("learning-inputs", "*/learning-data.json"),
                               ("models", "*/model.json"), ("references", "*/reference.json")]:
        snapshots[directory] = {str(p.relative_to(root)): digest(p) for p in sorted((root / directory).glob(pattern))}
    profile = run["profile"]
    required = [root / "evaluations" / fit["id"] / ref["distribution"] / "result.json"
                for fit, ref in evaluation_pairs(run)]
    complete = (profile == load_profile("paper") and len(required) == 240 and all(p.exists() for p in required)
                and all((tables / name).exists() for name in ("metrics.csv", "quench.csv", "classical.csv", "timings.csv")))
    diagnostics = []
    for ref in run["references"]:
        if ref["task"] == "quench" and ref["distribution"] == "regional":
            path = root / "references" / ref["id"] / "reference.json"
            if path.exists():
                audit = read_json(path).get("trotter_audit")
                if audit is not None:
                    diagnostics.append(dict(family=ref["family"], n=ref["n"], source_rep=ref["source_rep"], **audit))
    manifest = dict(schema="gibbs.application-figure-data/v2", origin="new experiment run",
        run_sha256=digest(root / "run.json"), profile=profile,
        scope="New measured results from the declared manuscript design",
        paper_table_axes_complete=complete, source_bindings=snapshots,
        beta=2, sizes=profile["sizes"], families=profile["families"],
        main_budget=max(profile["budgets"]), source_repetitions=len(profile["repetitions"]),
        validation_records=profile["validation_records"], test_instances=profile["test_instances"],
        csv_sha256={p.name: digest(p) for p in sorted(tables.glob("*.csv"))},
        regional_trotter_checks=diagnostics,
        cost_scope=dict(shared_sources_counted_once=True,
            source_counts="All generated records, including the reserved partition and surplus",
            measurement_seconds="Static final measurement component",
            completed_trials_seconds="All completed hyperparameter trials including validation and model writes",
            learning_record_preparation_seconds="Separate generation of learner inputs, including source loading",
            comparison="These component timers exclude process startup; bundled manuscript GPU-process times include it",
            excludes="Failed/interrupted uncommitted work; not a GPU utilization integral or hardware preparation latency"))
    if (tables / "benchmark.json").exists():
        manifest["timing_design"] = read_json(tables / "benchmark.json")["design"]
        manifest["benchmark_manifest_sha256"] = digest(tables / "benchmark.json")
    write_json(tables / "provenance.json", manifest)
    return manifest
