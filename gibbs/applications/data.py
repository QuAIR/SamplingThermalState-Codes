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

"""Generate physical and explicitly labelled ideal one-shot classical records.

Generation is independent of training. Exact means, probabilities and hidden
trajectories are never written into the learner's train/validation bundles.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .dynamics import evolve_trotter, measure_complex_once
from .io import (batch_seed, checked_npz, digest, object_digest, read_json,
                 require_binding, synchronize, write_json, write_npz)
from .physics import (dense_paulis, gibbs_evaluate, measure_once, real_hadamard,
                      source_batch, terms)
from .records import make_pairs, partitions, response_records


def generate_source(config, directory, device):
    """Resume at committed shard boundaries, without storing hidden pure states."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "dataset.json"
    n, family, steps = config["n"], config["family"], config["N"]
    lam = len(terms(n, family))
    targets = np.asarray(config["partition_targets"], dtype=np.int64)
    if config["source_kind"] not in ("static", "quench"):
        raise ValueError("Unknown source kind")
    if config["source_kind"] == "quench" and config["quench_steps"] != 128:
        raise ValueError("The declared quench uses exactly 128 symmetric steps")
    if path.exists():
        manifest = read_json(path)
        require_binding(manifest, config)
        for shard in manifest["shards"]:
            if digest(directory / shard["file"]) != shard["sha256"]:
                raise ValueError("Changed source shard")
        if manifest["status"] == "completed":
            return manifest
    else:
        manifest = dict(schema="gibbs.classical-records/v3", config_sha256=object_digest(config),
                        config=config, id=config["id"], pairing_seed=config.get("pairing_seed"), n=n, family=family, N=steps,
                        lam=lam, beta=config["beta"], readout="mixed", shards=[], attempts=0,
                        accepted=[0, 0, 0], status="generating",
                        basis_convention="0=Z, 1=X; q0 is the least significant bit",
                        source_seconds=0.0, readout_seconds=0.0,
                        physical_access="one fresh source output and one measurement per record")
    cap = 20 * int(targets.sum())
    start = time.perf_counter()
    with torch.no_grad():
        while np.any(np.asarray(manifest["accepted"]) < targets):
            if manifest["attempts"] >= cap:
                raise RuntimeError("Source record quota was not met; no completed manifest was written")
            index = len(manifest["shards"])
            size = min(config["batch_size"], cap - manifest["attempts"])
            batch = source_batch(n, family, config["beta"], steps, size,
                                 batch_seed(config["seed"], index, "source"), str(device))
            counts = batch["counts"].cpu().numpy()
            part = partitions(counts, steps, lam, n, family)
            synchronize(device)
            began_readout = time.perf_counter()
            extra = {}
            if config["source_kind"] == "quench":
                generator = torch.Generator(device=device).manual_seed(
                    batch_seed(config["seed"], index, "quench-and-readout"))
                times = 2 * torch.rand(size, dtype=torch.float64, device=device, generator=generator)
                basis = torch.randint(2, (size,), device=device, generator=generator)
                evolved = evolve_trotter(batch["psi"], n, times, config["quench_steps"])
                outcome = measure_complex_once(evolved, n, generator, basis)
                extra["time"] = times.cpu().numpy()
                del evolved
            else:
                basis, outcome = measure_once(batch["psi"], n, batch["generator"])
            arrays = dict(counts=counts, partition=part, basis=basis.cpu().numpy().astype(np.int8),
                          outcome=outcome.cpu().numpy(),
                          source_index=index * config["batch_size"] + np.arange(size), **extra)
            synchronize(device)
            readout_seconds = time.perf_counter() - began_readout
            filename = f"records-{index:05d}.npz"
            sha = write_npz(directory / filename, arrays)
            manifest["shards"].append(dict(file=filename, sha256=sha, records=size))
            manifest["attempts"] += size
            manifest["accepted"] = (np.asarray(manifest["accepted"]) +
                                    np.bincount(part, minlength=3)).tolist()
            manifest["source_seconds"] += batch["sampling_seconds"]
            manifest["readout_seconds"] += readout_seconds
            write_json(path, manifest)
            del batch
    manifest.update(status="completed", physical_source_steps=manifest["attempts"] * steps,
                    measurements=manifest["attempts"], last_invocation_seconds=time.perf_counter() - start)
    write_json(path, manifest)
    return manifest


def load_records(directory):
    directory = Path(directory)
    manifest = read_json(directory / "dataset.json")
    if manifest["status"] != "completed":
        raise ValueError("The source dataset is incomplete")
    pieces = [checked_npz(directory / row["file"], row["sha256"]) for row in manifest["shards"]]
    return manifest, {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def discrimination_features(claimed, basis, outcome, n, family):
    values, mask = response_records(basis, outcome, n, family)
    observed = values * mask
    return np.concatenate([claimed, observed, mask.astype(float), claimed * observed], axis=1)


def make_view(meta, records, task, budget, partition):
    counts = records["counts"]
    physical = counts * (meta["lam"] / meta["N"])
    basis, outcome = records["basis"], records["outcome"]
    rows = np.flatnonzero(records["partition"] == partition)
    if task == "p5":
        # Pairing is fixed by an explicit seed, independently of names and paths.
        pairs = make_pairs(counts, records["partition"], np.random.default_rng(
            meta["pairing_seed"]))
        source, candidate = pairs["source"], pairs["candidate"]
        claimed = physical[candidate]
        basis, outcome = basis[source], outcome[source]
        x = discrimination_features(claimed, basis, outcome, meta["n"], meta["family"])
        y = pairs["target"][:, None].astype(float)
        mask = np.ones_like(y, dtype=bool)
        rows = np.flatnonzero(records["partition"][source] == partition)
        if budget % 2 or not np.all(pairs["pair"][rows[:budget]][::2] ==
                                  pairs["pair"][rows[:budget]][1::2]):
            raise ValueError("Discrimination budget must preserve whole pairs")
        physical = physical[source]
    elif task in ("p3", "quench"):
        x = physical if task == "p3" else np.concatenate([physical, records["time"][:, None]], axis=1)
        y, mask = response_records(basis, outcome, meta["n"], "mixed" if task == "quench" else meta["family"])
    else:
        raise ValueError(task)
    rows = rows[:budget]
    if len(rows) != budget:
        raise ValueError(f"Insufficient complete records for {task}: {len(rows)}/{budget}")
    # Additional arrays below are private to generation and are never serialized as features.
    return dict(x=x[rows], y=y[rows], mask=mask[rows], basis=basis[rows], outcome=outcome[rows],
                physical=physical[rows], times=records["time"][rows] if task == "quench" else None)


def ideal_outcomes(view, meta, config, partition, device):
    """One oracle-control draw per record, with the original RNG/block order."""
    n, family, task = meta["n"], meta["family"], config["task"]
    if task == "quench":
        raise ValueError("The time-evolution experiment uses physical and shuffled records")
    gen = torch.Generator(device=device).manual_seed(batch_seed(config["seed"], partition, "ideal-one-shot"))
    out = []
    block_size = config["oracle_batch_size"]
    with torch.no_grad():
        for start in range(0, len(view["physical"]), block_size):
            end = min(start + block_size, len(view["physical"]))
            basis = torch.as_tensor(view["basis"][start:end], device=device)
            c = torch.as_tensor(view["physical"][start:end], device=device)
            rho = gibbs_evaluate(c, n, family, meta["beta"])["rho"]
            z = rho.diagonal(dim1=-2, dim2=-1).clamp_min(0)
            transformed = real_hadamard(real_hadamard(rho, n).transpose(-1, -2), n).transpose(-1, -2)
            x = transformed.diagonal(dim1=-2, dim2=-1).clamp_min(0)
            z = z / z.sum(1, keepdim=True)
            x = x / x.sum(1, keepdim=True)
            probability = torch.where(basis[:, None] == 0, z, x).clamp_min(0)
            observed = torch.multinomial(probability, 1, generator=gen).squeeze(1)
            out.append(observed.cpu().numpy())
    return np.concatenate(out)


def prepare_learning(config, source_directory, directory, validation_records, device):
    """Persist only x/y/mask. Training cannot reach simulator or oracle fields."""
    directory = Path(directory)
    path = directory / "learning-data.json"
    binding = dict(fit=config, validation_records=validation_records,
                   source_manifest_sha256=digest(Path(source_directory) / "dataset.json"))
    if path.exists():
        manifest = read_json(path)
        require_binding(manifest, binding)
        for row in manifest["partitions"]:
            checked_npz(directory / row["file"], row["sha256"])
        return manifest
    started = time.perf_counter()
    meta, records = load_records(source_directory)
    entries = []
    for partition, budget, name in [(0, config["budget"], "train"), (1, validation_records, "validation")]:
        view = make_view(meta, records, config["task"], budget, partition)
        if config["control"] == "ideal_gibbs":
            outcome = ideal_outcomes(view, meta, config, partition, device)
            if config["task"] == "p5":
                lam = meta["lam"]
                view["x"] = discrimination_features(view["x"][:, :lam], view["basis"], outcome,
                                                      meta["n"], meta["family"])
            else:
                view["y"], view["mask"] = response_records(view["basis"], outcome, meta["n"],
                    "mixed" if config["task"] == "quench" else meta["family"])
        elif config["control"] == "shuffle" and partition == 0:
            rng = np.random.default_rng(batch_seed(config["seed"], partition, "shuffle-control"))
            if config["task"] == "p5":
                view["y"] = view["y"].copy()
                for i in range(0, budget, 2):
                    if rng.integers(2):
                        view["y"][i:i + 2] = view["y"][i:i + 2][::-1]
            else:
                order = rng.permutation(budget)
                view["y"], view["mask"] = view["y"][order], view["mask"][order]
        elif config["control"] not in ("physical", "shuffle"):
            raise ValueError(config["control"])
        arrays = {k: np.asarray(view[k]) for k in ("x", "y", "mask")}
        filename = name + ".npz"
        sha = write_npz(directory / filename, arrays)
        entries.append(dict(partition=name, file=filename, sha256=sha, records=budget))
    synchronize(device)
    manifest = dict(schema="gibbs.learning-inputs/v2", config_sha256=object_digest(binding),
                    binding=binding, partitions=entries, status="completed", learner_fields=["x", "y", "mask"],
                    exact_targets_present=False, physical_source_claim=config["control"] == "physical",
                    generation_seconds=time.perf_counter() - started,
                    timing_scope="This invocation includes source loading, task views, optional oracle draws and serialization")
    write_json(path, manifest)
    return manifest
