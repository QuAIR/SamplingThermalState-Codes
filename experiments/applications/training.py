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

"""Fit the models for Tables I and S2–S5 using the validation loss to select hyperparameters."""
from __future__ import annotations

import io
import math
from pathlib import Path
import time

import torch

from gibbs.applications.io import (atomic_bytes, batch_seed, checked_npz, digest, object_digest,
                                   read_json, require_binding, synchronize, write_json)
from .models import Supervised, loss_per_record


def cpu_state(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def save_torch(path, value):
    stream = io.BytesIO()
    torch.save(value, stream)
    atomic_bytes(path, stream.getvalue())


def validation_loss(model, data, task):
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(data["x"]), 4096):
            part = slice(start, start + 4096)
            values.append(loss_per_record(model, data["x"][part], data["y"][part], data["mask"][part], task))
    return float(torch.cat(values).mean())


def train(config, settings, input_directory, directory, device):
    """Each completed trial is reusable; an interrupted trial restarts its seed."""
    input_directory, directory = Path(input_directory), Path(directory)
    manifest = read_json(input_directory / "learning-data.json")
    if manifest["status"] != "completed" or manifest["learner_fields"] != ["x", "y", "mask"]:
        raise ValueError("Incomplete or unrecognized learner inputs")
    if manifest["binding"]["fit"] != config:
        raise ValueError("Learning data belong to a different fit")
    binding = dict(fit=config, settings=settings, learning_data_sha256=digest(input_directory / "learning-data.json"))
    path = directory / "model.json"
    if path.exists():
        result = read_json(path)
        require_binding(result, binding)
        if digest(directory / result["model_file"]) != result["model_sha256"]:
            raise ValueError("Changed selected model")
        return result
    data = {}
    for row in manifest["partitions"]:
        arrays = checked_npz(input_directory / row["file"], row["sha256"])
        if set(arrays) != {"x", "y", "mask"}:
            raise ValueError("Unexpected learner fields")
        data[row["partition"]] = {k: torch.as_tensor(v, dtype=torch.float64, device=device) for k, v in arrays.items()}
    training, validation = data["train"], data["validation"]
    hypers = [dict(lr=lr, weight_decay=wd) for lr in settings["learning_rates"] for wd in settings["weight_decay"]]
    started = time.perf_counter()
    trials = []
    for trial, hyper in enumerate(hypers):
        trial_path = directory / f"trial-{trial:02d}.json"
        if trial_path.exists():
            row = read_json(trial_path)
            require_binding(row, binding)
            if row["hyperparameters"] != hyper or digest(directory / row["model_file"]) != row["model_sha256"]:
                raise ValueError("Changed completed training trial")
            trials.append(row)
            continue
        seed = batch_seed(config["seed"], trial, "optimizer")
        synchronize(device)
        trial_started = time.perf_counter()
        torch.manual_seed(seed)
        if str(device).startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        model = Supervised(training["x"], training["y"].shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=hyper["lr"], weight_decay=hyper["weight_decay"])
        gen = torch.Generator(device=device).manual_seed(seed + 1)
        best, best_epoch, stale, state = math.inf, 0, 0, None
        history = []
        for epoch in range(settings["max_epochs"]):
            model.train()
            order = torch.randperm(len(training["x"]), device=device, generator=gen)
            for start in range(0, len(order), settings["batch_size"]):
                ids = order[start:start + settings["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_per_record(model, training["x"][ids], training["y"][ids],
                                       training["mask"][ids], config["task"]).mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
            value = validation_loss(model, validation, config["task"])
            history.append(dict(epoch=epoch + 1, validation_loss=value))
            if value < best - settings["early_stop_min_delta"]:
                best, best_epoch, state, stale = value, epoch + 1, cpu_state(model.state_dict()), 0
            else:
                stale += 1
            if stale >= settings["early_stop_patience"]:
                break
        if state is None:
            raise ValueError("No finite validation checkpoint")
        filename = f"model-trial-{trial:02d}.pt"
        save_torch(directory / filename, state)
        synchronize(device)
        row = dict(config_sha256=object_digest(binding), trial=trial, hyperparameters=hyper,
                   best_validation=best, best_epoch=best_epoch, epochs=len(history), history=history,
                   model_file=filename, model_sha256=digest(directory / filename),
                   elapsed_seconds=time.perf_counter() - trial_started)
        write_json(trial_path, row)
        trials.append(row)
    best = min(trials, key=lambda x: x["best_validation"])
    synchronize(device)
    result = dict(schema="gibbs.application-model/v2", config_sha256=object_digest(binding),
                  binding=binding, status="trained", model_file=best["model_file"],
                  model_sha256=best["model_sha256"], best_trial=best["trial"],
                  validation_loss=best["best_validation"], trial_count=len(trials),
                  selection="minimum validation loss; test references are never loaded",
                  elapsed_seconds=time.perf_counter() - started,
                  completed_trials_seconds=sum(row["elapsed_seconds"] for row in trials),
                  timing_scope="Completed optimizer trials including validation and model writes; excludes generation and process startup")
    write_json(path, result)
    return result
