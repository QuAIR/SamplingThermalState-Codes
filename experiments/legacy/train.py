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

"""Train Fig. S3’s classifier on generated records and save every iteration checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

from .common import classifier_circuit, load_dataset, set_classifier_parameters, write_json
from .config import DEFAULT_OUTPUT


def train(*, input=DEFAULT_OUTPUT, output=None, device="cpu", resume=False):
    import numpy as np
    import torch
    from quairkit.database import zero_state
    from quairkit.loss import Measure
    from gibbs.runtime import configure_runtime
    from gibbs.sampler import ThermalStateSampler

    source, metadata = load_dataset(input, "classification")
    config = metadata["config"]
    target = Path(output if output is not None else input) / "classification" / "training"
    source_hash = hashlib.sha256((source / "dataset.json").read_bytes()).hexdigest()
    provenance = dict(dataset_sha256=source_hash, device=device, config=config,
                      parameter_binding="registered_tensor_copy_v1")
    if target.exists():
        if not resume:
            raise FileExistsError(f"{target} exists; use another output directory or --resume.")
        if json.loads((target / "configuration.json").read_text()) != provenance:
            raise ValueError("Training resume requires the same dataset and settings.")
    else:
        target.mkdir(parents=True)
        write_json(target / "configuration.json", provenance)

    completed = []
    for run in metadata["runs"]:
        destination = target / run["directory"]
        done = destination / "run.json"
        if resume and done.is_file():
            record = json.loads(done.read_text())
            if record.get("complete") and all((destination / x).is_file() for x in ("parameters.npy", "losses.npy")):
                completed.append(record)
                continue
        destination.mkdir(parents=True, exist_ok=True)
        configure_runtime(device, run["training_seed"])
        samples = ThermalStateSampler(source / run["directory"], device=device)
        circuit = classifier_circuit()
        theta = torch.nn.Parameter(circuit.param.detach().clone())
        parameter_count = theta.numel()
        if parameter_count != config["parameter_count"]:
            raise ValueError(f"Classifier has {parameter_count} parameters, expected {config['parameter_count']}.")
        required = config["iterations"] * config["training_batch"] * (1 + 2 * parameter_count)
        if samples.remaining != required:
            raise ValueError(f"Training requires exactly {required} pre-generated samples; found {samples.remaining}.")
        measure = Measure()
        ancilla = zero_state(1)

        @torch.no_grad()
        def loss_at(parameters):
            set_classifier_parameters(circuit, parameters)
            states, labels, weights = samples.get_train_sample(config["training_batch"])
            probabilities = measure(circuit(ancilla.kron(states)), 0)
            predictions = 2 * torch.multinomial(probabilities, 1).squeeze(-1) - 1
            return (1 - (predictions * labels * weights).sum() / weights.sum()) / 2

        optimizer = torch.optim.Adam([theta], lr=config["learning_rate"], betas=(0.9, 0.999), eps=1e-8)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.75, patience=10, min_lr=1e-4,
        )
        losses = np.empty(config["iterations"], dtype=np.float64)
        parameters = np.empty((config["iterations"], parameter_count), dtype=np.float64)
        for iteration in range(config["iterations"]):
            loss = loss_at(theta)
            gradient = torch.zeros_like(theta)
            for index in range(parameter_count):
                plus, minus = theta.detach().clone(), theta.detach().clone()
                plus[index] += torch.pi / 2
                minus[index] -= torch.pi / 2
                # Each shifted circuit consumes a fresh pre-generated batch,
                # matching the original single-shot parameter-shift procedure.
                gradient[index] = (loss_at(plus) - loss_at(minus)) / 2
            optimizer.zero_grad(set_to_none=True)
            theta.grad = gradient
            optimizer.step()
            scheduler.step(loss.item())
            losses[iteration] = loss.item()
            parameters[iteration] = theta.detach().cpu().numpy()
            if iteration % max(1, config["iterations"] // 20) == 0 or iteration == config["iterations"] - 1:
                print(f"{run['directory']} iteration {iteration + 1}/{config['iterations']}: loss={loss.item():.6f}", flush=True)
        if samples.remaining:
            raise RuntimeError("Unexpected unconsumed training samples.")
        np.save(destination / "parameters.npy", parameters, allow_pickle=False)
        np.save(destination / "losses.npy", losses, allow_pickle=False)
        record = dict(complete=True, directory=run["directory"], seed=run["training_seed"],
                      consumed_samples=required, parameter_count=parameter_count,
                      checkpoint_policy="all iterations; no test-based checkpoint selection")
        write_json(done, record)
        completed.append(record)
    write_json(target / "training.json", dict(complete=True, **provenance, runs=completed))
    return target / "training.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    print(train(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
