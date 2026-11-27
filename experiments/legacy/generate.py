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

"""Generate the state-based inputs for Fig. 2(a–c), Fig. S2 and Fig. S3."""

import argparse
import json
from pathlib import Path

from .common import build_model, sampling_points, write_json
from .config import DEFAULT_OUTPUT, TASKS, experiment_config


def _prepare_destination(output, config, resume):
    directory = Path(output) / config["task"]
    if directory.exists():
        if not resume:
            raise FileExistsError(f"{directory} exists; use another output directory or --resume.")
        old = json.loads((directory / "configuration.json").read_text(encoding="utf-8"))
        if old != config:
            raise ValueError("Resume requires identical scientific and runtime settings.")
    else:
        directory.mkdir(parents=True)
        write_json(directory / "configuration.json", config)
    return directory


def _arrays(directory, count, n, terms, *, prefix="", states=True, labels=False):
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    shapes = {"coef": ((count, terms), np.float64)}
    if states:
        shapes["rho"] = ((count, 2**n, 2**n), np.complex128)
    if labels:
        shapes.update(labels=((count,), np.float64), weights=((count,), np.float64))
    else:
        shapes["log_probability"] = ((count,), np.float64)
    return {
        key: np.lib.format.open_memmap(directory / f"{prefix}{key}.npy", mode="w+", dtype=dtype, shape=shape)
        for key, (shape, dtype) in shapes.items()
    }


def _flush(arrays):
    for value in arrays.values():
        value.flush()


def _completed(path):
    if not path.is_file():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("complete") and all((path.parent / name).is_file() for name in metadata["files"]):
        return metadata
    return None


def _generate_sampling(directory, config):
    import numpy as np
    from gibbs.algorithm import iter_thermal_samples

    n, hamiltonian, initial = build_model(config)
    xi, points = sampling_points(config, hamiltonian)
    words = list(hamiltonian.pauli_words)
    keep_states = config["task"] != "distribution"
    results = []
    for point in points:
        destination = directory / point["name"]
        done_path = destination / "point.json"
        completed = _completed(done_path)
        if completed is not None:
            results.append(completed)
            continue
        arrays = _arrays(destination, config["samples"], n, len(words), states=keep_states)
        cursor = 0
        for batch in iter_thermal_samples(
            n, point["beta"], hamiltonian, config["samples"], point["num_step"],
            init_state=initial, seed=config["seed"], device=config["device"], chunk_size=config["chunk_size"],
        ):
            stop = cursor + len(batch.coefficients)
            arrays["coef"][cursor:stop] = batch.coefficients
            arrays["log_probability"][cursor:stop] = batch.log_probability
            if keep_states:
                arrays["rho"][cursor:stop] = batch.density_matrix.numpy()
            cursor = stop
        _flush(arrays)
        metadata = dict(point, complete=True, samples=cursor, seed=config["seed"],
                        files=[f"{key}.npy" for key in arrays])
        if cursor != config["samples"]:
            raise RuntimeError("Incomplete sampling stream.")
        write_json(done_path, metadata)
        results.append(metadata)
        del arrays
        print(f"Generated {config['task']}/{point['name']}: {cursor} samples", flush=True)
    if initial is not None:
        np.save(directory / "initial_state.npy", initial.detach().cpu().numpy(), allow_pickle=False)
    return dict(complete=True, config=config, n=n, xi=xi, pauli_words=words, points=results)


def _weights(coefficient, config, xi):
    import numpy as np

    boundary = config["barrier"] * xi
    sigmoid = 1.0 / (1.0 + np.exp(-(np.abs(coefficient) - boundary) / (0.25 * boundary)))
    return config["w_min"] + (1.0 - config["w_min"]) * sigmoid


def _generate_classification(directory, config):
    import numpy as np
    import torch
    from gibbs.algorithm import iter_thermal_samples
    from gibbs.property import reference_states
    from gibbs.runtime import configure_runtime

    n, hamiltonian, _ = build_model(config)
    words = list(hamiltonian.pauli_words)
    xi = 3.0
    runs = []
    for repeat in range(config["repeats"]):
        destination = directory / f"repeat{repeat:02d}"
        completed = _completed(destination / "run.json")
        if completed is not None:
            runs.append(completed)
            continue
        # Each trial uses independent source, test, and training seeds.
        source_seed = config["seed"] + 1000003 * repeat
        test_seed = source_seed + 1
        training_seed = source_seed + 2
        arrays = _arrays(destination, config["samples_per_repeat"], n, len(words), prefix="train_", labels=True)
        cursor = drawn = 0
        stream = iter_thermal_samples(
            n, config["beta"], hamiltonian, None, config["num_step"],
            seed=source_seed, device=config["device"], chunk_size=config["chunk_size"],
        )
        try:
            for batch in stream:
                drawn += len(batch.coefficients)
                keep = np.flatnonzero(np.abs(batch.coefficients[:, -1]) >= config["barrier"] * xi)
                keep = keep[:config["samples_per_repeat"] - cursor]
                if not len(keep):
                    continue
                stop = cursor + len(keep)
                coefficients = batch.coefficients[keep]
                arrays["rho"][cursor:stop] = batch.density_matrix.numpy()[keep]
                arrays["coef"][cursor:stop] = coefficients
                arrays["labels"][cursor:stop] = np.sign(coefficients[:, -1])
                arrays["weights"][cursor:stop] = _weights(coefficients[:, -1], config, xi)
                cursor = stop
                if cursor == config["samples_per_repeat"]:
                    break
        finally:
            stream.close()
        _flush(arrays)
        train_files = [f"train_{key}.npy" for key in arrays]
        del arrays

        configure_runtime(config["device"], test_seed)
        arrays = _arrays(destination, config["test_samples"], n, len(words), prefix="test_", labels=True)
        cursor = 0
        with torch.no_grad():
            while cursor < config["test_samples"]:
                # Sample uniformly on the outer box with its central cube removed.
                coefficients = (2 * torch.rand((config["chunk_size"], len(words)), device=config["device"]) - 1).double()
                keep = (coefficients.abs() >= config["barrier"]).any(dim=1)
                coefficients = coefficients[keep][:config["test_samples"] - cursor].cpu().numpy()
                if not len(coefficients):
                    continue
                stop = cursor + len(coefficients)
                states = reference_states(coefficients, words, config["beta"], device=config["device"])
                arrays["rho"][cursor:stop] = states.cpu().numpy()
                arrays["coef"][cursor:stop] = coefficients
                arrays["labels"][cursor:stop] = np.sign(coefficients[:, -1])
                arrays["weights"][cursor:stop] = _weights(coefficients[:, -1], config, xi)
                cursor = stop
        _flush(arrays)
        metadata = dict(complete=True, directory=destination.name, repeat=repeat,
                        source_seed=source_seed, test_seed=test_seed, training_seed=training_seed,
                        accepted_training_samples=config["samples_per_repeat"], drawn_source_samples=drawn,
                        test_samples=config["test_samples"],
                        files=train_files + [f"test_{key}.npy" for key in arrays])
        write_json(destination / "run.json", metadata)
        runs.append(metadata)
        del arrays
        print(f"Generated classification/{destination.name}: finite training and test arrays", flush=True)
    return dict(complete=True, config=config, n=n, xi=xi, pauli_words=words, runs=runs)


def generate(task, *, output=DEFAULT_OUTPUT, profile="small", seed=None, device="cpu", chunk_size=None, resume=False):
    from gibbs.runtime import configure_runtime

    config = experiment_config(task, profile, seed=seed, chunk_size=chunk_size)
    config["device"] = device
    configure_runtime(device)
    directory = _prepare_destination(output, config, resume)
    existing = directory / "dataset.json"
    # Always inspect per-point/run completion records during resume. A stale
    # top-level manifest cannot make missing arrays count as completed data.
    metadata = (_generate_classification if task == "classification" else _generate_sampling)(directory, config)
    write_json(existing, metadata)
    return existing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--profile", choices=("small", "paper", "smoke9"), default="small")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--resume", action="store_true", help="Reuse completed points with identical configuration; restart incomplete points.")
    args = parser.parse_args(argv)
    print(generate(**vars(args)))


if __name__ == "__main__":
    main()
