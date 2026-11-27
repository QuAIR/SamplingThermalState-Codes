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

"""Independent generate, train, evaluate and benchmark commands."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

from gibbs.applications.io import digest, read_json, write_json
from .config import evaluation_pairs, initialize, load_profile, read_run, source_for


def _perform(item):
    """Execute one scientific stage for one independent configuration."""
    import torch
    stage, cfg, root_string, device, extra = item
    torch.set_default_dtype(torch.float64)
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    root = Path(root_string)
    if stage == "source":
        from gibbs.applications.data import generate_source
        result = generate_source(cfg, root / "sources" / cfg["id"], device)
    elif stage == "learning-input":
        from gibbs.applications.data import prepare_learning
        result = prepare_learning(cfg, root / "sources" / extra["source"], root / "learning-inputs" / cfg["id"],
                                  extra["validation_records"], device)
    elif stage == "reference":
        from .evaluation import generate_reference
        result = generate_reference(cfg, root / "sources" / extra["source"], root / "references" / cfg["id"], device)
    elif stage == "train":
        from .training import train
        result = train(cfg, extra["models"], root / "learning-inputs" / cfg["id"], root / "models" / cfg["id"], device)
    elif stage == "evaluate":
        from .evaluation import evaluate
        ref = extra["reference"]
        result = evaluate(cfg, ref, root / "models" / cfg["id"], root / "references" / ref["id"],
                          root / "evaluations" / cfg["id"] / ref["distribution"], device)
    else:
        raise ValueError(stage)
    return dict(stage=stage, id=cfg["id"], status=result["status"])


def execute(items, workers):
    if workers == 1:
        for item in items:
            print(json.dumps(_perform(item)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for result in pool.map(_perform, items):
                print(json.dumps(result), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("generate", "train", "evaluate", "benchmark"))
    p.add_argument("--output", type=Path, required=True, help="Run directory; subsequent stages reuse its run.json")
    p.add_argument("--profile", choices=("paper", "small"), help="Default for a new run: small")
    p.add_argument("--config", type=Path, help="Custom profile JSON within the scientific design")
    p.add_argument("--families", nargs="+", choices=("tfim", "mixed"))
    p.add_argument("--sizes", nargs="+", type=int, choices=(4, 6, 8))
    p.add_argument("--tasks", "--task", nargs="+", choices=("p3", "p5", "quench"))
    p.add_argument("--repetitions", nargs="+", type=int, choices=(0, 1, 2))
    p.add_argument("--device", default="auto", help="cpu, cuda:0, ...; auto uses the first visible CUDA device")
    p.add_argument("--devices", nargs="+", help="Explicit devices assigned round-robin to independent jobs")
    p.add_argument("--workers", type=int, default=1, help="Concurrent jobs; use independent output directories for external grouping")
    p.add_argument("--generate-part", choices=("all", "sources", "learning", "references"), default="all",
                   help="Independently generate physical sources, learner bundles, or evaluator references")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("workers must be positive")
    root = args.output.resolve()
    if args.stage == "generate":
        profile = load_profile(args.profile or "small", args.config)
        for name in ("families", "sizes", "tasks", "repetitions"):
            value = getattr(args, name)
            if value is not None:
                profile[name] = value
        run = initialize(root, profile)
    else:
        run = read_run(root)
        if args.profile is not None and args.profile != run["profile"]["name"]:
            raise ValueError("Profile does not match the existing run")
        if args.config:
            raise ValueError("Set a custom profile during generate, not a later stage")
        for name in ("families", "sizes", "tasks", "repetitions"):
            if getattr(args, name) is not None and getattr(args, name) != run["profile"][name]:
                raise ValueError("Grouping filters differ from the existing run; use a separate output directory")
    devices = args.devices or [args.device]
    def items(stage, rows, extra):
        return [(stage, row, str(root), devices[i % len(devices)], extra(row)) for i, row in enumerate(rows)]
    if args.stage == "generate":
        if args.generate_part in ("all", "sources"):
            execute(items("source", run["sources"], lambda _: {}), args.workers)
        if args.generate_part in ("all", "learning"):
            execute(items("learning-input", run["fits"], lambda row: dict(source=source_for(run, row)["id"],
                          validation_records=run["profile"]["validation_records"])), args.workers)
        if args.generate_part in ("all", "references"):
            execute(items("reference", run["references"], lambda row: dict(source=source_for(run, row)["id"])), args.workers)
    elif args.stage == "train":
        execute(items("train", run["fits"], lambda _: dict(models=run["profile"]["models"])), args.workers)
    elif args.stage == "evaluate":
        jobs = []
        for fit, ref in evaluation_pairs(run):
            jobs.append(("evaluate", fit, str(root), devices[len(jobs) % len(devices)], dict(reference=ref)))
        execute(jobs, args.workers)
        from .evaluation import export_metrics
        export_metrics(root)
    else:
        if args.workers != 1:
            raise ValueError("Benchmark uses one CPU thread and one process")
        from .benchmark import benchmark
        print(json.dumps(benchmark(root, run)), flush=True)
    write_json(root / (args.stage + "-complete.json"), dict(stage=args.stage, status="completed",
               run_sha256=digest(root / "run.json"), part=args.generate_part if args.stage == "generate" else None))


if __name__ == "__main__":
    main()
