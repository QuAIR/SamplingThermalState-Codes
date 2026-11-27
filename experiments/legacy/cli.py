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

"""Separate generation, training, evaluation and plotting for one experiment."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLED = ROOT / "experiments" / "data" / "legacy"


def main(task, argv=None, *, description=None):
    stages = ["generate", "evaluate", "plot"]
    if task == "classification":
        stages.insert(1, "train")
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument("stage", nargs="?", choices=stages, default="plot",
                        help="Default: plot. Each computing stage uses saved outputs from the previous stage.")
    parser.add_argument("--mode", choices=("cached", "small", "paper"), default="cached")
    parser.add_argument("--input", type=Path, help="Dataset/result root; cached plotting defaults to bundled inputs.")
    parser.add_argument("--output", type=Path, help="Run root; default: repository/results/legacy/MODE.")
    parser.add_argument("--figure-output", type=Path, help="PDF directory; default: OUTPUT/figures.")
    parser.add_argument("--device", default="cpu", help="cpu or an explicit CUDA device, such as cuda:0.")
    parser.add_argument("--seed", type=int, help="Generation seed; omit to use the profile seed.")
    parser.add_argument("--chunk-size", type=int, help="Generation/evaluation batch size.")
    parser.add_argument("--workers", type=int, default=1, help="Theory Monte Carlo workers during evaluation.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed generation/training with identical settings.")
    if task == "classification":
        parser.add_argument("--trained", type=Path, help="Training result root for evaluation, if different from INPUT.")
    args = parser.parse_args(argv)
    if args.mode == "cached" and args.stage != "plot":
        parser.error("cached mode only plots saved results; select small or paper for a computing stage")
    if args.seed is not None and args.stage != "generate":
        parser.error("--seed applies to generate; later stages reuse the saved dataset")
    if args.chunk_size is not None and args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.resume and args.stage not in ("generate", "train"):
        parser.error("--resume applies to generate or train")
    output = (args.output or ROOT / "results" / "legacy" / args.mode).resolve()
    source = (args.input or (BUNDLED if args.mode == "cached" else output)).resolve()
    if args.stage in ("train", "evaluate"):
        manifest = source / task / "dataset.json"
        metadata = json.loads(manifest.read_text())
        if metadata["config"]["profile"] != args.mode:
            raise ValueError("Selected mode does not match the saved dataset profile.")
    if args.stage == "generate":
        from .generate import generate
        result = generate(task, output=output, profile=args.mode, seed=args.seed,
                          device=args.device, chunk_size=args.chunk_size, resume=args.resume)
    elif args.stage == "train":
        from .train import train
        result = train(input=source, output=output, device=args.device, resume=args.resume)
    elif args.stage == "evaluate":
        from .evaluate import evaluate
        result = evaluate(task, input=source, output=output, device=args.device,
                          chunk_size=args.chunk_size, workers=args.workers,
                          trained=getattr(args, "trained", None))
    else:
        from experiments.plotting.tasks import render_task
        result = render_task(task, source, (args.figure_output or output / "figures").resolve())
    for path in result if isinstance(result, list) else [result]:
        print(path)
