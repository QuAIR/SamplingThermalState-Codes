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

"""Generate, fit and evaluate expectation prediction, discrimination and time evolution.

Table I and Tables S2–S4 use the prediction (p3) and discrimination (p5) tasks.
Table S5 uses quench. Benchmark measures the CPU queries for Tables I and S4.
The plot stage renders the selected CSVs as tables/application_tables.md."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("generate", "train", "evaluate", "benchmark", "plot"),
                        default="plot", help="Default: render the saved application tables.")
    parser.add_argument("--mode", choices=("cached", "small", "paper"), default="cached")
    parser.add_argument("--input", type=Path, help="CSV directory for plotting; defaults to bundled data or OUTPUT/tables.")
    parser.add_argument("--output", type=Path, help="Run directory; default: repository/results/applications/MODE.")
    parser.add_argument("--table-output", type=Path, help="Markdown directory; default: OUTPUT/tables.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, ...; auto selects the first available CUDA device.")
    parser.add_argument("--devices", nargs="+", help="Devices assigned round-robin to independent jobs.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--families", nargs="+", choices=("tfim", "mixed"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=(4, 6, 8))
    parser.add_argument("--tasks", "--task", nargs="+", choices=("p3", "p5", "quench"))
    parser.add_argument("--repetitions", nargs="+", type=int, choices=(0, 1, 2))
    parser.add_argument("--generate-part", choices=("all", "sources", "learning", "references"), default="all")
    parser.add_argument("--config", type=Path, help="Custom profile within the existing scientific design, during generate.")
    args = parser.parse_args(argv)
    if args.mode == "cached" and args.stage != "plot":
        parser.error("cached mode only renders saved tables; select small or paper for a computing stage")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.input is not None and args.stage != "plot":
        parser.error("--input selects saved CSVs for plot; computing stages reuse --output")
    output = (args.output or ROOT / "results" / "applications" / args.mode).resolve()
    if args.stage == "plot":
        from experiments.plotting.tables import render_tables
        data = (args.input or (ROOT / "experiments" / "data" / "applications"
                              if args.mode == "cached" else output / "tables")).resolve()
        for path in render_tables(data, (args.table_output or output / "tables").resolve()):
            print(path)
        return
    from experiments.applications.cli import main as run_stage
    command = [args.stage, "--output", str(output), "--profile", args.mode,
               "--device", args.device, "--workers", str(args.workers),
               "--generate-part", args.generate_part]
    for name in ("devices", "families", "sizes", "tasks", "repetitions"):
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name, *map(str, value)])
    if args.config is not None:
        command.extend(["--config", str(args.config.resolve())])
    run_stage(command)


if __name__ == "__main__":
    main()
