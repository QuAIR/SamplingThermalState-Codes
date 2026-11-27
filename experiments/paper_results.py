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

"""Render Fig. 2, Figs. S2–S3 and Tables I, S2–S5 from selected NPZ and CSV inputs.

The output contains three PDFs and tables/application_tables.md. To render a new
run, select its evaluated state-data directory and its application tables directory."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-data", type=Path, default=ROOT / "experiments" / "data" / "legacy")
    parser.add_argument("--application-data", type=Path, default=ROOT / "experiments" / "data" / "applications")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "paper_results",
                        help="Local destination for the generated figures and tables. Each output path is printed.")
    parser.add_argument("--figures", nargs="+", choices=("experiment", "level_statistics", "classification"),
                        default=("experiment", "level_statistics", "classification"))
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--skip-tables", action="store_true")
    args = parser.parse_args(argv)
    if args.skip_figures and args.skip_tables:
        parser.error("select at least figures or tables")
    output = args.output.resolve()
    if not args.skip_figures:
        from experiments.plotting.figures import render_figures
        for path in render_figures(args.legacy_data.resolve(), output / "figures", figures=args.figures):
            print(path)
    if not args.skip_tables:
        from experiments.plotting.tables import render_tables
        for path in render_tables(args.application_data.resolve(), output / "tables"):
            print(path)


if __name__ == "__main__":
    main()
