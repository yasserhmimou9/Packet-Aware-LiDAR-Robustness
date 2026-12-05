"""Regenerate main figures/tables using the preserved Phase010 plotting algorithms."""

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from release_tools.verify_results import ROOT, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.results)
    spec = importlib.util.spec_from_file_location(
        "preserved_phase010", ROOT / "scripts/run_phase_010.py"
    )
    preserved = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preserved)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "figures").mkdir(exist_ok=True)
    (args.output / "tables").mkdir(exist_ok=True)
    # Packaging-only I/O routing: no algorithm, model, metric or data changes.
    preserved.REPORT = args.output
    preserved.archive_csv = lambda name: pd.read_csv(
        args.results / "tables" / name, dtype={"model_seed": str}
    )
    comparison = pd.read_csv(args.results / "tables/CONDITION_COMPARISON.csv")
    pairs = pd.read_csv(args.results / "primary/PRIMARY_RECOMPUTED_PAIRS.csv")
    import shutil

    for source in (args.results / "publication_tables").glob("*.csv"):
        shutil.copyfile(source, args.output / "tables" / source.name)
    preserved.figures(comparison, pairs)
    preserved.manuscript_tables(comparison)
    print("Regenerated seven main figures and display tables from archived aggregates only.")


if __name__ == "__main__":
    main()
