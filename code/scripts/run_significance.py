"""Execute statistical series from the fixed, portable pools (CPU by default)."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from clusterization.backend import Backend
from clusterization.significance import (
    BUDGETS, dataset_comparison, domain_comparison, load_inputs, summarize, trials,
    switching_comparison, dataset_ranks, exploratory_associations,
)
from clusterization.storage import environment, file_hash


def main():
    parser = argparse.ArgumentParser()
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--inputs", type=Path, default=project / "fixtures/significance_inputs.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--ci-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.repeats < 2 or args.bootstrap < 2 or args.ci_draws < 100 or 20 not in args.budgets:
        parser.error("Require repeats >=2, bootstrap >=2, ci-draws >=100 and budget 20")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "run_manifest.json"
    manifest.write_text(json.dumps({"status": "incomplete"}))
    start = perf_counter()
    backend = Backend(args.backend)
    frames, catalog = [], []
    for name, info, data in load_inputs(args.inputs):
        before = perf_counter()
        block = pd.DataFrame(trials(name, info, data, args.repeats, sorted(set(args.budgets)),
                                    args.bootstrap, backend, args.seed))
        frames.append(block)
        catalog.append(dict(dataset=name, **{k: info[k] for k in ("cohort", "domain", "n", "classes", "reserve", "test")},
                            candidates=len(info["candidates"]), seconds=perf_counter()-before))
        print(f"{name}: {len(block)} conditions; {catalog[-1]['seconds']:.1f} s", flush=True)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(args.out / "draws.csv", index=False)
    pd.DataFrame(catalog).to_csv(args.out / "datasets.csv", index=False)
    summary = summarize(raw, args.ci_draws, args.seed)
    summary.to_csv(args.out / "summary.csv", index=False)
    dataset_comparison(summary, args.seed, args.ci_draws).to_csv(args.out / "dataset_comparison.csv", index=False)
    domain_comparison(summary).to_csv(args.out / "domain_comparison.csv", index=False)
    switching, risk = switching_comparison(raw, args.ci_draws, args.seed)
    switching.to_csv(args.out / "switching_baselines.csv", index=False)
    risk.to_csv(args.out / "risk_comparison.csv", index=False)
    ranks, friedman = dataset_ranks(raw)
    ranks.to_csv(args.out / "dataset_ranks.csv", index=False)
    friedman.to_csv(args.out / "friedman.csv", index=False)
    # Retrospective associations are evaluated once per dataset.
    exploratory_associations(summary, args.seed).to_csv(args.out / "associations.csv", index=False)
    record = dict(status="complete", inputs_sha256=file_hash(args.inputs), repeats=args.repeats,
                  budgets=args.budgets, bootstrap=args.bootstrap, ci_draws=args.ci_draws, seed=args.seed,
                  backend=args.backend, conditions=len(raw), datasets=len(catalog),
                  elapsed_seconds=perf_counter()-start, environment=environment())
    manifest.write_text(json.dumps(record, indent=2))
    print(f"Complete: {len(raw)} conditions, {record['elapsed_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
