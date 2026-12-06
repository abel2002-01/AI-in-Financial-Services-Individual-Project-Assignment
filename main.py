"""Command-line entry point.

    python main.py download            # fetch the Elliptic CSVs (~153 MB)
    python main.py eda                 # dataset statistics + figures
    python main.py baselines           # logistic regression, random forest, LightGBM
    python main.py gnn                 # MLP, GCN, GraphSAGE
    python main.py ablations           # A2-A6
    python main.py analysis            # main tables, per-step drift, alerts, errors, latency
    python main.py rai                 # SHAP, GNNExplainer, robustness
    python main.py demo [--tx TXID]    # explain one alert (for the live demo)
    python main.py report              # build report/REPORT.docx from report/REPORT.md
    python main.py all                 # everything above, in order (download .. rai)

    --quick       tiny search spaces, 1 seed, writes to results_quick/ (smoke test, minutes)
    --only ...    restrict a step: baselines (model keys), gnn (mlp gcn sage, or e.g. sage_LF),
                  ablations / rai (part names, e.g. gnn_inputs, segments). The optional A6 searches
                  (gnn_search_sage, gnn_search_gcn) run only when named here.
    --threads N   CPU threads for LightGBM / PyTorch (default 8)
"""
from __future__ import annotations

import argparse
import warnings

from amlgnn.config import CFG
from amlgnn.utils import log, timer

STEPS = ["download", "eda", "baselines", "gnn", "ablations", "analysis", "rai"]


def run_step(step: str, args) -> None:
    if step == "download":
        from amlgnn import data

        data.download()
        data.load()  # parse once and cache data/processed/elliptic.npz (also runs the sanity checks)
    elif step == "eda":
        from amlgnn.experiments import eda

        eda.run()
    elif step == "baselines":
        from amlgnn.experiments import baselines

        baselines.run(args.only)
    elif step == "gnn":
        from amlgnn.experiments import gnn

        gnn.run(args.only)
    elif step == "ablations":
        from amlgnn.experiments import ablations

        ablations.run(args.only)
    elif step == "analysis":
        from amlgnn.experiments import analysis

        analysis.run()
    elif step == "rai":
        from amlgnn.experiments import rai

        rai.run(args.only)
    elif step == "demo":
        from amlgnn.experiments import demo

        demo.run(args.tx)
    elif step == "report":
        from report.build_docx import build

        build()


def main() -> None:
    p = argparse.ArgumentParser(description="AML on the Elliptic graph: GNNs vs a graph-features GBM")
    p.add_argument("step", choices=STEPS + ["all", "demo", "report"])
    p.add_argument("--quick", action="store_true", help="fast smoke test (results_quick/)")
    p.add_argument("--only", nargs="*", default=None, help="subset of models/archs/parts for a step")
    p.add_argument("--tx", type=int, default=None, help="Elliptic txId to explain in the demo")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default 8)")
    args = p.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*deterministic.*")
    if args.quick:
        CFG.set_quick()
    if args.threads:
        CFG.n_threads = args.threads
    CFG.ensure_dirs()
    log(f"results -> {CFG.results_dir}  (quick={CFG.quick}, seeds={CFG.seeds}, threads={CFG.n_threads})")

    steps = STEPS if args.step == "all" else [args.step]
    for step in steps:
        with timer(f"STEP {step}"):
            run_step(step, args)


if __name__ == "__main__":
    main()
