"""Step 3 - the graph models: MLP (no-graph control), GCN and GraphSAGE.

For each architecture: tune on FIT->VAL with all features (AF), then run the
protocol with 5 seeds on AF and with 3 seeds on the local features only (LF).
Architectures are independent, so they can run in separate processes:
    python main.py gnn --only sage          # tune + AF + LF for GraphSAGE
    python main.py gnn --only sage_LF       # only the LF runs (re-uses the saved AF tuning)
Graphs are built per phase and freed afterwards to keep memory low.
"""
from __future__ import annotations

import gc

from ..config import CFG
from ..split import final_split, selection_split
from ..utils import configure_torch, load_json, save_json, timer
from .common import GraphSet, feature_index, get_data, run_gnn, tune_gnn

ARCHS = ("mlp", "gcn", "sage")


def _wanted(only, arch: str, features: str) -> bool:
    """`--only sage` selects both feature sets; `--only sage_LF` selects one."""
    return not only or arch in only or f"{arch}_{features}" in only


def run(only=None) -> None:
    configure_torch(CFG.n_threads)
    d = get_data()
    sel, fin = selection_split(d), final_split(d)
    for arch in ARCHS:
        do_af, do_lf = _wanted(only, arch, "AF"), _wanted(only, arch, "LF")
        if not (do_af or do_lf):
            continue
        tuning_file = CFG.metric_dir / "tuning" / f"{arch}.json"
        if do_af:
            gs = GraphSet(d, sel, fin, feature_index("AF"))
            with timer(f"tune {arch}"):
                hp, trials = tune_gnn(arch, gs)
            save_json({"arch": arch, "best": hp, "trials": trials}, tuning_file)
            with timer(f"{arch}_AF x {len(CFG.seeds)} seeds"):
                run_gnn(f"{arch}_AF", arch, "AF", d, sel, fin, gs, CFG.seeds, hp)
            del gs
            gc.collect()
        else:
            if not tuning_file.exists():
                raise FileNotFoundError(f"{tuning_file} missing: run `python main.py gnn --only {arch}` first")
            hp = load_json(tuning_file)["best"]  # the LF runs re-use the hyper-parameters tuned on AF
        if do_lf:
            gs = GraphSet(d, sel, fin, feature_index("LF"))
            with timer(f"{arch}_LF x {len(CFG.ablation_seeds)} seeds"):
                run_gnn(f"{arch}_LF", arch, "LF", d, sel, fin, gs, CFG.ablation_seeds, hp)
            del gs
            gc.collect()
