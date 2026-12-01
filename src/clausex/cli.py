"""Command-line entry point.

    python -m clausex.cli download                 # fetch CUAD into data/
    python -m clausex.cli baseline                 # train + evaluate the TF-IDF baseline
    python -m clausex.cli llm --provider anthropic # run + evaluate the LLM extractor
    python -m clausex.cli llm --limit 10           # quick, cheap trial on 10 contracts
    python -m clausex.cli compare                  # side-by-side results table
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from .config import RESULTS_DIR
from .data import download_cuad, train_test_split
from .metrics import evaluate
from .report import clause_table, contract_summary, review_flags


def _save(name: str, preds, contracts) -> pd.DataFrame:
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    scores = evaluate(contracts, preds)
    scores.to_csv(out / "evaluation.csv", index=False)
    clause_table(preds).to_csv(out / "clause_table.csv", index=False)
    flags = review_flags(preds)
    flags.to_csv(out / "review_flags.csv", index=False)
    contract_summary(flags).to_csv(out / "contract_risk_summary.csv", index=False)
    _plot(scores, name)
    print(scores.to_string(index=False))
    print(f"\nSaved results to {out}")
    return scores


def _plot(scores: pd.DataFrame, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = scores[~scores.clause.str.startswith("ALL")].sort_values("f1")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(df.clause, df.f1, color="#1F3A5F")
    for y, v in enumerate(df.f1):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1)
    micro = scores.set_index("clause").loc["ALL CLAUSES (micro)", "f1"]
    ax.set_title(f"Clause detection F1 on CUAD test set ({name}), overall {micro:.2f}", loc="left",
                 fontsize=11, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    img = RESULTS_DIR.parent / "docs" / "images"
    img.mkdir(parents=True, exist_ok=True)
    fig.savefig(img / f"f1_{name}.png", dpi=150)
    plt.close(fig)


def cmd_baseline(args) -> None:
    from .baseline import BaselineExtractor

    download_cuad()
    train, test = train_test_split()
    print(f"Training on {len(train)} contracts, testing on {len(test)} ...")
    t0 = time.time()
    model = BaselineExtractor().fit(train)
    preds = {c.title: model.predict(c) for c in test}
    print(f"Done in {time.time() - t0:.0f}s\n")
    _save("baseline", preds, test)
    import joblib
    joblib.dump(model, RESULTS_DIR / "baseline" / "model.joblib", compress=3)  # used by the Streamlit app


def cmd_llm(args) -> None:
    from .llm import LLMExtractor

    download_cuad()
    _, test = train_test_split()
    if args.limit:
        test = test[: args.limit]
    extractor = LLMExtractor(provider=args.provider, model=args.model)
    print(f"Running {extractor.provider}:{extractor.model} on {len(test)} test contracts ...")
    preds = {}
    for i, c in enumerate(test, 1):
        preds[c.title] = extractor.predict(c)
        print(f"  [{i}/{len(test)}] {c.title[:70]}")
    _save(f"llm_{args.provider}", preds, test)


def cmd_compare(args) -> None:
    frames = []
    for path in sorted(RESULTS_DIR.glob("*/evaluation.csv")):
        df = pd.read_csv(path)[["clause", "f1", "location_accuracy"]]
        df.columns = ["clause", f"{path.parent.name}_f1", f"{path.parent.name}_location"]
        frames.append(df.set_index("clause"))
    if not frames:
        print("No results yet. Run `baseline` or `llm` first.")
        return
    table = pd.concat(frames, axis=1).reset_index()
    table.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    print(table.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(prog="clausex", description="AI contract clause extraction on CUAD")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download").set_defaults(func=lambda a: print(download_cuad()))
    sub.add_parser("baseline").set_defaults(func=cmd_baseline)
    llm = sub.add_parser("llm")
    llm.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    llm.add_argument("--model", default=None, help="override the default model name")
    llm.add_argument("--limit", type=int, default=0, help="only run on the first N test contracts")
    llm.set_defaults(func=cmd_llm)
    sub.add_parser("compare").set_defaults(func=cmd_compare)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
