"""Evaluation against CUAD's attorney labels.

Two levels are measured for every clause:

* Detection: does the contract contain the clause? Precision / recall / F1 at
  contract level (CUAD labels are the ground truth).
* Location: for contracts where the clause exists and was detected, does the
  extracted text cover at least half the tokens of an attorney-labeled span?
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .config import CLAUSE_NAMES
from .data import Contract

_TOKEN = re.compile(r"\w+")


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def covers_gold(extracted: list[str], gold: list[str], threshold: float = 0.5) -> bool:
    """True if the extracted text covers >= threshold of some gold span's tokens."""
    got = set().union(*(tokens(t) for t in extracted)) if extracted else set()
    for g in gold:
        gt = tokens(g)
        if gt and len(gt & got) / len(gt) >= threshold:
            return True
    return False


@dataclass
class Prediction:
    present: bool
    extracted: list[str]


def evaluate(contracts: list[Contract], preds: dict[str, dict[str, Prediction]],
             clauses: list[str] = CLAUSE_NAMES) -> pd.DataFrame:
    """preds[title][clause] -> Prediction. Returns one row per clause plus a micro-average."""
    rows = []
    totals = dict(tp=0, fp=0, fn=0, located=0)
    for clause in clauses:
        tp = fp = fn = located = 0
        for c in contracts:
            p = preds.get(c.title, {}).get(clause, Prediction(False, []))
            gold = c.has(clause)
            if p.present and gold:
                tp += 1
                located += covers_gold(p.extracted, c.gold_texts(clause))
            elif p.present:
                fp += 1
            elif gold:
                fn += 1
        rows.append(_row(clause, tp, fp, fn, located))
        for k, v in dict(tp=tp, fp=fp, fn=fn, located=located).items():
            totals[k] += v
    rows.append(_row("ALL CLAUSES (micro)", **totals))
    return pd.DataFrame(rows)


def _row(clause, tp, fp, fn, located):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "clause": clause,
        "contracts_with_clause": tp + fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "location_accuracy": round(located / tp, 3) if tp else 0.0,
    }
