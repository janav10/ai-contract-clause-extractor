"""Turn predictions into a searchable clause table and a contract review report."""
from __future__ import annotations

import pandas as pd

from .config import CLAUSES
from .metrics import Prediction

LEVEL_ORDER = {"High": 0, "Medium": 1, "Info": 2}


def clause_table(preds: dict[str, dict[str, Prediction]]) -> pd.DataFrame:
    """One row per contract x clause, with the extracted text."""
    rows = []
    for title, by_clause in preds.items():
        for clause, p in by_clause.items():
            rows.append({
                "contract": title,
                "clause": clause,
                "present": p.present,
                "extracted_text": " ... ".join(t.strip() for t in p.extracted)[:2000],
            })
    return pd.DataFrame(rows)


def review_flags(preds: dict[str, dict[str, Prediction]]) -> pd.DataFrame:
    """Apply the risk rules in config.CLAUSES to flag what an attorney should look at first."""
    rows = []
    for title, by_clause in preds.items():
        for clause, p in by_clause.items():
            rule = CLAUSES[clause]
            if (rule["risk"] == "if_present" and p.present) or (rule["risk"] == "if_missing" and not p.present):
                rows.append({
                    "contract": title,
                    "clause": clause,
                    "risk_level": rule["level"],
                    "issue": rule["reason"],
                    "evidence": (p.extracted[0].strip()[:400] if p.extracted else "(clause not found)"),
                })
    df = pd.DataFrame(rows, columns=["contract", "clause", "risk_level", "issue", "evidence"])
    return df.sort_values(["contract", "risk_level"], key=lambda s: s.map(LEVEL_ORDER) if s.name == "risk_level" else s)


def contract_summary(flags: pd.DataFrame) -> pd.DataFrame:
    """Per-contract count of High / Medium flags, riskiest first."""
    if flags.empty:
        return pd.DataFrame(columns=["contract", "High", "Medium", "Info"])
    pivot = flags.pivot_table(index="contract", columns="risk_level", values="clause", aggfunc="count", fill_value=0)
    for level in ("High", "Medium", "Info"):
        if level not in pivot:
            pivot[level] = 0
    return pivot[["High", "Medium", "Info"]].sort_values(["High", "Medium"], ascending=False).reset_index()
