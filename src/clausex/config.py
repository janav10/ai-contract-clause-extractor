"""Clause definitions, risk rules and paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "llm_cache"

CUAD_ZIP_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"

# The 10 clauses this tool extracts. Keys are the CUAD category names.
# "risk" says when the clause should be flagged for attorney review:
#   "if_present" - the clause itself is a risk (e.g. uncapped liability)
#   "if_missing" - the contract is riskier without it (e.g. no liability cap)
CLAUSES: dict[str, dict] = {
    "Governing Law": {
        "description": "Which state or country's law governs the contract.",
        "risk": "if_missing", "level": "Medium",
        "reason": "No governing law clause: disputes over which law applies.",
    },
    "Anti-Assignment": {
        "description": "Whether consent or notice is needed to assign the contract to a third party.",
        "risk": "if_present", "level": "Info",
        "reason": "Assignment restricted: check before any transfer or restructuring.",
    },
    "Change Of Control": {
        "description": "Rights triggered when a party is acquired or merges (termination, consent, notice).",
        "risk": "if_present", "level": "High",
        "reason": "Change-of-control trigger: can affect M&A deals and financing.",
    },
    "Termination For Convenience": {
        "description": "A party can terminate without cause, only by giving notice.",
        "risk": "if_present", "level": "Medium",
        "reason": "Counterparty can exit without cause: revenue certainty risk.",
    },
    "Cap On Liability": {
        "description": "A cap on liability for breach, or a limit on the time to bring claims.",
        "risk": "if_missing", "level": "High",
        "reason": "No liability cap found: potentially unlimited exposure.",
    },
    "Uncapped Liability": {
        "description": "Liability that is not capped, e.g. for breach of confidentiality or IP infringement.",
        "risk": "if_present", "level": "High",
        "reason": "Uncapped liability carve-out: unlimited exposure for some breaches.",
    },
    "Non-Compete": {
        "description": "Restricts a party from competing with the counterparty or operating in a market.",
        "risk": "if_present", "level": "High",
        "reason": "Non-compete: restricts future business activity.",
    },
    "Exclusivity": {
        "description": "Exclusive dealing or a requirement to buy only from / sell only to one party.",
        "risk": "if_present", "level": "Medium",
        "reason": "Exclusivity obligation: limits other partners or suppliers.",
    },
    "Renewal Term": {
        "description": "The renewal term after the initial term, including auto-renewal.",
        "risk": "if_present", "level": "Info",
        "reason": "Renewal term: diarize the notice deadline to avoid unwanted auto-renewal.",
    },
    "Audit Rights": {
        "description": "A party's right to audit the other's books, records or premises.",
        "risk": "if_present", "level": "Info",
        "reason": "Audit rights: record-keeping obligations apply.",
    },
}

CLAUSE_NAMES = list(CLAUSES)
