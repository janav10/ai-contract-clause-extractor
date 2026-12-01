"""Small synthetic CUAD-format fixture so tests run in CI without downloading the dataset."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GOV = "This Agreement shall be governed by the laws of the State of New York."
CAP = "In no event shall either party's liability exceed the fees paid in the twelve months preceding the claim."
COC = "Either party may terminate this Agreement upon a change of control of the other party."
ASSIGN = "Neither party may assign this Agreement without the prior written consent of the other party."
FILLER = [
    "The Supplier shall deliver the Products to the locations specified in each purchase order.",
    "Invoices are payable within thirty days of receipt by the Customer.",
    "Each party shall keep the other party's confidential information secret.",
    "Notices shall be sent in writing to the addresses set out above.",
]


def _contract(title: str, clauses: dict[str, str], n_filler: int = 6) -> dict:
    lines = [f"{title.upper()}"] + [FILLER[i % len(FILLER)] for i in range(n_filler)]
    lines[2:2] = list(clauses.values())
    text = "\n".join(lines)
    qas = []
    for category in ["Governing Law", "Cap On Liability", "Change Of Control", "Anti-Assignment", "Non-Compete"]:
        answers = []
        if category in clauses:
            span = clauses[category]
            answers = [{"text": span, "answer_start": text.index(span)}]
        qas.append({"id": f"{title}__{category}", "question": category, "answers": answers,
                    "is_impossible": not answers})
    return {"title": title, "paragraphs": [{"context": text, "qas": qas}]}


@pytest.fixture(scope="session")
def cuad_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("cuad")
    docs = []
    for i in range(30):
        clauses = {"Governing Law": GOV}
        if i % 2 == 0:
            clauses["Cap On Liability"] = CAP
        if i % 3 == 0:
            clauses["Change Of Control"] = COC
        if i % 4 != 0:
            clauses["Anti-Assignment"] = ASSIGN
        docs.append(_contract(f"Contract_{i:02d}", clauses))
    (d / "CUADv1.json").write_text(json.dumps({"version": "test", "data": docs}))
    (d / "test.json").write_text(json.dumps({"version": "test", "data": docs[:8]}))
    return d
