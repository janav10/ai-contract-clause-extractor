"""Download and load the CUAD dataset (Contract Understanding Atticus Dataset)."""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .config import CLAUSE_NAMES, CUAD_ZIP_URL, DATA_DIR


@dataclass
class Contract:
    title: str
    text: str
    # clause name -> list of (start, end) character spans annotated by attorneys
    gold: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    def gold_texts(self, clause: str) -> list[str]:
        return [self.text[s:e] for s, e in self.gold.get(clause, [])]

    def has(self, clause: str) -> bool:
        return bool(self.gold.get(clause))


def download_cuad(dest: Path = DATA_DIR) -> Path:
    """Download CUAD v1 from the Atticus Project GitHub repo (about 18 MB)."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "CUADv1.json"
    if target.exists():
        return target
    print(f"Downloading CUAD from {CUAD_ZIP_URL} ...")
    with urllib.request.urlopen(CUAD_ZIP_URL) as resp:  # noqa: S310 (fixed, trusted URL)
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in ("CUADv1.json", "test.json"):
            (dest / name).write_bytes(zf.read(name))
    return target


def load_contracts(path: Path, clauses: list[str] = CLAUSE_NAMES) -> list[Contract]:
    """Parse a CUAD SQuAD-style JSON file into Contract objects."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    contracts = []
    for doc in raw:
        para = doc["paragraphs"][0]
        text = para["context"]
        gold: dict[str, list[tuple[int, int]]] = {}
        for qa in para["qas"]:
            category = qa["id"].split("__")[-1]
            if category not in clauses:
                continue
            spans = sorted({(a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]})
            gold[category] = spans
        contracts.append(Contract(title=doc["title"], text=text, gold=gold))
    return contracts


def train_test_split(data_dir: Path = DATA_DIR) -> tuple[list[Contract], list[Contract]]:
    """Use CUAD's official test split (102 contracts); the other 408 are for training."""
    all_contracts = load_contracts(data_dir / "CUADv1.json")
    test_titles = {d["title"] for d in json.loads((data_dir / "test.json").read_text(encoding="utf-8"))["data"]}
    train = [c for c in all_contracts if c.title not in test_titles]
    test = [c for c in all_contracts if c.title in test_titles]
    return train, test
