"""Tests for data loading, chunking, metrics, the baseline, the LLM extractor and the report."""
import json
from types import SimpleNamespace

from clausex.baseline import BaselineExtractor
from clausex.chunking import chunk_text, label_chunks
from clausex.data import load_contracts, train_test_split
from clausex.llm import LLMExtractor, ground_quotes, parse_response
from clausex.metrics import Prediction, covers_gold, evaluate
from clausex.report import contract_summary, review_flags

from conftest import CAP, COC, GOV

CLAUSES = ["Governing Law", "Cap On Liability", "Change Of Control", "Anti-Assignment", "Non-Compete"]


def test_load_and_split(cuad_dir):
    contracts = load_contracts(cuad_dir / "CUADv1.json", CLAUSES)
    assert len(contracts) == 30
    c = contracts[0]
    assert c.has("Governing Law") and c.gold_texts("Governing Law") == [GOV]
    assert not c.has("Non-Compete")
    train, test = train_test_split(cuad_dir)
    assert len(test) == 8 and len(train) == 22
    assert not {c.title for c in train} & {c.title for c in test}


def test_chunks_cover_text_and_labels(cuad_dir):
    c = load_contracts(cuad_dir / "CUADv1.json", CLAUSES)[0]
    chunks = chunk_text(c.text, min_chars=50, max_chars=300)
    assert all(c.text[ch.start:ch.end] == ch.text for ch in chunks)
    assert sum(label_chunks(c, chunks, "Governing Law")) >= 1
    assert sum(label_chunks(c, chunks, "Non-Compete")) == 0


def test_long_paragraph_is_split():
    text = ("This is a sentence. " * 200).strip()
    chunks = chunk_text(text, max_chars=500)
    assert len(chunks) > 1 and all(len(ch.text) <= 500 for ch in chunks)


def test_covers_gold():
    assert covers_gold(["Section 9. " + GOV], [GOV])
    assert not covers_gold(["Invoices are payable within thirty days."], [GOV])
    assert not covers_gold([], [GOV])


def test_evaluate_perfect_and_missing(cuad_dir):
    contracts = load_contracts(cuad_dir / "CUADv1.json", CLAUSES)
    perfect = {c.title: {k: Prediction(c.has(k), c.gold_texts(k)) for k in CLAUSES} for c in contracts}
    scores = evaluate(contracts, perfect, CLAUSES).set_index("clause")
    assert scores.loc["Governing Law", "f1"] == 1.0
    assert scores.loc["Governing Law", "location_accuracy"] == 1.0
    empty = evaluate(contracts, {}, CLAUSES).set_index("clause")
    assert empty.loc["ALL CLAUSES (micro)", "recall"] == 0.0


def test_baseline_learns_fixture(cuad_dir):
    train, test = train_test_split(cuad_dir)
    model = BaselineExtractor(clauses=["Governing Law", "Cap On Liability"]).fit(train)
    preds = {c.title: model.predict(c) for c in test}
    scores = evaluate(test, preds, ["Governing Law", "Cap On Liability"]).set_index("clause")
    assert scores.loc["Governing Law", "recall"] == 1.0


def test_parse_response_handles_fences_and_missing_keys():
    raw = '```json\n{"Governing Law": {"present": true, "quotes": ["x"]}}\n```'
    out = parse_response(raw, ["Governing Law", "Cap On Liability"])
    assert out["Governing Law"] == {"present": True, "quotes": ["x"]}
    assert out["Cap On Liability"] == {"present": False, "quotes": []}


def test_grounding_drops_invented_quotes():
    text = "Line one.\nThis  Agreement shall be governed by\nthe laws of Delaware."
    kept = ground_quotes(["this agreement shall be governed by the laws of Delaware.", "made-up clause"], text)
    assert kept == ["this agreement shall be governed by the laws of Delaware."]


class FakeAnthropic:
    """Stands in for the Anthropic client; returns one real quote and one hallucinated one."""
    def __init__(self):
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        body = {
            "Governing Law": {"present": True, "quotes": [GOV]},
            "Cap On Liability": {"present": True, "quotes": ["Liability is capped at one dollar."]},
            "Change Of Control": {"present": False, "quotes": []},
        }
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(body))])


def test_llm_extractor_grounds_and_caches(cuad_dir, tmp_path):
    contract = load_contracts(cuad_dir / "CUADv1.json", CLAUSES)[0]  # has GOV, CAP and COC
    fake = FakeAnthropic()
    ex = LLMExtractor(provider="anthropic", model="test-model", client=fake, cache_dir=tmp_path,
                      clauses=["Governing Law", "Cap On Liability", "Change Of Control"])
    preds = ex.predict(contract)
    assert preds["Governing Law"].present and preds["Governing Law"].extracted == [GOV]
    assert not preds["Cap On Liability"].present  # invented quote removed by grounding
    ex.predict(contract)
    assert fake.calls == 1  # second run served from cache
    assert CAP in contract.text and COC in contract.text


def test_review_flags_rules():
    preds = {"Deal A": {
        "Cap On Liability": Prediction(False, []),
        "Change Of Control": Prediction(True, [COC]),
        "Governing Law": Prediction(True, [GOV]),
    }}
    flags = review_flags(preds)
    assert set(flags.clause) == {"Cap On Liability", "Change Of Control"}
    assert (flags.risk_level == "High").all()
    summary = contract_summary(flags)
    assert summary.loc[0, "High"] == 2
