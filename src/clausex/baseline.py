"""Classic ML baseline: TF-IDF + logistic regression over contract chunks.

For each clause, a classifier scores every chunk of a contract. The contract is
predicted to contain the clause if its best chunk scores above a threshold tuned
on held-out training contracts; that chunk is returned as the extracted text.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .chunking import chunk_text, label_chunks
from .config import CLAUSE_NAMES
from .data import Contract
from .metrics import Prediction


class BaselineExtractor:
    def __init__(self, clauses: list[str] = CLAUSE_NAMES, seed: int = 0):
        self.clauses = clauses
        self.seed = seed
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60_000,
                                          sublinear_tf=True, stop_words="english")
        self.models: dict[str, LogisticRegression] = {}
        self.thresholds: dict[str, float] = {}

    def fit(self, contracts: list[Contract], val_share: float = 0.2) -> "BaselineExtractor":
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(contracts))
        n_val = max(1, int(len(contracts) * val_share))
        val = [contracts[i] for i in order[:n_val]]
        train = [contracts[i] for i in order[n_val:]]

        train_chunks = [(c, chunk_text(c.text)) for c in train]
        self.vectorizer.fit([ch.text for _, chs in train_chunks for ch in chs])
        X = self.vectorizer.transform([ch.text for _, chs in train_chunks for ch in chs])

        for clause in self.clauses:
            y = np.array([lab for c, chs in train_chunks for lab in label_chunks(c, chs, clause)])
            model = LogisticRegression(class_weight="balanced", max_iter=2000, C=4.0)
            model.fit(X, y)
            self.models[clause] = model

        # Pick each clause's contract-level threshold to maximize F1 on validation contracts.
        val_scores = {clause: [] for clause in self.clauses}
        for c in val:
            for clause, (score, _) in self._score(c).items():
                val_scores[clause].append(score)
        for clause in self.clauses:
            y_true = [c.has(clause) for c in val]
            scores = np.array(val_scores[clause])
            grid = np.linspace(0.3, 0.99, 70)
            f1s = [f1_score(y_true, scores >= t, zero_division=0) for t in grid]
            self.thresholds[clause] = float(grid[int(np.argmax(f1s))])
        return self

    def _score(self, contract: Contract) -> dict[str, tuple[float, str]]:
        chunks = chunk_text(contract.text)
        X = self.vectorizer.transform([c.text for c in chunks])
        out = {}
        for clause, model in self.models.items():
            probs = model.predict_proba(X)[:, 1]
            best = int(np.argmax(probs))
            out[clause] = (float(probs[best]), chunks[best].text)
        return out

    def predict(self, contract: Contract) -> dict[str, Prediction]:
        return {
            clause: Prediction(present=score >= self.thresholds[clause], extracted=[text] if score >= self.thresholds[clause] else [])
            for clause, (score, text) in self._score(contract).items()
        }
