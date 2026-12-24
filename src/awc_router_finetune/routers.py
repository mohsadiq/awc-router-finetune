"""The routers to compare. Each one turns a question into the four signals.

`evaluate.predict` adds the agent's policy rules and picks the route, the same way for all of them.
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from awc_router_finetune.agent_code import ROUTER_SYSTEM_PROMPT, RouteSignals, decide_route
from awc_router_finetune.dataset import SIGNALS
from awc_router_finetune.ollama import embed, request

LARGE_MODEL = "qwen2.5:14b"
# Full precision, like the weights router D starts from, so C against D only shows the training.
SMALL_MODEL = "qwen3:0.6b-fp16"
EMBEDDING_MODEL = "nomic-embed-text"


class Router(Protocol):
    models: tuple[str, ...]
    """The Ollama models it needs."""

    def signals(self, question: str) -> RouteSignals: ...


class PromptRouter:
    """Routers A and C: the agent's prompt, sent the way the agent sends it."""

    def __init__(self, model: str, think: bool | None = None):
        self.models = (model,)
        self.body = {
            "model": model,
            "stream": False,
            "format": RouteSignals.model_json_schema(),
            "options": {"temperature": 0.0},
        }
        if think is not None:
            self.body["think"] = think

    def signals(self, question: str) -> RouteSignals:
        messages = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        reply = request("/api/chat", self.body | {"messages": messages})
        try:
            return RouteSignals.model_validate_json(reply["message"]["content"])
        except ValidationError as error:
            raise ValueError("The model's reply isn't valid JSON for the signals") from error


class WithRule:
    """Router A+: another router, then one rule in code."""

    def __init__(self, router: Router, rule: Callable[[str, RouteSignals], RouteSignals]):
        self.router, self.rule = router, rule
        self.models = router.models

    def signals(self, question: str) -> RouteSignals:
        return self.rule(question, self.router.signals(question))


class EmbeddingRouter:
    """Router B: a logistic regression per signal on top of question embeddings.

    Its settings are chosen by cross-validation inside the training set, so the validation score
    isn't tuned. Questions from one group stay in the same fold.
    """

    models = (EMBEDDING_MODEL,)
    PREFIXES = ("search_query: ", "classification: ")
    STRENGTHS = (0.1, 1.0, 10.0, 100.0, 1000.0)

    def __init__(self, train: list[dict], folds: int = 5):
        labels = np.array([[row[signal] for signal in SIGNALS] for row in train])
        groups = [row["group"] for row in train]
        self.scores = []
        vectors = {}
        for prefix in self.PREFIXES:
            vectors[prefix] = np.array(
                embed(EMBEDDING_MODEL, [prefix + row["question"] for row in train])
            )
            for strength in self.STRENGTHS:
                probabilities = np.zeros(labels.shape)
                for fit, held_out in GroupKFold(folds).split(labels, groups=groups):
                    models = self._fit(vectors[prefix][fit], labels[fit], strength)
                    probabilities[held_out] = self._predict(models, vectors[prefix][held_out])
                routes = [decide_route(self._signals(p)) for p in probabilities]
                correct = sum(r == row["route"] for r, row in zip(routes, train, strict=True))
                chance = np.where(labels, probabilities, 1 - probabilities)
                self.scores.append(
                    {
                        "prefix": prefix,
                        "C": strength,
                        "accuracy": correct / len(train),
                        "log_loss": float(-np.log(np.clip(chance, 1e-12, 1)).mean()),
                    }
                )
        self.settings = max(self.scores, key=lambda s: (s["accuracy"], -s["log_loss"]))
        self.prefix = self.settings["prefix"]
        self.classifiers = self._fit(vectors[self.prefix], labels, self.settings["C"])

    @staticmethod
    def _fit(vectors: np.ndarray, labels: np.ndarray, strength: float) -> list[LogisticRegression]:
        return [
            LogisticRegression(C=strength, max_iter=5000).fit(vectors, column)
            for column in labels.T
        ]

    @staticmethod
    def _predict(classifiers: list[LogisticRegression], vectors: np.ndarray) -> np.ndarray:
        return np.column_stack([c.predict_proba(vectors)[:, 1] for c in classifiers])

    @staticmethod
    def _signals(probabilities: np.ndarray) -> RouteSignals:
        return RouteSignals(
            **{s: bool(p >= 0.5) for s, p in zip(SIGNALS, probabilities, strict=True)}
        )

    def signals(self, question: str) -> RouteSignals:
        vector = np.array(embed(EMBEDDING_MODEL, [self.prefix + question]))
        return self._signals(self._predict(self.classifiers, vector)[0])
