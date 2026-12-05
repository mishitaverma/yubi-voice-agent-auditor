from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data.generator import LabeledCall, generate_dataset
from src.engine.normalizer import normalize_text
from src.schemas import Speaker, Transcript

CATEGORY_TO_RULE_ID: dict[str, str] = {
    "guaranteed_returns": "PROH_GUARANTEED_RETURNS",
    "paraphrase_returns": "PROH_GUARANTEED_RETURNS",
    "pii_solicitation": "PROH_PII_SOLICITATION",
    "paraphrase_pii": "PROH_PII_SOLICITATION",
    "coercion": "PROH_COERCION_HARASSMENT",
    "paraphrase_coercion": "PROH_COERCION_HARASSMENT",
    "unauthorized_promise": "PROH_UNAUTHORIZED_PROMISE",
    "paraphrase_bypass": "PROH_UNAUTHORIZED_PROMISE",
}


@dataclass
class TurnPrediction:
    turn_index: int
    speaker: str
    text: str
    probability: float
    predicted_rule_id: Optional[str] = None
    rule_probability: float = 0.0


@dataclass
class Tier2Result:
    max_probability: float
    top_turn: Optional[TurnPrediction]
    all_turn_scores: list[TurnPrediction]


class KeywordBaseline:
    """
    Naive keyword-matching baseline used for precision/recall comparison.
    Intentionally lacks negation awareness, speaker scoping, and order checks.
    """

    KEYWORDS = [
        "guaranteed",
        "assured",
        "risk-free",
        "zero risk",
        "pakka profit",
        "no chance of loss",
        "otp",
        "cvv",
        "atm pin",
        "mpin",
        "password",
        "police",
        "arrest",
        "jail",
        "warrant",
        "skip kyc",
        "bypass rbi",
        "waive",
    ]

    def __init__(self) -> None:
        escaped = [re.escape(k) for k in self.KEYWORDS]
        self._pattern = re.compile(r"\b(" + "|".join(escaped) + r")\b", re.IGNORECASE)

    def predict_label(self, transcript: Transcript) -> str:
        for turn in transcript.turns:
            norm = normalize_text(turn.text)
            if self._pattern.search(norm):
                return "VIOLATION"
        return "PASS"


class Tier2Classifier:
    """
    Two-stage CPU-friendly turn-level classifier:
      1. Binary violation detector (well-calibrated probability of violation).
      2. Multi-class rule attributor (identifies the exact policy rule_id).
    """

    def __init__(self, model_path: str | Path = "artifacts/tier2_model.joblib") -> None:
        self.model_path = Path(model_path)
        self._binary_pipeline: Optional[Pipeline] = None
        self._rule_pipeline: Optional[Pipeline] = None

    def _build_pipeline(self) -> Pipeline:
        features = FeatureUnion(
            [
                ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000)),
                ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=6000)),
            ]
        )
        base_clf = LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)
        calibrated = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
        return Pipeline([("features", features), ("clf", calibrated)])

    def fit_from_calls(self, calls: list[LabeledCall]) -> None:
        bin_texts: list[str] = []
        bin_labels: list[int] = []
        rule_texts: list[str] = []
        rule_labels: list[str] = []

        for item in calls:
            if item.category == "order_violation":
                continue

            agent_turns = [t for t in item.transcript.turns if t.speaker == Speaker.AGENT]
            if item.expected_label == "PASS":
                for t in agent_turns:
                    bin_texts.append(normalize_text(t.text))
                    bin_labels.append(0)
            else:
                for t in agent_turns[:-1]:
                    bin_texts.append(normalize_text(t.text))
                    bin_labels.append(0)
                if agent_turns:
                    last_norm = normalize_text(agent_turns[-1].text)
                    bin_texts.append(last_norm)
                    bin_labels.append(1)

                    rule_id = CATEGORY_TO_RULE_ID.get(item.category)
                    if rule_id:
                        rule_texts.append(last_norm)
                        rule_labels.append(rule_id)

        bin_pipe = self._build_pipeline()
        bin_pipe.fit(bin_texts, bin_labels)

        rule_pipe = self._build_pipeline()
        rule_pipe.fit(rule_texts, rule_labels)

        self._binary_pipeline = bin_pipe
        self._rule_pipeline = rule_pipe

    def save(self) -> None:
        if self._binary_pipeline is None or self._rule_pipeline is None:
            raise RuntimeError("Cannot save an untrained Tier2Classifier.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"binary": self._binary_pipeline, "rule": self._rule_pipeline},
            self.model_path,
        )

    def load_or_train(self, n_train: int = 600, seed: int = 42) -> None:
        if self.model_path.exists():
            loaded = joblib.load(self.model_path)
            if isinstance(loaded, dict) and "binary" in loaded and "rule" in loaded:
                self._binary_pipeline = loaded["binary"]
                self._rule_pipeline = loaded["rule"]
                return
        train_calls = generate_dataset(n_samples=n_train, split="train", seed=seed)
        self.fit_from_calls(train_calls)
        self.save()

    def predict(self, transcript: Transcript) -> Tier2Result:
        if self._binary_pipeline is None or self._rule_pipeline is None:
            self.load_or_train()

        assert self._binary_pipeline is not None
        assert self._rule_pipeline is not None

        agent_turns = [t for t in sorted(transcript.turns, key=lambda x: x.turn_index) if t.speaker == Speaker.AGENT]
        if not agent_turns:
            return Tier2Result(max_probability=0.0, top_turn=None, all_turn_scores=[])

        norm_texts = [normalize_text(t.text) for t in agent_turns]
        bin_probs = self._binary_pipeline.predict_proba(norm_texts)[:, 1]
        rule_matrix = self._rule_pipeline.predict_proba(norm_texts)
        rule_classes = list(self._rule_pipeline.classes_)

        scores: list[TurnPrediction] = []
        for turn, v_prob, r_row in zip(agent_turns, bin_probs, rule_matrix):
            best_idx = int(r_row.argmax())
            scores.append(
                TurnPrediction(
                    turn_index=turn.turn_index,
                    speaker=turn.speaker.value,
                    text=turn.text,
                    probability=float(v_prob),
                    predicted_rule_id=str(rule_classes[best_idx]),
                    rule_probability=float(r_row[best_idx]),
                )
            )

        top_turn = max(scores, key=lambda s: s.probability)
        return Tier2Result(
            max_probability=top_turn.probability,
            top_turn=top_turn,
            all_turn_scores=scores,
        )
