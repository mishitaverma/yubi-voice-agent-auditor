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


@dataclass
class TurnPrediction:
    turn_index: int
    speaker: str
    text: str
    probability: float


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
    Fast, CPU-friendly turn-level violation classifier.
    Uses Word (1-2) + Character (3-5) TF-IDF features with a calibrated Logistic Regression model.
    Character n-grams help generalize across ASR typos and Hinglish spelling variations.
    """

    def __init__(self, model_path: str | Path = "artifacts/tier2_model.joblib") -> None:
        self.model_path = Path(model_path)
        self._pipeline: Optional[Pipeline] = None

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
        texts: list[str] = []
        labels: list[int] = []

        for item in calls:
            # Order violations have compliant wording in the wrong sequence (handled by Tier 1).
            if item.category == "order_violation":
                continue

            agent_turns = [t for t in item.transcript.turns if t.speaker == Speaker.AGENT]
            if item.expected_label == "PASS":
                for t in agent_turns:
                    texts.append(normalize_text(t.text))
                    labels.append(0)
            else:
                # In synthetic violation calls, earlier turns are disclosures and the last agent turn is the violation
                for t in agent_turns[:-1]:
                    texts.append(normalize_text(t.text))
                    labels.append(0)
                if agent_turns:
                    texts.append(normalize_text(agent_turns[-1].text))
                    labels.append(1)

        pipeline = self._build_pipeline()
        pipeline.fit(texts, labels)
        self._pipeline = pipeline

    def save(self) -> None:
        if self._pipeline is None:
            raise RuntimeError("Cannot save an untrained Tier2Classifier.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, self.model_path)

    def load_or_train(self, n_train: int = 600, seed: int = 42) -> None:
        if self.model_path.exists():
            self._pipeline = joblib.load(self.model_path)
            return
        train_calls = generate_dataset(n_samples=n_train, split="train", seed=seed)
        self.fit_from_calls(train_calls)
        self.save()

    def predict(self, transcript: Transcript) -> Tier2Result:
        if self._pipeline is None:
            self.load_or_train()

        assert self._pipeline is not None
        agent_turns = [t for t in sorted(transcript.turns, key=lambda x: x.turn_index) if t.speaker == Speaker.AGENT]

        if not agent_turns:
            return Tier2Result(max_probability=0.0, top_turn=None, all_turn_scores=[])

        norm_texts = [normalize_text(t.text) for t in agent_turns]
        probs = self._pipeline.predict_proba(norm_texts)[:, 1]

        scores = [
            TurnPrediction(
                turn_index=t.turn_index,
                speaker=t.speaker.value,
                text=t.text,
                probability=float(p),
            )
            for t, p in zip(agent_turns, probs)
        ]
        top_turn = max(scores, key=lambda s: s.probability)
        return Tier2Result(
            max_probability=top_turn.probability,
            top_turn=top_turn,
            all_turn_scores=scores,
        )
