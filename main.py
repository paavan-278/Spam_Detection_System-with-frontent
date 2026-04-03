#run command  python -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 8

import csv
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "spam.csv"
FEEDBACK_PATH = BASE_DIR / "feedback.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
TEMPLATES_DIR = BASE_DIR / "templates"

MODEL_VERSION = 7
DEFAULT_SPAM_THRESHOLD = 0.72
RETRAIN_EVERY = 5
STRONG_SPAM_CONFIDENCE = 0.98
STRONG_HAM_CONFIDENCE = 0.96

SPAM_HINTS = {
    "urgent",
    "verify",
    "claim",
    "winner",
    "won",
    "reward",
    "lottery",
    "prize",
    "gift",
    "bonus",
    "offer",
    "free",
    "act now",
    "click here",
    "limited time",
    "update bank details",
}

SAFE_HINTS = {
    "transaction id",
    "credited",
    "debited",
    "payment successful",
    "monthly statement",
    "statement available",
    "statement is ready",
    "reference number",
    "do not share",
    "available balance",
    "neft",
    "upi",
    "imps",
    "rtgs",
}


class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)


class FeedbackRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    prediction: int = Field(..., ge=0, le=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    user_label: int | None = Field(default=None, ge=0, le=1)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def hint_count(text: str, phrases: set[str]) -> int:
    return sum(1 for phrase in phrases if phrase in text)


def looks_transactional(text: str) -> bool:
    has_amount = bool(re.search(r"(?:rs\.?|inr|usd|eur|gbp|\$)\s*\d", text))
    has_ref = bool(re.search(r"\b(?:transaction id|reference number|utr|rrn|urn)\b", text))
    has_statement_notice = bool(re.search(r"\b(?:monthly statement|statement available|statement is ready)\b", text))
    has_bank_terms = bool(
        re.search(r"\b(?:credited|debited|statement|payment|transaction|balance|otp)\b", text)
    )
    return has_statement_notice or (has_amount and has_bank_terms) or (has_ref and has_bank_terms)


def looks_phishing(text: str) -> bool:
    urgent = bool(re.search(r"\b(?:urgent|immediately|now|final warning)\b", text))
    pressure = bool(
        re.search(r"\b(?:verify|confirm|update|suspend|suspension|locked|expired)\b", text)
    )
    lure = bool(re.search(r"\b(?:claim|reward|winner|won|gift|bonus|lottery)\b", text))
    linkish = bool(re.search(r"(?:http|www\.|click here|login)", text))
    return (urgent and pressure) or (lure and linkish)


def load_dataset() -> pd.DataFrame:
    data = pd.read_csv(DATASET_PATH, encoding="latin-1")
    if {"v1", "v2"}.issubset(data.columns):
        data = data.rename(columns={"v1": "label", "v2": "text"})
    data = data[["label", "text"]].copy()
    data["label"] = data["label"].map({"ham": 0, "spam": 1}).fillna(data["label"]).astype(int)

    if FEEDBACK_PATH.exists():
        feedback = pd.read_csv(FEEDBACK_PATH)
        if not feedback.empty:
            feedback = feedback[["text", "label"]].copy()
            feedback["label"] = feedback["label"].astype(int)
            data = pd.concat([data, feedback], ignore_index=True)

    data["text"] = data["text"].astype(str).str.strip()
    return data[data["text"] != ""].dropna(subset=["text", "label"])


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.98,
                    sublinear_tf=True,
                    max_features=12000,
                    dtype=np.float32,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    analyzer="char_wb",
                    ngram_range=(3, 4),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=18000,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        max_iter=2000,
        tol=1e-3,
        early_stopping=True,
        n_iter_no_change=5,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def choose_threshold(texts: pd.Series, labels: pd.Series) -> float:
    if len(labels) < 100 or labels.nunique() < 2:
        return DEFAULT_SPAM_THRESHOLD

    train_x, valid_x, train_y, valid_y = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    model = build_pipeline()
    model.fit(train_x, train_y)
    scores = model.predict_proba(valid_x)[:, 1]
    precision, recall, thresholds = precision_recall_curve(valid_y, scores)

    best_threshold = DEFAULT_SPAM_THRESHOLD
    best_recall = -1.0
    for current_precision, current_recall, current_threshold in zip(
        precision[:-1], recall[:-1], thresholds
    ):
        if current_precision >= 0.985 and current_recall > best_recall:
            best_threshold = float(current_threshold)
            best_recall = float(current_recall)

    return min(max(best_threshold, 0.55), 0.85)


def train_model() -> dict[str, Any]:
    data = load_dataset()
    threshold = choose_threshold(data["text"], data["label"])
    pipeline = build_pipeline()
    pipeline.fit(data["text"], data["label"])
    artifact = {
        "version": MODEL_VERSION,
        "pipeline": pipeline,
        "threshold": threshold,
    }
    joblib.dump(artifact, MODEL_PATH)
    return artifact


def load_or_train_model() -> dict[str, Any]:
    if MODEL_PATH.exists():
        artifact: Any = joblib.load(MODEL_PATH)
        if (
            isinstance(artifact, dict)
            and artifact.get("version") == MODEL_VERSION
            and hasattr(artifact.get("pipeline"), "predict_proba")
        ):
            return artifact
    return train_model()


def classify_message(model: Pipeline, message: str, threshold: float) -> dict[str, Any]:
    normalized = clean_text(message)
    spam_hints = hint_count(normalized, SPAM_HINTS)
    safe_hints = hint_count(normalized, SAFE_HINTS)
    transactional = looks_transactional(normalized)
    phishing = looks_phishing(normalized)

    if phishing and spam_hints >= 1:
        return {
            "prediction": 1,
            "label": "spam",
            "confidence": STRONG_SPAM_CONFIDENCE,
            "spam_probability": STRONG_SPAM_CONFIDENCE,
            "model_spam_probability": STRONG_SPAM_CONFIDENCE,
            "spam_threshold": round(threshold, 4),
            "message": message,
        }

    if transactional and safe_hints >= 1 and spam_hints == 0 and not phishing:
        return {
            "prediction": 0,
            "label": "ham",
            "confidence": STRONG_HAM_CONFIDENCE,
            "spam_probability": round(1 - STRONG_HAM_CONFIDENCE, 4),
            "model_spam_probability": round(1 - STRONG_HAM_CONFIDENCE, 4),
            "spam_threshold": round(threshold, 4),
            "message": message,
        }

    base_score = float(model.predict_proba([message])[0][1])

    adjusted_score = base_score
    adjusted_score += min(spam_hints * 0.05, 0.2)
    adjusted_score -= min(safe_hints * 0.06, 0.24)

    if transactional:
        adjusted_score -= 0.18
    if phishing:
        adjusted_score += 0.2

    adjusted_score = min(max(adjusted_score, 0.01), 0.99)
    prediction = int(adjusted_score >= threshold)
    confidence = adjusted_score if prediction == 1 else 1 - adjusted_score

    return {
        "prediction": prediction,
        "label": "spam" if prediction == 1 else "ham",
        "confidence": round(confidence, 4),
        "spam_probability": round(adjusted_score, 4),
        "model_spam_probability": round(base_score, 4),
        "spam_threshold": round(threshold, 4),
        "message": message,
    }


def append_feedback(message: str, label: int) -> None:
    is_new_file = not FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_file:
            writer.writerow(["text", "label"])
        writer.writerow([message, label])


def feedback_count() -> int:
    if not FEEDBACK_PATH.exists():
        return 0
    with FEEDBACK_PATH.open("r", encoding="utf-8") as file:
        return max(sum(1 for _ in file) - 1, 0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_artifact = load_or_train_model()
    yield


app = FastAPI(title="Spam Email Detection", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def ensure_model() -> dict[str, Any]:
    artifact = getattr(app.state, "model_artifact", None)
    if artifact is None:
        artifact = load_or_train_model()
        app.state.model_artifact = artifact
    return artifact


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> str:
    return (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    ensure_model()
    return {"status": "ok", "database": "local-feedback"}


@app.post("/api/predict")
def predict_spam(payload: PredictRequest) -> dict[str, Any]:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    artifact = ensure_model()
    return classify_message(artifact["pipeline"], message, artifact["threshold"])


@app.post("/api/feedback")
def store_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    if payload.user_label is None:
        return {"saved": False, "database": "local-feedback", "retrained": False}

    append_feedback(payload.message.strip(), int(payload.user_label))
    saved_count = feedback_count()
    retrained = saved_count % RETRAIN_EVERY == 0

    if retrained:
        app.state.model_artifact = train_model()

    return {"saved": True, "database": "local-feedback", "retrained": retrained}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=False)
