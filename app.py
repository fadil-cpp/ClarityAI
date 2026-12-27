import os
import re
import json
import pickle
import time
from typing import Dict, List, Optional

import numpy as np
import shap
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from lime.lime_text import LimeTextExplainer
from openai import OpenAI
from pydantic import BaseModel
from tavily import TavilyClient
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_DIR = os.getenv("CLARITYAI_DIR", os.path.dirname(os.path.abspath(__file__)))
MAX_LEN = 400
GROQ_MODEL = "openai/gpt-oss-120b"
DISCLAIMER = (
    "ClarityAI analyzes writing style and patterns alongside live web evidence. "
    "Automated verdicts can still be incomplete or wrong. Always verify with trusted sources."
)

# ---------------------------------------------------------------------------
# Load Artifacts
# ---------------------------------------------------------------------------
model = tf.keras.models.load_model(os.path.join(PROJECT_DIR, "clarityai_cnn_lstm.keras"))

with open(os.path.join(PROJECT_DIR, "clarityai_tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)


def load_json_safe(filename: str) -> Dict:
    path = os.path.join(PROJECT_DIR, filename)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


calibration_metrics = load_json_safe("calibration_metrics.json")
xai_benchmark = load_json_safe("xai_benchmark.json")
megafake_benchmark = load_json_safe("megafake_benchmark.json")

# Explainers
lime_explainer = LimeTextExplainer(class_names=["Label 0", "Label 1"])


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_proba_texts(texts) -> np.ndarray:
    if isinstance(texts, np.ndarray):
        texts = texts.tolist()
    cleaned = [clean_text(t) for t in texts]
    seqs = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    p1 = model.predict(padded, batch_size=64, verbose=0).ravel()
    p0 = 1.0 - p1
    return np.column_stack([p0, p1])


masker = shap.maskers.Text(r"\W+")
shap_explainer = shap.Explainer(
    predict_proba_texts, masker, output_names=["Label 0", "Label 1"]
)

# Groq & Tavily Clients
groq_api_key = os.getenv("GROQ_API_KEY")
groq_client: Optional[OpenAI] = (
    OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")
    if groq_api_key
    else None
)

tavily_api_key = os.getenv("TAVILY_API_KEY")
tavily_client: Optional[TavilyClient] = (
    TavilyClient(api_key=tavily_api_key) if tavily_api_key else None
)


def get_calibration_note(prob_p1: float) -> Dict:
    bins = calibration_metrics.get("bins", [])
    pct = prob_p1 * 100.0
    for b in bins:
        low_s, high_s = b["bin"].replace("%", "").split("-")
        low, high = float(low_s), float(high_s)
        if low <= pct < high or (high == 100.0 and pct == 100.0):
            return b
    return {}


def generate_rationale(
    text: str,
    pred_label: int,
    prob_p1: float,
    jaccard: float,
    trust_level: str,
    shared_tokens: List[str],
    shap_top: List[tuple],
    lime_top: List[tuple],
) -> str:
    if not groq_client:
        return (
            "Groq API key not configured. Set GROQ_API_KEY in the environment "
            "to enable plain-English rationale generation."
        )

    shap_summary = ", ".join([f"{w} ({v:+.4f})" for w, v in shap_top])
    lime_summary = ", ".join([f"{w} ({v:+.4f})" for w, v in lime_top])

    prompt = f"""You are explaining a text-classification model's prediction to a non-technical user.

Model Output:
- Predicted Label: Label {pred_label}
- Predicted Probability for Label 1: {prob_p1:.4f} ({prob_p1*100:.1f}%)
- SHAP-LIME Agreement: {jaccard*100:.1f}% Jaccard overlap ({trust_level})
- Shared Top Tokens: {shared_tokens}
- SHAP Top 10 Tokens (word & weight toward Label 1): {shap_summary}
- LIME Top 10 Tokens (word & weight toward Label 1): {lime_summary}

Article Snippet:
\"\"\"{text}\"\"\"

Instructions:
1. Write a concise 2-3 sentence plain-English rationale explaining which vocabulary/style cues pushed the prediction toward Label {pred_label}, referencing only the tokens listed above.
2. Briefly note that SHAP-LIME agreement is {trust_level.lower()} ({jaccard*100:.1f}%).
3. Do NOT claim to fact-check the article or verify whether its claims are true or false.
"""
    try:
        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        return f"Rationale unavailable ({exc})."


def run_live_rag(text: str) -> Dict:
    if not tavily_client or not groq_client:
        return {
            "enabled": False,
            "verdict": "Unavailable",
            "summary": "Set both TAVILY_API_KEY and GROQ_API_KEY to enable live web fact-checking.",
            "query": "",
            "sources": [],
        }

    # 1. Extract a focused search query from the article using Groq
    try:
        q_resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Extract ONE concise web search query (max 12 words) to verify the core "
                        "factual claim in this news snippet. Return ONLY the query string, no quotes.\n\n"
                        f"Snippet:\n{text[:1500]}"
                    ),
                }
            ],
            temperature=0.0,
        )
        search_query = q_resp.choices[0].message.content.strip().strip('"')
    except Exception:
        search_query = " ".join(text.split()[:12])

    # 2. Retrieve live web evidence via Tavily
    try:
        search_res = tavily_client.search(
            query=search_query,
            search_depth="advanced",
            max_results=5,
        )
        raw_results = search_res.get("results", [])
    except Exception as exc:
        return {
            "enabled": False,
            "verdict": "Search Error",
            "summary": f"Live search failed: {exc}",
            "query": search_query,
            "sources": [],
        }

    if not raw_results:
        return {
            "enabled": True,
            "verdict": "Unverified",
            "summary": "No relevant web sources were found to verify or refute this claim.",
            "query": search_query,
            "sources": [],
        }

    sources = [
        {
            "title": r.get("title", "Untitled Source"),
            "url": r.get("url", ""),
            "snippet": r.get("content", "")[:600],
        }
        for r in raw_results
    ]
    evidence_block = "\n".join(
        [f"[{i+1}] {s['title']} ({s['url']}): {s['snippet']}" for i, s in enumerate(sources)]
    )

    # 3. Synthesize evidence-grounded verdict via Groq
    verify_prompt = f"""You are an objective fact-checking assistant. Compare the article snippet against ONLY the live search snippets below.

Article Snippet:
\"\"\"{text[:2500]}\"\"\"

Retrieved Live Web Evidence:
{evidence_block}

Respond in valid JSON with exactly these two keys:
{{
  "verdict": "Supported" | "Contradicted" | "Mixed / Unverified",
  "summary": "2-3 sentences explaining whether the live sources confirm or contradict the core claims, citing source numbers like [1] or [2]."
}}"""

    try:
        v_resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": verify_prompt}],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(v_resp.choices[0].message.content)
        verdict = parsed.get("verdict", "Mixed / Unverified")
        summary = parsed.get("summary", "")
    except Exception as exc:
        verdict = "Mixed / Unverified"
        summary = f"Evidence retrieved, but verdict synthesis failed ({exc})."

    return {
        "enabled": True,
        "verdict": verdict,
        "summary": summary,
        "query": search_query,
        "sources": sources,
    }


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(title="ClarityAI API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str
    include_rationale: bool = True


@app.get("/")
def serve_frontend():
    index_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.get("/api/metrics")
def get_metrics():
    return {
        "welfake": {
            "test_samples": 6366,
            "accuracy": 0.9654,
            "macro_precision": 0.9644,
            "macro_recall": 0.9663,
            "macro_f1": 0.9652,
        },
        "calibration": calibration_metrics,
        "xai": xai_benchmark,
        "megafake": megafake_benchmark,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    cleaned = clean_text(req.text)
    if len(cleaned.split()) < 5:
        raise HTTPException(
            status_code=400, detail="Please enter at least 5 words for analysis."
        )

    snippet = " ".join(cleaned.split()[:120])

    # 1. Core prediction
    proba = predict_proba_texts([snippet])[0]
    prob_p1 = float(proba[1])
    pred_label = int(prob_p1 >= 0.5)
    confidence = prob_p1 if pred_label == 1 else (1.0 - prob_p1)

    # 2. LIME
    t0 = time.time()
    lime_exp = lime_explainer.explain_instance(
        snippet, predict_proba_texts, num_features=10, num_samples=150
    )
    lime_latency = round(time.time() - t0, 3)
    lime_top = [(w.lower(), float(s)) for w, s in lime_exp.as_list(label=1)]
    lime_tokens = {w for w, _ in lime_top}

    # 3. SHAP
    t1 = time.time()
    shap_values = shap_explainer([snippet], max_evals=120)
    shap_latency = round(time.time() - t1, 3)

    vals_1 = shap_values.values[0, :, 1]
    words_1 = [w.strip().lower() for w in shap_values.data[0]]
    pairs = [(w, float(v)) for w, v in zip(words_1, vals_1) if w.isalpha()]
    pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    seen = set()
    shap_top: List[tuple] = []
    for w, v in pairs:
        if w not in seen:
            seen.add(w)
            shap_top.append((w, v))
        if len(shap_top) == 10:
            break
    shap_tokens = {w for w, _ in shap_top}

    # 4. Dual-explainer consensus
    overlap = sorted(list(shap_tokens.intersection(lime_tokens)))
    union = shap_tokens.union(lime_tokens)
    jaccard = len(overlap) / len(union) if union else 0.0

    if jaccard >= 0.45:
        trust_level = "High Agreement"
    elif jaccard >= 0.25:
        trust_level = "Moderate Agreement"
    else:
        trust_level = "Low Agreement"

    # 5. Rationale (Groq)
    rationale = (
        generate_rationale(
            snippet,
            pred_label,
            prob_p1,
            jaccard,
            trust_level,
            overlap,
            shap_top,
            lime_top,
        )
        if req.include_rationale
        else ""
    )

    # 6. Live Web Verification (RAG)
    rag_result = run_live_rag(req.text.strip())

    return {
        "predicted_label": pred_label,
        "label_text": "Likely Fake (Label 1)" if pred_label == 1 else "Likely Real (Label 0)",
        "prob_label_1": round(prob_p1, 4),
        "confidence": round(confidence, 4),
        "calibration_bin": get_calibration_note(prob_p1),
        "consensus": {
            "jaccard": round(jaccard, 4),
            "trust_level": trust_level,
            "shared_tokens": overlap,
        },
        "lime": {
            "latency_sec": lime_latency,
            "tokens": [{"word": w, "weight": round(s, 4)} for w, s in lime_top],
        },
        "shap": {
            "latency_sec": shap_latency,
            "tokens": [{"word": w, "weight": round(s, 4)} for w, s in shap_top],
        },
        "rationale": rationale,
        "rag": rag_result,
        "disclaimer": DISCLAIMER,
    }