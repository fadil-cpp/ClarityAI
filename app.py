import os
import re
import json
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import OpenAI
from pydantic import BaseModel
from tavily import TavilyClient

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_DIR = os.getenv("CLARITYAI_DIR", os.path.dirname(os.path.abspath(__file__)))
MAX_LEN = 400
MAX_VOCAB = 50000
GROQ_MODEL = "openai/gpt-oss-120b"
DISCLAIMER = (
    "ClarityAI analyzes writing style and patterns alongside live web evidence. "
    "Automated verdicts can still be incomplete or wrong. Always verify with trusted sources."
)

# ---------------------------------------------------------------------------
# Load Artifacts (Lightweight ONNX Runtime + JSON Tokenizer Vocab)
# ---------------------------------------------------------------------------
onnx_path = os.path.join(PROJECT_DIR, "clarityai_cnn_lstm.onnx")
ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
input_name = ort_session.get_inputs()[0].name

with open(os.path.join(PROJECT_DIR, "tokenizer_vocab.json"), "r", encoding="utf-8") as f:
    word_index = json.load(f)


def load_json_safe(filename: str) -> Dict:
    path = os.path.join(PROJECT_DIR, filename)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


calibration_metrics = load_json_safe("calibration_metrics.json")
xai_benchmark = load_json_safe("xai_benchmark.json")
megafake_benchmark = load_json_safe("megafake_benchmark.json")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def pad_sequences_np(sequences: List[List[int]], maxlen: int = MAX_LEN) -> np.ndarray:
    """Pure NumPy post-padding/post-truncation (replaces Keras pad_sequences)."""
    out = np.zeros((len(sequences), maxlen), dtype=np.float32)
    for i, seq in enumerate(sequences):
        if not seq:
            continue
        trunc = seq[:maxlen]
        out[i, : len(trunc)] = trunc
    return out


def predict_proba_texts(texts) -> np.ndarray:
    if isinstance(texts, np.ndarray):
        texts = texts.tolist()
    cleaned = [clean_text(t) for t in texts]
    seqs = [
        [word_index[w] for w in c.split() if w in word_index and word_index[w] < MAX_VOCAB]
        for c in cleaned
    ]
    padded = pad_sequences_np(seqs, maxlen=MAX_LEN)
    raw = ort_session.run(None, {input_name: padded})[0]
    p1 = np.asarray(raw, dtype=np.float32).ravel()
    p0 = 1.0 - p1
    return np.column_stack([p0, p1])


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


# ---------------------------------------------------------------------------
# Common-Sense Triage Gate (API-only via existing Groq client)
# ---------------------------------------------------------------------------
TRIAGE_PROMPT = """You are a claim triage classifier for ClarityAI.
Classify the input snippet into exactly ONE of three categories:
1. "COMMON_SENSE_FALSE": Claims that violate basic laws of physics, biology, math, or economics, or are completely impossible in reality (e.g., unlimited energy from nothing, time travel to the past, growing wings, seawater curing all diseases, a village vanishing overnight, or a government distributing the entire nation's GDP to citizens). These do NOT require web search.
2. "NEEDS_FACT_CHECK": Plausible real-world events, specific government policies, announcements, statistics, or science/health news that could realistically happen and should be checked on the web.
3. "OPINION_OR_CHITCHAT": Subjective opinions, jokes, or non-factual statements.

Respond ONLY in valid JSON with these exact keys:
{
  "category": "COMMON_SENSE_FALSE" | "NEEDS_FACT_CHECK" | "OPINION_OR_CHITCHAT",
  "requires_fact_check": true | false,
  "short_reason": "One concise sentence explaining why."
}"""


def run_common_sense_triage(text: str) -> Dict:
    if not groq_client:
        return {
            "source": "fallback",
            "category": "NEEDS_FACT_CHECK",
            "requires_fact_check": True,
            "short_reason": "Groq client not configured; proceeding to fact-check.",
        }

    try:
        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": TRIAGE_PROMPT},
                {"role": "user", "content": text[:1500]},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(resp.choices[0].message.content)
        category = parsed.get("category", "NEEDS_FACT_CHECK")
        requires_fc = bool(parsed.get("requires_fact_check", category == "NEEDS_FACT_CHECK"))
        return {
            "source": "llm_api",
            "category": category,
            "requires_fact_check": requires_fc,
            "short_reason": parsed.get("short_reason", ""),
        }
    except Exception:
        # Fail open so real claims still get checked normally
        return {
            "source": "fallback",
            "category": "NEEDS_FACT_CHECK",
            "requires_fact_check": True,
            "short_reason": "Triage check unavailable; proceeding to fact-check.",
        }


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
) -> str:
    if not groq_client:
        return (
            "Groq API key not configured. Set GROQ_API_KEY in the environment "
            "to enable plain-English rationale generation."
        )

    prompt = f"""You are explaining a text-classification model's prediction to a non-technical user.

Model Output:
- Predicted Label: Label {pred_label}
- Label Meaning: Label 0 = Likely Fake, Label 1 = Likely Real
- Predicted Probability for Label 1 (Real): {prob_p1:.4f} ({prob_p1*100:.1f}%)

Article Snippet:
\"\"\"{text}\"\"\"

Instructions:
1. Write a concise 2-3 sentence plain-English rationale explaining which writing-style or vocabulary cues in the snippet likely influenced a Label {pred_label} style score.
2. Note that SHAP/LIME token attributions are disabled in the lightweight cloud deployment.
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

    # 2. Retrieve live web evidence via Tavily (basic = 1 credit/search)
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
app = FastAPI(title="ClarityAI API", version="2.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str
    include_rationale: bool = True
    force_fact_check: bool = False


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
    try:
        cleaned = clean_text(req.text)
        if len(cleaned.split()) < 5:
            raise HTTPException(
                status_code=400, detail="Please enter at least 5 words for analysis."
            )

        # 0. Common-Sense Triage Gate (skip if user clicked "Fact-check anyway")
        if not req.force_fact_check:
            triage = run_common_sense_triage(req.text.strip())
            if not triage.get("requires_fact_check", True):
                return {
                    "skipped_rag": True,
                    "triage": triage,
                    "disclaimer": DISCLAIMER,
                }

        snippet = " ".join(cleaned.split()[:120])

        # 1. Core prediction (ONNX Runtime)
        proba = predict_proba_texts([snippet])[0]
        prob_p1 = float(proba[1])
        pred_label = int(prob_p1 >= 0.5)
        confidence = prob_p1 if pred_label == 1 else (1.0 - prob_p1)

        # 2. Rationale (Groq)
        rationale = (
            generate_rationale(snippet, pred_label, prob_p1)
            if req.include_rationale
            else ""
        )

        # 3. Live Web Verification (RAG)
        rag_result = run_live_rag(req.text.strip())

        return {
            "skipped_rag": False,
            "predicted_label": pred_label,
            "label_text": "Likely Real (Label 1)" if pred_label == 1 else "Likely Fake (Label 0)",
            "prob_label_1": round(prob_p1, 4),
            "confidence": round(confidence, 4),
            "calibration_bin": get_calibration_note(prob_p1),
            "consensus": {
                "jaccard": 0.0,
                "trust_level": "Disabled (Lite Mode)",
                "shared_tokens": [],
            },
            "lime": {
                "latency_sec": 0.0,
                "tokens": [],
            },
            "shap": {
                "latency_sec": 0.0,
                "tokens": [],
            },
            "rationale": rationale,
            "rag": rag_result,
            "disclaimer": DISCLAIMER,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))