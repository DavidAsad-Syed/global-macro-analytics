"""Score FOMC statements with an LLM (Claude): -2 (very dovish) .. +2 (very hawkish).

Design choices:
- Structured output (JSON schema): score, justification, quotes. The API guarantees valid JSON,
  so no fragile parsing.
- Cache: one JSON file per statement in ``data/processed/fomc_llm/<model>/``. The file name has a
  hash of (prompt, text), so changing the prompt re-scores, while re-running costs nothing.
- The prompt asks to judge the text only. The model still knows what happened after each meeting
  (hindsight bias): we cannot remove it, we only limit it (no date, no voter names in the text)
  and discuss it in the results.
- Cost: ``estimate_cost`` counts input tokens with the free token-counting endpoint before any
  paid call; the full scoring runs only after the user's OK.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = ROOT / "data" / "processed" / "fomc_llm"
PROMPT_VERSION = "v1"

# USD per million tokens (input, output), Anthropic first-party prices, 2026-11.
PRICES = {
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
EST_OUTPUT_TOKENS = 600  # JSON (~250) + some thinking at low effort; checked on the pilot run

SYSTEM = """You are a fixed-income strategist reading a Federal Open Market Committee (FOMC) \
policy statement. Rate its monetary-policy stance on this scale:
-2 very dovish: easing now or strongly signalled (rate cuts, new or larger asset purchases, \
very long low-rate guidance).
-1 dovish: leaning towards easier policy or towards keeping policy easy for longer.
 0 neutral: balanced, no clear tilt.
+1 hawkish: leaning towards tighter policy (bias to hike, concern about inflation, less support).
+2 very hawkish: tightening now or strongly signalled (rate hikes, faster balance-sheet reduction).
Judge only the text you are given: its decision, its description of the economy and its \
forward guidance. Do not use any knowledge of what happened after the statement. \
Quote 1 to 3 short exact phrases from the text that drive your score."""

SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [-2, -1, 0, 1, 2]},
        "justification": {"type": "string"},
        "quotes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["score", "justification", "quotes"],
    "additionalProperties": False,
}


def load_env(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); does not override variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def model_name() -> str:
    load_env()
    return os.environ.get("LLM_MODEL", "claude-sonnet-5-5")


def _user_message(text: str) -> list[dict]:
    return [{"role": "user", "content": f"<statement>\n{text}\n</statement>"}]


def _key(text: str) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{SYSTEM}\n{text}".encode()).hexdigest()[:12]


def _cache_path(cache_dir: Path, model: str, date: pd.Timestamp, text: str) -> Path:
    return cache_dir / model / f"{date:%Y%m%d}_{_key(text)}.json"


def _client():
    import anthropic  # imported here so the rest of the package works without the SDK

    load_env()
    return anthropic.Anthropic()


def estimate_cost(texts: pd.Series, model: str | None = None) -> dict[str, float]:
    """Exact input tokens (free count_tokens calls) + assumed output tokens -> USD."""
    model = model or model_name()
    client = _client()
    n_in = 0
    for t in texts:
        r = client.messages.count_tokens(model=model, system=SYSTEM, messages=_user_message(t))
        n_in += r.input_tokens
    p_in, p_out = PRICES[model]
    n_out = EST_OUTPUT_TOKENS * len(texts)
    return {
        "n_statements": len(texts),
        "input_tokens": n_in,
        "output_tokens_est": n_out,
        "usd_est": n_in / 1e6 * p_in + n_out / 1e6 * p_out,
    }


def score_one(client, model: str, text: str) -> dict:
    r = client.beta.messages.create(
        model=model,
        max_tokens=4000,
        system=SYSTEM,
        messages=_user_message(text),
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        # If a safety classifier declines, the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if r.stop_reason == "refusal":
        raise RuntimeError(f"refused: {r.stop_details}")
    out = json.loads(next(b.text for b in r.content if b.type == "text"))
    out["usage"] = {"input": r.usage.input_tokens, "output": r.usage.output_tokens}
    out["served_by"] = r.model
    return out


def score_corpus(
    corpus: pd.DataFrame,
    model: str | None = None,
    cache_dir: Path = DEFAULT_CACHE,
    allow_api: bool = False,
) -> pd.DataFrame:
    """Return llm_score / justification / quotes per date, from cache; call the API only if allowed.

    ``allow_api=False`` (default) never spends money: uncached statements get NaN.
    """
    model = model or model_name()
    client = _client() if allow_api else None
    rows = []
    for date, text in corpus["text"].items():
        path = _cache_path(cache_dir, model, date, text)
        if path.exists():
            res = json.loads(path.read_text(encoding="utf-8"))
        elif allow_api:
            res = score_one(client, model, text)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        else:
            res = {"score": float("nan"), "justification": "", "quotes": [], "usage": None}
        rows.append(
            {
                "date": date,
                "llm_score": res["score"],
                "justification": res["justification"],
                "quotes": res["quotes"],
                "usage": res.get("usage"),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def actual_cost(scores: pd.DataFrame, model: str | None = None) -> float:
    """USD spent according to the cached usage records."""
    p_in, p_out = PRICES[model or model_name()]
    u = [x for x in scores["usage"] if x]
    return sum(x["input"] for x in u) / 1e6 * p_in + sum(x["output"] for x in u) / 1e6 * p_out
