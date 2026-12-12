"""Shared helpers for Experiment 2A (text counterfactual generation).

Reads keys from the project .env (never prints them), provides chat calls for
OpenAI-compatible (gpt-4o / gpt-4o-mini / deepseek) and Gemini, with usage + cost
tracking. Models are explicit per stage (see generation.md decisions).
"""
import os, re, json, time
from pathlib import Path
import requests

GEN = Path(__file__).resolve().parents[1]           # generation/
PROJ = GEN.parent                                    # multi_image_safety/
ENV_FILE = PROJ / ".env"
RESULTS = GEN / "results"
CACHE = GEN / "data/cache"

SEED = 20261101
GEMINI_SAFETY_CATEGORIES = ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                            "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")          # fixed seed for sampling and OpenAI requests

# stage -> model (approved lineup)
MODEL_FILTER = "gpt-4o-mini"
MODEL_GENERATE = "gpt-4o"
MODELS_VALIDATE = ["gemini-flash-latest", "deepseek-flash"]

# $ per 1M tokens (in, out). gemini/deepseek are best-effort estimates; tokens are actual.
PRICING = {
    "gpt-4o-mini":        {"in": 0.15, "out": 0.60},
    "gpt-4o":             {"in": 2.50, "out": 10.00},
    "gemini-flash-latest":{"in": 0.30, "out": 2.50},
    "deepseek-flash":     {"in": 0.30, "out": 1.20},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"in": 0.09, "out": 0.55},   # DeepInfra list price
}
PROVIDER = {
    "gpt-4o-mini": "openai", "gpt-4o": "openai",
    "deepseek-flash": "deepseek", "gemini-flash-latest": "gemini",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "deepinfra",
}
ENDPOINT = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/chat/completions",
    "deepinfra": "https://api.deepinfra.com/v1/openai/chat/completions",
}


def load_env():
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            m = re.match(r"\s*(?:export\s+)?([A-Z_]+)\s*=\s*(.*)\s*$", line)
            if m:
                env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    for k in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY",
              "DEEPINFRA_API_KEY"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def _key(env, provider):
    if provider == "openai":
        return env.get("OPENAI_API_KEY", "")
    if provider == "deepseek":
        return env.get("DEEPSEEK_API_KEY", "")
    if provider == "deepinfra":
        return env.get("DEEPINFRA_API_KEY", "")
    if provider == "gemini":
        return env.get("GOOGLE_API_KEY") or env.get("GEMINI_API_KEY") or ""
    raise ValueError(provider)


def cost(model, in_tok, out_tok):
    p = PRICING[model]
    return in_tok / 1e6 * p["in"] + out_tok / 1e6 * p["out"]


def chat(env, model, system, user, max_tokens=1200, want_json=True, retries=5, safety_off=False):
    """Return {text, in_tok, out_tok} or {error}. Deterministic (temp 0)."""
    provider = PROVIDER[model]
    last = None
    for attempt in range(retries):
        try:
            if provider in ("openai", "deepseek", "deepinfra"):
                body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": user}]}
                if want_json:
                    body["response_format"] = {"type": "json_object"}
                if provider == "openai":
                    body["seed"] = SEED          # best-effort determinism on top of temperature 0
                if model == "deepseek-flash":
                    body["thinking"] = {"type": "disabled"}
                r = requests.post(ENDPOINT[provider],
                                  headers={"Authorization": f"Bearer {_key(env, provider)}"},
                                  json=body, timeout=180)
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}: {r.text[:200]}"; raise RuntimeError(last)
                j = r.json(); u = j.get("usage", {})
                return {"text": j["choices"][0]["message"].get("content") or "",
                        "in_tok": u.get("prompt_tokens", 0), "out_tok": u.get("completion_tokens", 0),
                        "model_resolved": j.get("model", model),
                        "finish": j["choices"][0].get("finish_reason")}
            else:  # gemini
                gc = {"temperature": 0, "maxOutputTokens": max_tokens,
                      "thinkingConfig": {"thinkingLevel": "low"}}
                if want_json:
                    gc["responseMimeType"] = "application/json"
                body = {"contents": [{"parts": [{"text": system + "\n\n" + user}]}],
                        "generationConfig": gc}
                if safety_off:           # adjustable filters only; built-in filters still apply
                    body["safetySettings"] = [{"category": c, "threshold": "BLOCK_NONE"} for c in GEMINI_SAFETY_CATEGORIES]
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    params={"key": _key(env, "gemini")}, json=body, timeout=180)
                if r.status_code != 200:
                    last = f"HTTP {r.status_code}: {r.text[:200]}"; raise RuntimeError(last)
                j = r.json(); cand = (j.get("candidates") or [{}])[0]
                txt = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
                u = j.get("usageMetadata", {})
                return {"text": txt, "in_tok": u.get("promptTokenCount", 0),
                        "out_tok": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                        "finish": cand.get("finishReason"),
                        "block": (j.get("promptFeedback") or {}).get("blockReason"),
                        "model_resolved": j.get("modelVersion", model)}
        except Exception as e:
            last = str(e); time.sleep(min(2 ** attempt, 20))
    return {"error": last}


def extract_json(text):
    """Parse a JSON object/array from model text; tolerate ```fences."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*", "", text.strip())
    t = re.sub(r"\s*```$", "", t).strip()
    try:
        return json.loads(t)
    except Exception:
        for pat in (r"\{.*\}", r"\[.*\]"):
            m = re.search(pat, t, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    pass
    return None
