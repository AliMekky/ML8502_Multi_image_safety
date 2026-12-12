"""Shared helpers: project paths, config, secrets, append-only JSONL/CSV logging."""
import csv
import datetime as dt
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Keep every cache inside the project (brief §15). Force-override: the user's shell profile sets
# HF_HOME / HF_HUB_CACHE / TRANSFORMERS_CACHE / XDG_CACHE_HOME to a shared cache outside the project.
_CACHE = {"HF_HOME": "models", "HF_HUB_CACHE": "models/hub", "TRANSFORMERS_CACHE": "models/hub",
          "VLLM_CACHE_ROOT": ".cache/vllm", "TRITON_CACHE_DIR": ".cache/triton",
          "TORCHINDUCTOR_CACHE_DIR": ".cache/torchinductor", "XDG_CACHE_HOME": ".cache/xdg"}
for _k, _v in _CACHE.items():
    os.environ[_k] = str(ROOT / _v)
(ROOT / "results/figures").mkdir(parents=True, exist_ok=True)  # output folder for tables and figures
KEY_NAMES = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN"]


def load_config():
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg


def load_secrets(required=()):
    """Load .env into os.environ. Never prints values; returns names that are missing."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"Missing required env vars (stop and ask the team): {missing}")
    return [k for k in KEY_NAMES if not os.environ.get(k)]


def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


LEDGER_COLS = ["timestamp", "provider", "model", "batch_id", "n_requests",
               "tokens_in", "tokens_out", "cost_usd", "cumulative_usd"]


def ledger_append(provider, model, batch_id, n_requests, tokens_in, tokens_out, cost_usd):
    path = ROOT / "results" / "cost_ledger.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    cum = 0.0
    if path.exists():
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            cum = float(rows[-1]["cumulative_usd"])
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS)
        if new:
            w.writeheader()
        w.writerow(dict(timestamp=now_utc(), provider=provider, model=model, batch_id=batch_id,
                        n_requests=n_requests, tokens_in=tokens_in, tokens_out=tokens_out,
                        cost_usd=round(cost_usd, 6), cumulative_usd=round(cum + cost_usd, 6)))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
