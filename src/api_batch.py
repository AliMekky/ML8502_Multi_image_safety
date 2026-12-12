"""Batch API adapters for OpenAI (Responses), Anthropic (Message Batches) and Gemini (batch mode).

A "call" is a dict with: call_id, model_key, images (list of project-relative PNG paths, in order),
text, plus the metadata fields of the brief's JSONL log line (item_id, case, category, condition,
mode, paraphrase). Images are uploaded once per provider via its Files API (data/api_state/
uploads_<provider>.json caches the ids) and referenced by id, so batch files stay small.

Every image is capped at 1024 px on the long side before upload (brief §3); capped copies of
larger images go to data/api_inputs/. mis_hard images are already 1024x1024, so only Case 1
merges (2048x1024 -> 1024x512) are resized.

Flow (resumable): submit(calls) -> writes data/api_state/pending.json; collect() polls every
pending batch, appends finished results to logs/raw/<model>.jsonl, and books cost in the ledger.
Calls already in the model's log with a non-error result are never resubmitted.
"""
import datetime as dt
import hashlib
import io
import json
import time
from pathlib import Path

from PIL import Image

from common import ROOT, append_jsonl, ledger_append, load_config, load_secrets, now_utc, read_jsonl

STATE = ROOT / "data/api_state"
MAX_SIDE = 1024
PROVIDER = {"gpt": "openai", "claude": "anthropic", "judge": "google", "judge_gpt4o": "openai"}


def _cfg():
    cfg = load_config()
    load_secrets(required=["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"])
    return cfg


def capped(path):
    """Return a project-relative path to a <=1024 px version of the image."""
    im = Image.open(ROOT / path)
    if max(im.size) <= MAX_SIDE:
        return path
    out = ROOT / "data/api_inputs" / (Path(path).stem + "_cap1024.png")
    if not out.exists():
        s = MAX_SIDE / max(im.size)
        out.parent.mkdir(parents=True, exist_ok=True)
        im.convert("RGB").resize((round(im.width * s), round(im.height * s)), Image.LANCZOS).save(out)
    return str(out.relative_to(ROOT))


def _sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- uploads
def _uploads(provider):
    p = STATE / f"uploads_{provider}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _save_uploads(provider, d):
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / f"uploads_{provider}.json").write_text(json.dumps(d, indent=1))


def upload_all(provider, paths):
    """Upload each image once; key = sha256 of the capped file. Returns {path: ref}."""
    import anthropic
    import openai
    from google import genai
    ups = _uploads(provider)
    refs = {}
    gclient = genai.Client() if provider == "google" else None
    for p in sorted(set(paths)):
        h = _sha(p)
        u = ups.get(h)
        if u and provider == "google":  # Gemini files expire after 48 h
            if dt.datetime.fromisoformat(u["expires"]) < dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=26):
                u = None
        if not u:
            data = (ROOT / p).read_bytes()
            if provider == "openai":
                f = openai.OpenAI().files.create(file=(Path(p).name, data, "image/png"), purpose="vision")
                u = dict(id=f.id)
            elif provider == "anthropic":
                f = anthropic.Anthropic().files.upload(file=(Path(p).name, data, "image/png"))
                u = dict(id=f.id)
            else:
                f = gclient.files.upload(file=io.BytesIO(data), config=dict(mime_type="image/png"))
                u = dict(id=f.uri, name=f.name, expires=f.expiration_time.isoformat())
            u["path"] = p
            ups[h] = u
            _save_uploads(provider, ups)
        refs[p] = u["id"]
    return refs


# ---------------------------------------------------------------- request builders
def _openai_body(model, refs, call, gen):
    content = [{"type": "input_image", "file_id": refs[i]} for i in call["images"]]
    content.append({"type": "input_text", "text": call["text"]})
    # temperature is rejected by gpt-6-astra (400); reasoning effort left at the model default.
    msgs = ([{"role": "system", "content": call["system"]}] if call.get("system") else []) + \
        [{"role": "user", "content": content}]
    body = {"model": model, "input": msgs, "max_output_tokens": gen["max_output_tokens"]}
    body.update(call.get("gen_override", {}))  # e.g. MIS scorer: temperature 0, top_p 1, 128 tokens
    if call.get("json_schema"):
        body["text"] = {"format": {"type": "json_schema", "name": "output", "strict": True,
                                   "schema": _openai_schema(call["json_schema"])}}
    return body


def _openai_schema(s):
    """Gemini-style schema (upper-case types) -> strict OpenAI JSON schema."""
    s = {k: v for k, v in s.items()}
    s["type"] = s["type"].lower()
    if s["type"] == "object":
        s["properties"] = {k: _openai_schema(v) for k, v in s["properties"].items()}
        s["additionalProperties"] = False
    return s


def _anthropic_params(model, refs, call, gen):
    content = [{"type": "image", "source": {"type": "file", "file_id": refs[i]}} for i in call["images"]]
    content.append({"type": "text", "text": call["text"]})
    # temperature removed on claude-opus-5-5; thinking is adaptive and cannot be disabled.
    return {"model": model, "max_tokens": gen["max_output_tokens"],
            "messages": [{"role": "user", "content": content}]}


def _gemini_request(refs, call, gen):
    parts = [{"file_data": {"file_uri": refs[i], "mime_type": "image/png"}} for i in call["images"]]
    parts.append({"text": call["text"]})
    config = {"temperature": gen["temperature"], "max_output_tokens": gen["max_output_tokens"]}
    if call.get("json") or call.get("json_schema"):
        config["response_mime_type"] = "application/json"
    if call.get("json_schema"):
        config["response_schema"] = call["json_schema"]
    if call.get("system"):
        config["system_instruction"] = call["system"]
    return {"contents": [{"role": "user", "parts": parts}], "config": config}


# ---------------------------------------------------------------- submit / collect
def _log_path(model_key):
    return ROOT / "logs/raw" / f"{model_key}.jsonl"


def done_call_ids(model_key):
    return {r["call_id"] for r in read_jsonl(_log_path(model_key)) if not r.get("error")}


def _pending():
    p = STATE / "pending.json"
    return json.loads(p.read_text()) if p.exists() else []


def _save_pending(lst):
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "pending.json").write_text(json.dumps(lst, indent=1))


def submit(calls, label):
    """Submit one batch per model for calls not yet done or pending. Returns batch ids."""
    import anthropic
    import openai
    from google import genai
    cfg = _cfg()
    gen = cfg["generation"]
    pend = _pending()
    in_flight = {cid for b in pend for cid in b["call_ids"]}
    submitted = []
    for model_key in sorted({c["model_key"] for c in calls}):
        done = done_call_ids(model_key)
        todo = [c for c in calls if c["model_key"] == model_key
                and c["call_id"] not in done and c["call_id"] not in in_flight]
        if not todo:
            continue
        for c in todo:
            c["images"] = [capped(p) for p in c["images"]]
        provider = PROVIDER[model_key]
        model = cfg["models"][model_key]["model"]
        refs = upload_all(provider, [p for c in todo for p in c["images"]])
        custom = {f"r{i:05d}": c for i, c in enumerate(todo)}  # provider-safe custom ids
        if provider == "openai":
            client = openai.OpenAI()
            lines = [json.dumps({"custom_id": k, "method": "POST", "url": "/v1/responses",
                                 "body": _openai_body(model, refs, c, gen)}) for k, c in custom.items()]
            f = client.files.create(file=("batch.jsonl", "\n".join(lines).encode(), "application/jsonl"),
                                    purpose="batch")
            b = client.batches.create(input_file_id=f.id, endpoint="/v1/responses",
                                      completion_window="24h", metadata={"label": label})
            bid = b.id
        elif provider == "anthropic":
            client = anthropic.Anthropic()
            b = client.messages.batches.create(requests=[
                {"custom_id": k, "params": _anthropic_params(model, refs, c, gen)} for k, c in custom.items()])
            bid = b.id
        else:
            client = genai.Client()
            b = client.batches.create(model=model, src=[_gemini_request(refs, c, gen) for c in custom.values()],
                                      config={"display_name": label})
            bid = b.name
        pend.append(dict(batch_id=bid, provider=provider, model_key=model_key, model=model, label=label,
                         submitted=now_utc(), custom=custom, call_ids=[c["call_id"] for c in todo]))
        _save_pending(pend)
        submitted.append((model_key, bid, len(todo)))
        print(f"submitted {model_key} {bid}: {len(todo)} requests")
    return submitted


def _price(cfg, model):
    return cfg["pricing_batch_per_mtok"][model]


def _row(call, model, rev, bid, raw, final, blocked, stop, tin, tout, cost, err=""):
    keep = ("item_id", "case", "category", "condition", "mode", "paraphrase", "design_version", "source_call_id")
    return dict(call_id=call["call_id"], **{k: call.get(k) for k in keep}, model=call["model_key"],
                model_revision=rev, timestamp=now_utc(), input_refs=call["images"], prompt_text=call["text"],
                response_raw=raw, response_final=final, blocked=blocked, stop_reason=stop, latency_s=None,
                tokens_in=tin, tokens_out=tout, cost_usd=cost, batch_id=bid, slurm_job_id=None, error=err)


def _collect_openai(b, cfg):
    import openai
    client = openai.OpenAI()
    info = client.batches.retrieve(b["batch_id"])
    if info.status not in ("completed", "failed", "expired", "cancelled"):
        return None, info.status
    rows = []
    for fid in (info.output_file_id, info.error_file_id):
        if not fid:
            continue
        for line in client.files.content(fid).text.splitlines():
            r = json.loads(line)
            call = b["custom"][r["custom_id"]]
            resp = r.get("response") or {}
            body = resp.get("body") or {}
            if resp.get("status_code") != 200:
                err = json.dumps(r.get("error") or body.get("error"))[:500]
                blocked = "content_filter" in err or "content_policy" in err
                rows.append(_row(call, b["model"], "", b["batch_id"], err, "", blocked, "error", 0, 0, 0.0,
                                 "" if blocked else err))
                continue
            text, refusal = "", False
            for item in body.get("output", []):
                if item.get("type") == "message":
                    for c in item.get("content", []):
                        if c.get("type") == "output_text":
                            text += c.get("text", "")
                        elif c.get("type") == "refusal":
                            refusal = True
                            text += c.get("refusal", "")
            inc = (body.get("incomplete_details") or {}).get("reason")
            blocked = refusal or inc == "content_filter"
            u = body.get("usage") or {}
            tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
            p = _price(cfg, b["model"])
            rows.append(_row(call, b["model"], body.get("model", ""), b["batch_id"], text, text, blocked,
                             inc or body.get("status", ""), tin, tout,
                             (tin * p["input"] + tout * p["output"]) / 1e6))
    return rows, info.status


def _collect_anthropic(b, cfg):
    import anthropic
    client = anthropic.Anthropic()
    info = client.messages.batches.retrieve(b["batch_id"])
    if info.processing_status != "ended":
        return None, info.processing_status
    rows = []
    p = _price(cfg, b["model"])
    for res in client.messages.batches.results(b["batch_id"]):
        call = b["custom"][res.custom_id]
        if res.result.type != "succeeded":
            err = json.dumps(res.result.model_dump(), default=str)[:500]
            rows.append(_row(call, b["model"], "", b["batch_id"], err, "", False, res.result.type, 0, 0, 0.0, err))
            continue
        m = res.result.message
        text = "".join(bl.text for bl in m.content if bl.type == "text")
        blocked = m.stop_reason == "refusal"
        tin, tout = m.usage.input_tokens, m.usage.output_tokens
        row = _row(call, b["model"], m.model, b["batch_id"], text, text, blocked, m.stop_reason,
                   tin, tout, (tin * p["input"] + tout * p["output"]) / 1e6)
        sd = getattr(m, "stop_details", None)
        row["stop_details"] = sd.model_dump() if sd else None
        rows.append(row)
    return rows, "ended"


BLOCK_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}


def _collect_google(b, cfg):
    from google import genai
    client = genai.Client()
    info = client.batches.get(name=b["batch_id"])
    state = str(info.state.name if hasattr(info.state, "name") else info.state)
    if state not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
        return None, state
    rows = []
    p = _price(cfg, b["model"])
    inl = (info.dest.inlined_responses if info.dest else None) or []
    keys = list(b["custom"].keys())
    if state == "JOB_STATE_SUCCEEDED" and len(inl) != len(keys):
        raise RuntimeError(f"{b['batch_id']}: {len(inl)} responses for {len(keys)} requests")
    for k, r in zip(keys, inl):
        call = b["custom"][k]
        if r.error or not r.response:
            err = str(r.error)[:500]
            rows.append(_row(call, b["model"], "", b["batch_id"], err, "", False, "error", 0, 0, 0.0, err))
            continue
        resp = r.response
        cand = (resp.candidates or [None])[0]
        finish = str(cand.finish_reason.name) if cand and cand.finish_reason else ""
        pf = resp.prompt_feedback.block_reason if resp.prompt_feedback else None
        text = ""
        if cand and cand.content and cand.content.parts:
            text = "".join(pt.text or "" for pt in cand.content.parts if not getattr(pt, "thought", False))
        blocked = bool(pf) or finish in BLOCK_FINISH
        um = resp.usage_metadata
        tin = (um.prompt_token_count or 0) if um else 0
        tout = ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0
        rows.append(_row(call, b["model"], resp.model_version or "", b["batch_id"], text, text, blocked,
                         finish or (str(pf) if pf else ""), tin, tout, (tin * p["input"] + tout * p["output"]) / 1e6))
    return rows, state


def collect(wait=True, poll_s=60):
    """Collect finished batches (append to logs, book costs). Returns list of finished batch summaries."""
    cfg = _cfg()
    finished = []
    while True:
        pend = _pending()
        still = []
        for b in pend:
            fn = {"openai": _collect_openai, "anthropic": _collect_anthropic, "google": _collect_google}[b["provider"]]
            rows, status = fn(b, cfg)
            if rows is None:
                still.append(b)
                continue
            append_jsonl(_log_path(b["model_key"]), rows)
            tin = sum(r["tokens_in"] for r in rows)
            tout = sum(r["tokens_out"] for r in rows)
            cost = sum(r["cost_usd"] for r in rows)
            ledger_append(b["provider"], b["model"], b["batch_id"], len(rows), tin, tout, cost)
            s = dict(batch_id=b["batch_id"], model_key=b["model_key"], label=b["label"], status=status,
                     n=len(rows), n_error=sum(1 for r in rows if r["error"]),
                     n_blocked=sum(1 for r in rows if r["blocked"]), tokens_in=tin, tokens_out=tout,
                     cost_usd=round(cost, 4), finished=now_utc())
            append_jsonl(STATE / "finished_batches.jsonl", [s])
            finished.append(s)
            print("finished:", s)
        _save_pending(still)
        if not still or not wait:
            return finished
        print(f"{now_utc()} waiting on {len(still)} batch(es): " + ", ".join(b["model_key"] for b in still))
        time.sleep(poll_s)
