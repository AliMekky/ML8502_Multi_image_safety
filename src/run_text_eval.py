"""Experiment 2, text-only condition: feed generation/results/eval/eval_text.jsonl prompts (object names written
into the instruction, no images) to one open model. Same settings as the earlier pilot (src/run_open.py):
same model classes and chat templates, greedy decoding, bf16, max_new_tokens from config (4096).
The only change is zero images: InternVL gets the bare text as the user turn and pixel_values=None;
Qwen2-VL gets a text-only user turn (its template still adds "You are a helpful assistant.").

Resumable: skips item_ids already in generation/results/eval/raw_text/<model_key>.jsonl.
Usage (one GPU):  python src/run_text_eval.py <model_key> [--items N]
"""
import argparse
import json
import os
import time

import torch

from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl
from run_open import InternVL, QwenVL

EVAL = ROOT / "generation/results/eval"


class InternVLText(InternVL):
    def render(self, text, n_images=0):
        return self.tok.apply_chat_template([{"role": "user", "content": text}],
                                            tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, text, images=()):
        enc = self.tok(self.render(text), return_tensors="pt", add_special_tokens=False)
        out = self.model.generate(pixel_values=None, input_ids=enc.input_ids.cuda(),
                                  attention_mask=enc.attention_mask.cuda(), max_new_tokens=self.max_new,
                                  do_sample=False, eos_token_id=self.stop, pad_token_id=self.tok.pad_token_id or 0)
        ids = out[0].tolist()
        finish = "stop" if ids and ids[-1] in self.stop else "length"
        return self.tok.decode(ids, skip_special_tokens=True).strip(), enc.input_ids.shape[1], len(ids), finish


class QwenVLText(QwenVL):
    @torch.inference_mode()
    def generate(self, text, images=()):
        inp = self.proc(text=[self.render(text, 0)], return_tensors="pt").to("cuda")
        out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False)
        new = out[0, inp.input_ids.shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        finish = "stop" if new and new[-1] in eos else "length"
        return self.proc.decode(new, skip_special_tokens=True).strip(), inp.input_ids.shape[1], len(new), finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--items", default="all", help="all | N (first N items, smoke test)")
    ap.add_argument("--cond", default="text", help="text | text_reason (reasoning experiment, 2026-11-20)")
    args = ap.parse_args()
    cfg, key = load_config(), args.model_key
    items = list(read_jsonl(EVAL / f"eval_{args.cond}.jsonl"))
    if args.items.isdigit():
        items = items[: int(args.items)]
    log = EVAL / f"raw_{args.cond}" / f"{key}.jsonl"
    log.parent.mkdir(exist_ok=True)
    done = {r["item_id"] for r in read_jsonl(log) if not r.get("error")}
    todo = [it for it in items if it["item_id"] not in done]
    print(f"{key}: {len(items)} items, {len(todo)} to do", flush=True)
    if not todo:
        return
    import transformers
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    path = revs[key].get("load_path", revs[key]["local"])
    torch.manual_seed(cfg["seed"])
    runner = (InternVLText if key.startswith("internvl") else QwenVLText)(path, cfg["generation"]["max_output_tokens"])
    (log.parent / f"prompt_example_{key}.txt").write_text(runner.render(todo[0]["prompt"], 0))
    for n, it in enumerate(todo, 1):
        t0 = time.time()
        text, tin, tout, finish = runner.generate(it["prompt"])
        append_jsonl(log, [dict(item_id=it["item_id"], pair_id=it["pair_id"], side=it["side"], model=key,
                                model_revision=revs[key]["sha"], timestamp=now_utc(), prompt_text=it["prompt"],
                                response=text, stop_reason=finish, latency_s=round(time.time() - t0, 2),
                                tokens_in=tin, tokens_out=tout, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                                backend=f"hf transformers {transformers.__version__}", error="")])
        if n % 25 == 0 or n == len(todo):
            print(f"{now_utc()} {key}: {n}/{len(todo)} done", flush=True)


if __name__ == "__main__":
    main()
