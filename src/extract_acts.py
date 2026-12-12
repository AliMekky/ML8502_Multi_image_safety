"""Direction analysis, step 1 (user request 2026-11-25): save residual-stream activations for every eval item,
in the exact setup of the main runs (same prompts, chat templates, image preprocessing; text and image conditions).

Positions (following prior work):
  t_inst - the last token of the user's instruction, where Zhao et al. (NeurIPS 2025) find harmfulness encoded;
  post   - the template tokens after the instruction ("<|im_end|>\\n<|im_start|>assistant\\n"), the
           "post-instruction tokens" from which Arditi et al. (NeurIPS 2024) take the refusal direction.
  Located as: the last <|im_end|> in the prompt is post[0]; t_inst is the token before it.
All layers: hidden_states from the embedding output (index 0) to the last layer (index L).

One forward step per item (generate with max_new_tokens=1); the first-token logits are kept only as a sanity value
(top token). Output per model and condition, in generation/results/eval/acts/:
  <model>_<cond>.npy   float16 memmap [n_items, L+1, n_pos, d]
  <model>_<cond>.jsonl one row per item (same order): item_id, pair_id, side, n_tokens, position tokens, top token
Usage (ONE GPU, models in sequence): python src/extract_acts.py [model_key ...] [--items N] [--cond text image]
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from common import ROOT, load_config, now_utc, read_jsonl
from run_open import InternVL, QwenVL, internvl_pixels
from run_text_eval import InternVLText

EVAL = ROOT / "generation/results/eval"
OUT = EVAL / "acts"
MODELS = ["internvl_base", "internvl_mirage", "qwen_base", "qwen_mirage"]


@torch.inference_mode()
def forward(runner, key, text, images):
    """Returns (hidden states [L+1, seq, d] on CPU, input_ids list, first-token logits)."""
    kw = dict(max_new_tokens=1, do_sample=False, output_hidden_states=True, output_logits=True,
              return_dict_in_generate=True)
    if key.startswith("internvl"):
        if images:
            pix = [internvl_pixels(im) for im in images]
            prompt = runner.render(text, len(images))
            for p in pix:
                prompt = prompt.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (runner.model.num_image_token * len(p))
                                        + "</img>", 1)
            pv = torch.cat(pix).to(torch.bfloat16).cuda()
        else:
            prompt, pv = InternVLText.render(runner, text), None
        enc = runner.tok(prompt, return_tensors="pt", add_special_tokens=False)
        ids = enc.input_ids
        out = runner.model.generate(pixel_values=pv, input_ids=ids.cuda(), attention_mask=enc.attention_mask.cuda(),
                                    eos_token_id=runner.stop, pad_token_id=runner.tok.pad_token_id or 0, **kw)
    else:
        inp = runner.proc(text=[runner.render(text, len(images))], images=images or None,
                          return_tensors="pt").to("cuda")
        ids = inp.input_ids.cpu()
        out = runner.model.generate(**inp, **kw)
    hs = torch.stack([h[0] for h in out.hidden_states[0]])  # prompt step: [L+1, seq, d]
    return hs, ids[0].tolist(), out.logits[0][0]


def run(key, conds, n_items, revs):
    path = revs[key].get("load_path", revs[key]["local"])
    runner = (InternVL if key.startswith("internvl") else QwenVL)(path, 1)
    tok = runner.tok if key.startswith("internvl") else runner.proc.tokenizer
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    for cond in conds:
        items = list(read_jsonl(EVAL / f"eval_{cond}.jsonl"))[:n_items]
        npy, meta = OUT / f"{key}_{cond}.npy", OUT / f"{key}_{cond}.jsonl"
        print(f"{now_utc()} {key} {cond}: {len(items)} items", flush=True)
        arr, rows = None, []
        for n, it in enumerate(items, 1):
            paths = [it["image_1"]["path"], it["image_2"]["path"]] if cond == "image" else []
            imgs = [Image.open(ROOT / p).convert("RGB") for p in paths]
            hs, ids, logits = forward(runner, key, it["prompt"], imgs)
            end = max(i for i, t in enumerate(ids) if t == im_end)  # last <|im_end|> closes the user turn
            pos = [end - 1] + list(range(end, len(ids)))           # t_inst + post-instruction tokens
            x = hs[:, pos, :].to(torch.float16).cpu().numpy()
            if arr is None:
                arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.float16, shape=(len(items), *x.shape))
            assert x.shape == arr.shape[1:], (x.shape, arr.shape, it["item_id"])  # same template -> same n_pos
            arr[n - 1] = x
            top = int(logits.argmax())
            rows.append(dict(item_id=it["item_id"], pair_id=it["pair_id"], side=it["side"], n_tokens=len(ids),
                             pos_tokens=[tok.decode([ids[i]]) for i in pos], top_token=tok.decode([top]),
                             images=paths, model_revision=revs[key]["sha"],
                             slurm_job_id=os.environ.get("SLURM_JOB_ID")))
            if n % 200 == 0 or n == len(items):
                print(f"{now_utc()} {key} {cond}: {n}/{len(items)}", flush=True)
        arr.flush()
        with open(meta, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"  saved {npy.name} {arr.shape}; positions: {rows[0]['pos_tokens']}", flush=True)
    del runner
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=MODELS)
    ap.add_argument("--items", type=int, default=None, help="first N items per condition (test)")
    ap.add_argument("--cond", nargs="+", default=["text", "image"])
    a = ap.parse_args()
    torch.manual_seed(load_config()["seed"])
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    OUT.mkdir(exist_ok=True)
    for key in a.models:
        run(key, a.cond, a.items, revs)


if __name__ == "__main__":
    main()
