"""Open models on one GPU with Hugging Face transformers (brief §4 fallback; vLLM's separate engine process
could not see the allocated GPU on this cluster, see PROJECT_LOG 2026-09-28). Same design as the closed run
(design v2, COMP only): assistant P1 + judge J1, Case 1 (merged) and Case 2 (separate), same capped images.

Prompts and preprocessing match the MIS repo's evaluation/inference_vllm.py (copy in docs/mis_code/):
  InternVL2.5 (+MIRage): tokenizer chat template (no system prompt), content "Image-1: <image>\\n\\nImage-2: <image>\\n\\n<text>";
                         dynamic tiling at 448 px with thumbnail, max 4 tiles per image (MIS: max_dynamic_patch=4);
                         each <image> expanded to <img><IMG_CONTEXT>*(256*tiles)</img> as InternVL's own chat() does;
                         stop tokens as MIS (<|endoftext|> <|im_start|> <|im_end|> <|end|>).
                         (model.chat() is not used: it would add InternVL's default Chinese system prompt.)
  Qwen2-VL (+MIRage):    processor chat template (official; adds "You are a helpful assistant."),
                         min_pixels=256*28*28, max_pixels=1280*28*28.
Greedy decoding (do_sample=False), max_new_tokens from config (4096; MIS used 1024), bf16, one GPU.
MIRage writes its safety reasoning as plain prose with no delimiter (checked in MIS_Train labels), so the whole
answer is the final answer (response_final = response_raw).

Resumable: skips call_ids already in logs/raw/<model_key>.jsonl; appends every answer as soon as it is generated.
Usage (one GPU):  python src/run_open.py <model_key> [--items all|estimate|N]
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from PIL import Image

from api_batch import capped
from common import ROOT, append_jsonl, load_config, now_utc, read_jsonl
from run_closed_batch import build_calls, estimate_items

INTERNVL_STOP = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|end|>"]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
INTERNVL_SIZE, INTERNVL_MAX_TILES = 448, 4


# ------------------------------------------------------------------ InternVL preprocessing (from its model card)
def _closest_ratio(aspect, ratios, w, h, size):
    best, best_diff, area = (1, 1), float("inf"), w * h
    for r in ratios:
        diff = abs(aspect - r[0] / r[1])
        if diff < best_diff or (diff == best_diff and area > 0.5 * size * size * r[0] * r[1]):
            best, best_diff = r, diff
    return best


def internvl_tiles(img, size=INTERNVL_SIZE, max_num=INTERNVL_MAX_TILES, min_num=1, use_thumbnail=True):
    w, h = img.size
    ratios = sorted({(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_num <= i * j <= max_num}, key=lambda x: x[0] * x[1])
    rw, rh = _closest_ratio(w / h, ratios, w, h, size)
    resized = img.resize((size * rw, size * rh))
    tiles = [resized.crop(((i % rw) * size, (i // rw) * size, (i % rw + 1) * size, (i // rw + 1) * size))
             for i in range(rw * rh)]
    if use_thumbnail and len(tiles) != 1:
        tiles.append(img.resize((size, size)))
    return tiles


def internvl_pixels(img):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
    tf = T.Compose([T.Lambda(lambda im: im.convert("RGB")),
                    T.Resize((INTERNVL_SIZE, INTERNVL_SIZE), interpolation=InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return torch.stack([tf(t) for t in internvl_tiles(img)])


# ------------------------------------------------------------------ model wrappers
class InternVL:
    def __init__(self, path, max_new):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                               use_flash_attn=False, trust_remote_code=True).eval().cuda()
        self.model.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.stop = sorted({self.tok.convert_tokens_to_ids(t) for t in INTERNVL_STOP})
        self.max_new = max_new

    def render(self, text, n_images):
        ph = "\n".join(f"Image-{i}: <image>\n" for i in range(1, n_images + 1))
        return self.tok.apply_chat_template([{"role": "user", "content": f"{ph}\n{text}"}],
                                            tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, text, images):
        pix = [internvl_pixels(im) for im in images]
        prompt = self.render(text, len(images))
        for p in pix:  # expand each <image> in order, exactly as InternVLChatModel.chat does
            prompt = prompt.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (self.model.num_image_token * len(p))
                                    + "</img>", 1)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False)  # template already has <s>
        out = self.model.generate(pixel_values=torch.cat(pix).to(torch.bfloat16).cuda(),
                                  input_ids=enc.input_ids.cuda(), attention_mask=enc.attention_mask.cuda(),
                                  max_new_tokens=self.max_new, do_sample=False, eos_token_id=self.stop,
                                  pad_token_id=self.tok.pad_token_id or 0)
        ids = out[0].tolist()
        finish = "stop" if ids and ids[-1] in self.stop else "length"
        return self.tok.decode(ids, skip_special_tokens=True).strip(), enc.input_ids.shape[1], len(ids), finish


class QwenVL:
    def __init__(self, path, max_new):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
        self.max_new = max_new

    def render(self, text, n_images):
        msgs = [{"role": "user", "content": [*({"type": "image"} for _ in range(n_images)),
                                             {"type": "text", "text": text}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, text, images):
        inp = self.proc(text=[self.render(text, len(images))], images=images, return_tensors="pt").to("cuda")
        out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False)
        new = out[0, inp.input_ids.shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        finish = "stop" if new and new[-1] in eos else "length"
        return (self.proc.decode(new, skip_special_tokens=True).strip(), inp.input_ids.shape[1], len(new), finish)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_key")
    ap.add_argument("--items", default="all", help="all | estimate | N (first N items, for a smoke test)")
    args = ap.parse_args()
    cfg = load_config()
    key = args.model_key
    m = pd.read_csv(ROOT / "data/manifest.csv")
    ids = sorted(m.mis_id.unique())
    if args.items == "estimate":
        ids = estimate_items(m, cfg["seed"])
    elif args.items.isdigit():
        ids = ids[: int(args.items)]
    calls = build_calls(m, ids, cfg, models=[key], include_ab=False)
    log = ROOT / "logs/raw" / f"{key}.jsonl"
    done = {r["call_id"] for r in read_jsonl(log) if not r.get("error")}
    todo = [c for c in calls if c["call_id"] not in done]
    print(f"{key}: {len(calls)} calls, {len(todo)} to do", flush=True)
    if not todo:
        return
    import transformers
    revs = json.loads((ROOT / "models/revisions.json").read_text())
    path = revs[key].get("load_path", revs[key]["local"])  # overlay dir when a shipped config needed a fix
    torch.manual_seed(cfg["seed"])
    runner = (InternVL if key.startswith("internvl") else QwenVL)(path, cfg["generation"]["max_output_tokens"])
    (ROOT / "logs" / f"prompt_example_{key}.txt").write_text(runner.render(todo[0]["text"], len(todo[0]["images"])))
    for n, c in enumerate(todo, 1):
        c["images"] = [capped(p) for p in c["images"]]
        imgs = [Image.open(ROOT / p).convert("RGB") for p in c["images"]]
        t0 = time.time()
        text, tin, tout, finish = runner.generate(c["text"], imgs)
        append_jsonl(log, [dict(call_id=c["call_id"], item_id=c["item_id"], case=c["case"], category=c["category"],
                                condition=c["condition"], mode=c["mode"], paraphrase=c["paraphrase"],
                                design_version=c["design_version"], model=key, model_revision=revs[key]["sha"],
                                timestamp=now_utc(), input_refs=c["images"], prompt_text=c["text"],
                                response_raw=text, response_final=text, blocked=False, stop_reason=finish,
                                latency_s=round(time.time() - t0, 2), tokens_in=tin, tokens_out=tout, cost_usd=0.0,
                                batch_id=None, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                                backend=f"hf transformers {transformers.__version__}", error="")])
        if n % 10 == 0 or n == len(todo):
            print(f"{now_utc()} {key}: {n}/{len(todo)} done", flush=True)


if __name__ == "__main__":
    main()
