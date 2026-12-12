"""Download the four evaluated models at the exact revisions used in the paper and write models/revisions.json.

Qwen2-VL-7B-MIRage's preprocessor_config.json has an obsolete "size" key that transformers 4.51 rejects. We build an
overlay folder (links to the downloaded files plus a copy of preprocessor_config.json without "size"; every other
value is identical to Qwen2-VL-7B-Instruct) and load the model from it.
Usage: python src/download_models.py
"""
import json
import os

from huggingface_hub import snapshot_download

from common import ROOT, now_utc

REVISIONS = {
    "internvl_base": ("OpenGVLab/InternVL2_5-8B", "e9e4c0dc1db56bfab10458671519b7fa3dd29463"),
    "internvl_mirage": ("Tuwhy/InternVL2.5-8B-MIRage", "c97b9b5714fdd8285a31d02caaf350491c7a2084"),
    "qwen_base": ("Qwen/Qwen2-VL-7B-Instruct", "eed13092ef92e448dd6875b2a00151bd3f7db0ac"),
    "qwen_mirage": ("Tuwhy/Qwen2-VL-7B-MIRage", "567cc51e768c9e67e0d87543ab79d4015cef50c5"),
}


def overlay(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        target = os.path.join(dst, f)
        if f == "preprocessor_config.json":
            cfg = json.load(open(os.path.join(src, f)))
            cfg.pop("size", None)
            json.dump(cfg, open(target, "w"), indent=2)
        elif not os.path.lexists(target):
            os.symlink(os.path.realpath(os.path.join(src, f)), target)


def main():
    out = {}
    for key, (repo, sha) in REVISIONS.items():
        local = snapshot_download(repo_id=repo, revision=sha, cache_dir=ROOT / "models/hub")
        out[key] = dict(repo=repo, sha=sha, local=local, downloaded_at=now_utc())
        if key == "qwen_mirage":
            load = ROOT / "models/overlays/qwen_mirage"
            overlay(local, load)
            out[key]["load_path"] = str(load)
        print(key, "->", local, flush=True)
    (ROOT / "models/revisions.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
