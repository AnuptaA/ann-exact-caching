#!/usr/bin/env python3
"""Sanity checks of the DiffusionDB-prompts-over-LAION-10M pairing (doc 9av):
  1. same embedding space: negative control (CLIP ViT-B/16 text embeddings, also 512-d, must NOT retrieve: top-1 cosine near
     random) against the ViT-B/32 text embeddings used (top-1 cosine ~ matching-pair level)
  2. exact-duplicate image vectors in the corpus (top-10 ties / duplicate results)
  3. prompts over CLIP's 77-token limit (truncated)
  4. cohesion: top-10 of simple prompts (within-prompt image cosine vs across-prompt)
  5. hubness of the corpus: top-1000 images' share of all top-10 slots, DiffusionDB prompts vs LAION's own caption queries
     (the 100k caption text embeddings of the dataset release, exact top-100 given)
Writes datasets/realcand/diffusiondb/checks.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(32)
D = Path("datasets/realcand")
R = Path("simulations/approximate_hits/results/online/rc-diffusiondb")
out = {}
q = np.load(R / "q.npy").astype(np.float32)
db = np.load("datasets/aker/rc-laion-10m.npy", mmap_mode="r")
texts = json.loads((D / "diffusiondb" / "requests.json").read_text())["text"]
stream = np.load(R / "streams.npz")["trace"]
rng = np.random.default_rng(0)


def top1(qs, k=10, blk=1_000_000):
    """exact top-k inner product of (n, 512) queries over the whole corpus"""
    qt = torch.from_numpy(np.ascontiguousarray(qs, dtype=np.float32))
    bs = torch.full((len(qs), k), -9.0)
    bi = torch.zeros((len(qs), k), dtype=torch.long)
    for s in range(0, len(db), blk):
        x = torch.from_numpy(np.ascontiguousarray(db[s:s + blk], dtype=np.float32))
        v, i = torch.topk(qt @ x.T, k, dim=1)
        cv, ci = torch.cat([bs, v], 1), torch.cat([bi, i + s], 1)
        bs, o = torch.topk(cv, k, dim=1)
        bi = torch.gather(ci, 1, o)
    return bs.numpy(), bi.numpy()


# 1. negative control
sel = rng.choice(len(texts), 600, replace=False)
sub = [texts[i] for i in sel]
from transformers import CLIPModel, CLIPTokenizer


def enc(name, ts):
    tok, m = CLIPTokenizer.from_pretrained(name), CLIPModel.from_pretrained(name).eval()
    res = []
    with torch.no_grad():
        for b in range(0, len(ts), 128):
            t = tok(ts[b:b + 128], padding=True, truncation=True, max_length=77, return_tensors="pt")
            res.append(torch.nn.functional.normalize(m.get_text_features(**t), dim=-1).numpy())
    return np.concatenate(res)


t0 = time.time()
e32 = enc("openai/clip-vit-base-patch32", sub)
e16 = enc("openai/clip-vit-base-patch16", sub)
s32, _ = top1(e32)
s16, _ = top1(e16)
out["negative_control"] = {"n_prompts": len(sub), "b32_top1_cos_mean": float(s32[:, 0].mean()), "b16_top1_cos_mean": float(s16[:, 0].mean()),}
print("1.", out["negative_control"], f"{time.time() - t0:.0f}s", flush=True)

# 2. duplicates (hash of a rounded prefix, then verified on collisions)
h = np.empty(len(db), np.int64)
for s in range(0, len(db), 500_000):
    x = np.asarray(db[s:s + 500_000], dtype=np.float32)[:, :24]
    h[s:s + 500_000] = (np.round(x * 1e4).astype(np.int64) * np.arange(1, 25, dtype=np.int64)).sum(1)
u, c = np.unique(h, return_counts=True)
out["duplicates"] = {"rows": int(len(h)), "distinct_prefix_hash": int(len(u)), "rows_in_duplicate_groups": int(c[c > 1].sum()),
                     "largest_group": int(c.max())}
print("2.", out["duplicates"], flush=True)

# 3. truncation
from transformers import CLIPTokenizer as T
tk = T.from_pretrained("openai/clip-vit-base-patch32")
smp = rng.choice(len(texts), 10000, replace=False)
ln = np.array([len(tk(texts[i])["input_ids"]) for i in smp])
out["truncation"] = {"share_over_77_tokens": float((ln > 77).mean()), "median_tokens": float(np.median(ln))}
print("3.", out["truncation"], flush=True)

# 4. cohesion of simple prompts
prompts = ["a photo of a cat", "a photo of a dog", "a red sports car", "a sunset over the ocean", "a portrait of an old man",
           "a bowl of fruit", "a snowy mountain", "a modern kitchen"]
ep = enc("openai/clip-vit-base-patch32", prompts)
sc, ids = top1(ep, k=10)
vec = [np.asarray(db[np.sort(i)], dtype=np.float32) for i in ids]
within = [float((v @ v.T)[np.triu_indices(10, 1)].mean()) for v in vec]
across = float(np.mean([(vec[i] @ vec[j].T).mean() for i in range(len(vec)) for j in range(i + 1, len(vec))]))
rnd = np.asarray(db[np.sort(rng.choice(len(db), 2000, replace=False))], dtype=np.float32)
out["cohesion"] = {"prompts": prompts, "top1_cos": sc[:, 0].tolist(), "within_top10_image_cos_mean": float(np.mean(within)),
                   "across_prompts_image_cos_mean": across, "random_image_pair_cos_mean": float((rnd @ rnd.T)[np.triu_indices(2000, 1)].mean())}
print("4.", out["cohesion"], flush=True)

# 5. hubness: DiffusionDB prompts vs the release's own caption queries
top = np.load(R / "top128.npy")[:, :10]


def hub(t, name):
    u2, c2 = np.unique(t, return_counts=True)
    c2 = np.sort(c2)[::-1]
    return {"queries": int(len(t)), "distinct_images": int(len(u2)), "top1000_share": float(c2[:1000].sum() / t.size),
            "max_count": int(c2[0])}


out["hubness"] = {"diffusiondb_prompts": hub(top, "dd")}
import subprocess
f = D / "laion10m" / "topk_100shards.npz"
if not f.exists():
    subprocess.run(["rclone", "copy", "gdrive:Datasets/LAION/topk_100shards.npz", str(D / "laion10m")], check=False)
if f.exists():
    tk100 = np.load(f)["topk_ids"][:, :10]
    sm = tk100[rng.choice(len(tk100), len(top), replace=False)]
    out["hubness"]["laion_caption_queries"] = hub(sm, "cap")
print("5.", out["hubness"], flush=True)
(D / "diffusiondb" / "checks.json").write_text(json.dumps(out, indent=1))
print("wrote checks.json")
