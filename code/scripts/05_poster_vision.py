"""Image analytics on TMDB posters: hand-crafted colour/complexity features + CLIP embeddings
and zero-shot visual attributes."""
import os, glob, numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

torch.set_num_threads(2)
ids = pd.read_parquet("data/processed/panel_base.parquet").id.tolist()
paths = {i: f"posters/{i}.jpg" for i in ids if os.path.exists(f"posters/{i}.jpg") and os.path.getsize(f"posters/{i}.jpg") > 1000}

def colour_feats(img):
    a = np.asarray(img.convert("RGB").resize((120, 180))).astype(float) / 255
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hsv = np.asarray(img.convert("RGB").resize((120, 180)).convert("HSV")).astype(float) / 255
    rg, yb = r - g, 0.5 * (r + g) - b
    colourful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    edges = np.asarray(img.convert("L").resize((120, 180)).filter(ImageFilter.FIND_EDGES)).astype(float) / 255
    return dict(brightness=hsv[..., 2].mean(), saturation=hsv[..., 1].mean(), colourfulness=colourful,
                dark_share=(hsv[..., 2] < 0.25).mean(), warm_share=((r > b) & (r > 0.4)).mean(),
                visual_complexity=(edges > 0.2).mean())

PROMPTS = {
    "face_closeup": ("a movie poster dominated by a close-up of one person's face", "a movie poster with no close-up face"),
    "ensemble_cast": ("a movie poster showing a group of many characters", "a movie poster showing a single character"),
    "animated": ("an animated cartoon movie poster", "a live-action photographic movie poster"),
    "dark_mood": ("a dark, moody, ominous movie poster", "a bright, cheerful movie poster"),
    "action_spectacle": ("a movie poster with explosions, weapons and action", "a calm movie poster without action"),
    "minimalist": ("a minimalist movie poster with lots of empty space", "a busy, cluttered movie poster"),
    "romance_couple": ("a movie poster of a romantic couple", "a movie poster without a couple"),
    "text_heavy": ("a movie poster covered in large text and quotes", "a movie poster with very little text"),
}
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    txt = [p for pair in PROMPTS.values() for p in pair]
    te = model.get_text_features(**proc(text=txt, return_tensors="pt", padding=True))
    te = te if torch.is_tensor(te) else te.pooler_output
    te = te / te.norm(dim=-1, keepdim=True)

rows, embs = [], []
keys = list(paths)
for i in range(0, len(keys), 32):
    batch = keys[i:i + 32]
    imgs = [Image.open(paths[k]).convert("RGB") for k in batch]
    with torch.no_grad():
        ie = model.get_image_features(**proc(images=imgs, return_tensors="pt"))
        ie = ie if torch.is_tensor(ie) else ie.pooler_output
        ie = ie / ie.norm(dim=-1, keepdim=True)
        logits = 100 * ie @ te.T
    for j, k in enumerate(batch):
        row = {"id": k, **colour_feats(imgs[j])}
        for n, name in enumerate(PROMPTS):
            pair = logits[j, 2 * n:2 * n + 2].softmax(-1)
            row[f"clip_{name}"] = pair[0].item()
        rows.append(row)
    embs.append(ie.numpy())
    if i % 640 == 0:
        print(i, flush=True)
pf = pd.DataFrame(rows)
pf.to_parquet("data/processed/poster_features.parquet", index=False)
np.save("data/processed/poster_clip_emb.npy", np.vstack(embs))
pd.Series(keys).to_csv("data/processed/poster_clip_ids.csv", index=False, header=["id"])
print(pf.describe().T)
