from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

#!/usr/bin/env python
# coding: utf-8

# In[2]:


from pathlib import Path

# ── USER CONFIG — edit these two lines only ──────────────────
EXTRACT_DIR = (
    Path.home() / "Downloads"
)  # 7z extracts here → creates "Fabric Image" subfolder
DATA_DIR = EXTRACT_DIR / "Fabric Image"  # where the images actually live
ZIP_FILE = EXTRACT_DIR / "Copy of Fabric Image.7z"
MAX_IMAGES = 10  # set to e.g. 50 to test on a small subset; None = all
# ─────────────────────────────────────────────────────────────

print(f"ZIP_FILE:  {ZIP_FILE}")
print(f"DATA_DIR:  {DATA_DIR}")
print(f"Exists:    {DATA_DIR.exists()}")


#

# In[3]:


import sys

_ipy = globals().get("get_ipython") and get_ipython()
if _ipy:
    _ipy.system(f"{sys.executable} -m pip install numpy pandas pillow")
else:
    import subprocess as _sp

    _sp.run(
        [sys.executable, "-m", "pip", "install", "numpy", "pandas", "pillow"],
        check=True,
    )


# In[4]:


import os
import subprocess
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff"}
actual_image_directory = EXTRACT_DIR / "Fabric Image"


def _images_already_extracted():
    if not actual_image_directory.exists():
        return False
    imgs = [
        f
        for f in actual_image_directory.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return len(imgs) > 0


if _images_already_extracted():
    count = len(
        [
            f
            for f in actual_image_directory.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )
    print(f"Already extracted — skipping. ({count} images in {actual_image_directory})")
else:
    if not ZIP_FILE.exists():
        raise FileNotFoundError(
            f"Archive not found: {ZIP_FILE}\n"
            "Place 'Copy of Fabric Image.7z' in your Downloads folder, then re-run."
        )

    # macOS: install 7zip with  brew install p7zip  (run once in Terminal)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            ["7z", "x", str(ZIP_FILE), f"-o{EXTRACT_DIR}"],
            check=True,
            capture_output=True,
            text=True,
        )
        print(result.stdout)
        print(f"Successfully extracted to {actual_image_directory}")
    except FileNotFoundError:
        raise RuntimeError("7z command not found. Install it with:  brew install p7zip")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Extraction failed:\n{e.stderr}")

# Compute median image dimensions
image_files = [
    f for f in actual_image_directory.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
]
print(f"\n{len(image_files)} images found in {actual_image_directory}")

dimensions = []
for img_path in image_files:
    try:
        with Image.open(img_path) as img:
            dimensions.append(img.size)
    except Exception as e:
        print(f"Could not open {img_path.name}: {e}")

if dimensions:
    widths = [d[0] for d in dimensions]
    heights = [d[1] for d in dimensions]
    print(f"Median width:  {np.median(widths):.0f} px")
    print(f"Median height: {np.median(heights):.0f} px")


# In[5]:


import os, time, glob, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
import gc

try:
    import psutil as _psutil

    def _mem_mb():
        return _psutil.Process().memory_info().rss / 1024**2

    def log_mem(label=""):
        print(f"[MEM] {label:40s}  RAM={_mem_mb():.0f} MB", flush=True)

except ImportError:

    def log_mem(label=""):
        pass


# DATA_DIR and EXTRACT_DIR come from Cell 0
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
RUN_DINOV3 = True  # set False to skip the gated DINOv3 download

print(f"Device: {DEVICE}  |  dtype: {DTYPE}")

if not DATA_DIR.exists():
    print(f"\nWARNING: DATA_DIR does not exist: {DATA_DIR}")
    print("Run Cell 2 first to extract the archive.")
else:
    paths = sorted(
        p
        for p in DATA_DIR.rglob("*")
        if p.suffix.lower()
        in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
    )
    if MAX_IMAGES is not None:
        paths = paths[:MAX_IMAGES]
        print(f"MAX_IMAGES={MAX_IMAGES}: using first {len(paths)} images")

    def category_of(p):
        rel = p.relative_to(DATA_DIR).parts
        return rel[0] if len(rel) > 1 else "(root)"

    print(f"{len(paths)} images, device={DEVICE}")
    print(pd.Series([category_of(p) for p in paths]).value_counts())


# In[6]:


from rapidocr_onnxruntime import RapidOCR
import matplotlib

_IN_JUPYTER = bool(globals().get("get_ipython") and get_ipython())
if not _IN_JUPYTER:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

_plot_dir = Path("debug_plots")
_plot_counter = [0]


def _plt_show():
    if matplotlib.get_backend().lower() == "agg":
        _plot_dir.mkdir(exist_ok=True)
        _plot_counter[0] += 1
        fname = _plot_dir / f"plot_{_plot_counter[0]:03d}.png"
        plt.savefig(fname, dpi=80, bbox_inches="tight")
        print(f"  [plot saved → {fname}]", flush=True)
        plt.close("all")
    else:
        plt.show()


ocr = RapidOCR()
MAX_OCR_SIDE = 1600


def _shrink(img, max_side=MAX_OCR_SIDE):
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


def ocr_image(path):
    """Returns (full_text, boxes in ORIGINAL coords, mean_conf). boxes: (x0,y0,x1,y1)."""
    img = Image.open(path).convert("RGB")
    W, H = img.size
    small = _shrink(img)
    sw, sh = small.size
    sx, sy = W / sw, H / sh
    res, _ = ocr(np.asarray(small))
    if not res:
        return "", [], 0.0
    texts, boxes, confs = [], [], []
    for box, text, score in res:
        xs = [pt[0] * sx for pt in box]
        ys = [pt[1] * sy for pt in box]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
        texts.append(text)
        confs.append(float(score))
    return "\n".join(texts), boxes, (sum(confs) / len(confs) if confs else 0.0)


def tag_bbox(boxes, pad=0.04, W=None, H=None):
    """Union of all text boxes + padding = the label region."""
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    if W and H:
        px, py = pad * W, pad * H
        x0, y0 = max(0, x0 - px), max(0, y0 - py)
        x1, y1 = min(W, x1 + px), min(H, y1 + py)
    return (x0, y0, x1, y1)


def fabric_crop(path, mask=True):
    img = Image.open(path).convert("RGB")
    if not mask:
        return img
    _, boxes, _ = ocr_image(path)
    bb = tag_bbox(boxes, W=img.width, H=img.height)
    if bb:
        ImageDraw.Draw(img).rectangle(bb, fill=(128, 128, 128))  # neutral grey
    return img


for p in paths[:3]:
    txt, boxes, conf = ocr_image(p)
    im = Image.open(p).convert("RGB")
    bb = tag_bbox(boxes, W=im.width, H=im.height)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(im)
    ax[0].set_title(f"{p.name}\nconf={conf:.2f}")
    if bb:
        ax[0].add_patch(
            plt.Rectangle(
                (bb[0], bb[1]),
                bb[2] - bb[0],
                bb[3] - bb[1],
                fill=False,
                color="red",
                lw=2,
            )
        )
    ax[1].imshow(fabric_crop(p, mask=True))
    ax[1].set_title("masked")
    for a in ax:
        a.axis("off")
    _plt_show()
    print(repr(txt[:200]))


# In[7]:


import cv2, re


def _run_ocr(np_img):
    res, _ = ocr(np_img, **_OCR_KW)
    return res or []


def _score(res):
    if not res:
        return 0.0
    chars = sum(len(t) for _, t, _ in res)
    conf = np.mean([float(s) for *_, s in res])
    return chars * conf


def _probe_kwargs():
    tiny = np.zeros((32, 64, 3), dtype=np.uint8)
    for kw in (
        {
            "use_det": True,
            "use_cls": True,
            "use_rec": True,
            "box_thresh": 0.3,
            "unclip_ratio": 2.0,
            "text_score": 0.3,
        },
        {"use_det": True, "use_cls": True, "use_rec": True},
        {},
    ):
        try:
            ocr(tiny, **kw)
            return kw
        except TypeError:
            continue
    return {}


_OCR_KW = _probe_kwargs()
print("OCR kwargs:", _OCR_KW)


def _enhance(arr):
    """Boost faint black-on-white text: CLAHE + unsharp mask."""
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(g)
    blur = cv2.GaussianBlur(g, (0, 0), 1.2)
    g = cv2.addWeighted(g, 1.6, blur, -0.6, 0)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def _dedup_lines(regions):
    seen, out = set(), []
    for _, t, s in regions:
        key = re.sub(r"\s+", "", str(t).upper())
        if key and key not in seen:
            seen.add(key)
            out.append((str(t), float(s)))
    return out


LOCATE_SIDE = 2200  # detect thin lines at higher res → complete label bbox
MAX_REC_SIDE = 1700
EARLY_ACCEPT = 25


def _locate_bbox(img):
    W, H = img.size
    s = min(1.0, LOCATE_SIDE / max(W, H))
    small = img if s == 1.0 else img.resize((int(W * s), int(H * s)), Image.LANCZOS)
    res = _run_ocr(np.asarray(small))
    if not res:
        return None
    inv = 1.0 / s
    x0 = min(min(p[0] for p in b) for b, _, _ in res) * inv
    y0 = min(min(p[1] for p in b) for b, _, _ in res) * inv
    x1 = max(max(p[0] for p in b) for b, _, _ in res) * inv
    y1 = max(max(p[1] for p in b) for b, _, _ in res) * inv
    return (x0, y0, x1, y1)


def ocr_label(path, pad=0.12, debug=False):
    img = Image.open(path).convert("RGB")
    W, H = img.size
    bb = _locate_bbox(img)
    if bb:
        x0, y0, x1, y1 = bb
        pw, ph = pad * (x1 - x0), pad * (y1 - y0)
        crop = img.crop(
            (
                max(0, int(x0 - pw)),
                max(0, int(y0 - ph)),
                min(W, int(x1 + pw)),
                min(H, int(y1 + ph)),
            )
        )
    else:
        crop = img
    if max(crop.size) > MAX_REC_SIDE:
        s = MAX_REC_SIDE / max(crop.size)
        crop = crop.resize((int(crop.width * s), int(crop.height * s)), Image.LANCZOS)
    raw = np.asarray(crop)

    r0 = _run_ocr(raw)
    best, best_rot = _score(r0), 0  # pick rotation (early-exit)
    if best < EARLY_ACCEPT:
        for rot in (1, 2, 3):
            sc = _score(_run_ocr(np.ascontiguousarray(np.rot90(raw, k=rot))))
            if sc > best:
                best, best_rot = sc, rot
    raw_r = raw if best_rot == 0 else np.ascontiguousarray(np.rot90(raw, k=best_rot))
    raw_regions = r0 if best_rot == 0 else _run_ocr(raw_r)
    regions = (raw_regions or []) + (
        _run_ocr(_enhance(raw_r)) or []
    )  # union raw + enhanced
    lines = _dedup_lines(regions)
    text = "\n".join(t for t, _ in lines)
    conf = float(np.mean([s for _, s in lines])) if lines else 0.0
    if debug:
        plt.figure(figsize=(4, 4))
        plt.imshow(raw_r)
        plt.axis("off")
        plt.title(f"rot={best_rot*90}")
        _plt_show()
        print(text)
    return text, best_rot * 90, conf


# inspect a couple to confirm both supplier AND composition now appear
for p in paths[:2]:
    ocr_label(p, debug=True)


# In[8]:


def _binarize(arr):
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    g = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def _tiles(arr, n=2, overlap=0.15):
    H, W = arr.shape[:2]
    th, tw = H // n, W // n
    oh, ow = int(th * overlap), int(tw * overlap)
    for i in range(n):
        for j in range(n):
            yield arr[
                max(0, i * th - oh) : min(H, (i + 1) * th + oh),
                max(0, j * tw - ow) : min(W, (j + 1) * tw + ow),
            ]


def ocr_hard(path):
    """Heavy recall pass: full image + binarized + 2x2 full-res tiles. Use only on blanks."""
    img = np.asarray(Image.open(path).convert("RGB"))
    regions = _run_ocr(img) + _run_ocr(_binarize(img))
    for t in _tiles(img, n=2):
        regions += _run_ocr(t) + _run_ocr(_binarize(t))
    return "\n".join(t for t, _ in _dedup_lines(regions))


print("recall booster (ocr_hard) ready")


# In[9]:


from transformers import AutoModel, AutoImageProcessor


class HFEmbedder:
    def __init__(self, model_id, version, image_size=None):
        self.model_id, self.model_version = model_id, version
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        if image_size:
            try:
                self.proc.size = {"shortest_edge": image_size}
            except Exception:
                pass
        self.model = AutoModel.from_pretrained(model_id, dtype=DTYPE).to(DEVICE).eval()

    @property
    def vector_dim(self):
        return self.model.config.hidden_size

    @torch.inference_mode()
    def embed_pil(self, imgs):
        x = self.proc(images=imgs, return_tensors="pt")
        x = {
            k: (v.to(DEVICE, DTYPE) if v.is_floating_point() else v.to(DEVICE))
            for k, v in x.items()
        }
        out = self.model(**x)
        feats = out.last_hidden_state[:, 0, :]
        feats = feats / feats.norm(dim=-1, keepdim=True)
        feats_cpu = feats.float().cpu()
        if DEVICE == "mps":
            torch.mps.synchronize()  # flush async MPS ops before handing off to numpy
        return feats_cpu.numpy()


embedders = {}
try:
    log_mem("before DINOv2 load")
    embedders["dinov2-base"] = HFEmbedder("facebook/dinov2-base", "dinov2-base-v1")
    log_mem("after DINOv2 load")
except Exception as _e:
    print(f"DINOv2 load failed: {_e}")
if RUN_DINOV3:
    try:
        embedders["dinov3-vitb16"] = HFEmbedder(
            "facebook/dinov3-vitb16-pretrain-lvd1689m", "dinov3-vitb16-v1"
        )
    except Exception as e:
        print("DINOv3 load failed (license/login?). Skipping:", e)
for k, v in embedders.items():
    print(k, "dim=", v.vector_dim)


# In[ ]:


import faiss
faiss.omp_set_num_threads(1)  # prevent conflict with torch's OpenMP on macOS


def build_index(embedder, ids, pil_images, batch=16):
    idx = faiss.IndexIDMap2(faiss.IndexFlatIP(embedder.vector_dim))
    for i in range(0, len(pil_images), batch):
        vecs = embedder.embed_pil(pil_images[i : i + batch]).astype("float32")
        faiss.normalize_L2(vecs)
        idx.add_with_ids(vecs, np.array(ids[i : i + batch], dtype="int64"))
    return idx


ids = list(range(len(paths)))
id2path = {i: p for i, p in enumerate(paths)}
cats = {i: category_of(p) for i, p in enumerate(paths)}


# In[ ]:


import json
from pathlib import Path

# --- 1. Disk-Based Persistent Cache ---
CACHE_FILE = Path("ocr_cache.json")
# Load cache safely
_ocr_cache = {}
if CACHE_FILE.exists():
    with open(CACHE_FILE, "r") as f:
        _ocr_cache = json.load(f)


_ocr_cache_dirty = 0


def _flush_ocr_cache():
    with open(CACHE_FILE, "w") as f:
        json.dump(_ocr_cache, f)


def get_cached_ocr(p, flush_every=50):
    global _ocr_cache_dirty
    path_key = str(p)
    if path_key not in _ocr_cache:
        text, boxes, conf = ocr_image(p)
        _ocr_cache[path_key] = {"text": text, "boxes": boxes, "conf": conf}
        _ocr_cache_dirty += 1
        if _ocr_cache_dirty % flush_every == 0:
            _flush_ocr_cache()
    return _ocr_cache[path_key]


# --- 2. Memory-Efficient Variant Generator ---
# Instead of storing all images in RAM (variants = {}),
# we process them in batches within the evaluate function.
def get_variant_pil(p, mask=True):
    img = Image.open(p).convert("RGB")
    if mask:
        data = get_cached_ocr(p)
        bb = tag_bbox(data["boxes"], W=img.width, H=img.height)
        if bb:
            ImageDraw.Draw(img).rectangle(bb, fill=(128, 128, 128))
    img.thumbnail((768, 768), Image.LANCZOS)
    return img


# --- 3. Refactored Evaluation (Low RAM) ---
def evaluate(embedder, mask, k=5):
    V = []
    # Process images in chunks so we never hold all of them in RAM at once
    for i in range(0, len(paths), 16):
        batch_imgs = [get_variant_pil(p, mask) for p in paths[i : i + 16]]
        batch_vecs = embedder.embed_pil(batch_imgs)
        V.append(batch_vecs)
        del batch_imgs
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        elif DEVICE == "cuda":
            torch.cuda.empty_cache()
        log_mem(f"embed {min(i+16, len(paths))}/{len(paths)}")

    V = np.concatenate(V).astype("float32")
    faiss.normalize_L2(V)

    idx = faiss.IndexIDMap2(faiss.IndexFlatIP(V.shape[1]))
    idx.add_with_ids(V, np.array(ids, dtype="int64"))

    D, I = idx.search(V, k + 1)
    rows = []
    for qi in ids:
        hits = [(int(j), float(d)) for j, d in zip(I[qi], D[qi]) if int(j) != qi][:k]
        same = np.mean([cats[j] == cats[qi] for j, _ in hits]) if hits else 0.0
        rows.append(
            {
                "query_id": qi,
                "top1_id": hits[0][0] if hits else None,
                "top1_score": hits[0][1] if hits else None,
                "same_cat@5": same,
                "hits": hits,
            }
        )
    df = pd.DataFrame(rows)
    print(
        f"  mean top1={df.top1_score.mean():.3f}  same_cat@5={df['same_cat@5'].mean():.3f}",
        flush=True,
    )
    return df, idx


# --- 4. Main Execution Loop ---
if "results" not in globals() or not results:
    results = {}
    for name, emb in embedders.items():
        for mask in (False, True):
            key = f"{name} | mask={mask}"
            print(f"\n--- Running: {key} ---", flush=True)
            results[key] = evaluate(emb, mask)
else:
    print(f"Results already computed: {list(results.keys())}")


# In[ ]:


def show_topk(key, n_queries=8, k=5):
    df, idx = results[key]
    sample = df.sample(min(n_queries, len(df)), random_state=0)
    for _, r in sample.iterrows():
        hits = r["hits"][:k]
        query_name = id2path[r.query_id].name
        top_match_name = id2path[hits[0][0]].name if hits else "N/A"

        print(f"Query: {query_name}")
        print(f"Top Match: {top_match_name}")

        fig, ax = plt.subplots(1, k + 1, figsize=(2.2 * (k + 1), 2.4))
        ax[0].imshow(Image.open(id2path[r.query_id]).convert("RGB"))
        ax[0].set_title("query", fontsize=9)
        ax[0].axis("off")
        for c, (j, d) in enumerate(hits):
            ax[c + 1].imshow(Image.open(id2path[j]).convert("RGB"))
            ax[c + 1].set_title(f"{d:.2f}\n{cats[j]}", fontsize=8)
            ax[c + 1].axis("off")
        plt.suptitle(f"{key}  (query cat={cats[r.query_id]})", fontsize=9)
        _plt_show()


show_topk(list(results.keys())[-1])  # change key to compare configs


# In[ ]:


import re
import logging
from dataclasses import dataclass, field
from typing import Final, Literal

logger = logging.getLogger(__name__)

TIER_1_THRESHOLD: Final[float] = 0.90
TIER_2_THRESHOLD: Final[float] = 0.65
COMPOSITION_SUM_TOLERANCE: Final[float] = 2.0

Tier = Literal[1, 2, 3]


@dataclass(frozen=True)
class FieldResult:
    value: str | float | None
    confidence: float
    tier: Tier
    raw_fragment: str


@dataclass(frozen=True)
class CompositionComponent:
    material: str
    material_raw: str
    percentage: float
    tier: Tier


@dataclass(frozen=True)
class CompositionResult:
    components: list[CompositionComponent]
    confidence: float
    tier: Tier
    construction_descriptor: str | None
    percentage_sum: float
    sum_ok: bool


@dataclass(frozen=True)
class ParsedLabel:
    supplier: FieldResult
    item_no: FieldResult
    order_no: FieldResult
    fabric_type: FieldResult
    construction: FieldResult
    composition: CompositionResult
    width_min: FieldResult
    width_max: FieldResult
    width_unit: FieldResult
    weight_gsm: FieldResult
    weight_gyd: FieldResult
    tolerance_pct: FieldResult
    needs_review: bool
    no_label_detected: bool

    @property
    def any_tier_2_or_3(self) -> bool:
        scalar_fields = [
            self.supplier,
            self.item_no,
            self.order_no,
            self.fabric_type,
            self.construction,
            self.width_min,
            self.width_max,
            self.width_unit,
            self.weight_gsm,
            self.weight_gyd,
            self.tolerance_pct,
        ]
        return any(f.tier >= 2 for f in scalar_fields) or self.composition.tier >= 2


def assign_tier(confidence: float) -> Tier:
    if confidence >= TIER_1_THRESHOLD:
        return 1
    if confidence >= TIER_2_THRESHOLD:
        return 2
    return 3


def make_field(value, confidence, raw_fragment="") -> FieldResult:
    return FieldResult(
        value=value,
        confidence=confidence,
        tier=assign_tier(confidence),
        raw_fragment=raw_fragment,
    )


def empty_field() -> FieldResult:
    return FieldResult(value=None, confidence=0.0, tier=3, raw_fragment="")


_BUILTIN_ALIASES: Final[dict[str, str]] = {
    "POLYSTEER": "POLYESTER",
    "POLYSTER": "POLYESTER",
    "POIYESTER": "POLYESTER",
    "POLY": "POLYESTER",
    "PES": "POLYESTER",
    "PET": "POLYESTER",
    "SPUNPOLYSTER": "SPUNPOLYESTER",
    "SPUNPOLY": "SPUNPOLYESTER",
    "RYON": "RAYON",
    "RY": "RAYON",
    "VISCOSE": "RAYON",
    "SP": "SPANDEX",
    "EA": "SPANDEX",
    "ELASTANE": "SPANDEX",
    "LYCRA": "SPANDEX",
    "WL": "WOOL",
    "WO": "WOOL",
    "CT": "COTTON",
    "CTN": "COTTON",
    "CO": "COTTON",
    "NY": "NYLON",
    "PA": "NYLON",
    "ACRY": "ACRYLIC",
    "AC": "ACRYLIC",
    "PAN": "ACRYLIC",
    "LI": "LINEN",
    "FLAX": "LINEN",
    "LX": "LUREX",
    "METALLIC": "LUREX",
}
_runtime_aliases: dict[str, str] = {}


def load_runtime_aliases(aliases: dict[str, str]) -> None:
    _runtime_aliases.clear()
    _runtime_aliases.update(_BUILTIN_ALIASES)
    _runtime_aliases.update({k.upper(): v.upper() for k, v in aliases.items()})


def normalise_material(raw: str) -> str:
    upper = raw.strip().upper()
    return _runtime_aliases.get(upper, _BUILTIN_ALIASES.get(upper, upper))


KNOWN_FABRIC_TYPES: Final[frozenset[str]] = frozenset(
    {
        "TWEED",
        "JERSEY",
        "DENIM",
        "CHIFFON",
        "SATIN",
        "VELVET",
        "LACE",
        "KNIT",
        "WOVEN",
        "FLEECE",
        "BROCADE",
        "CREPE",
        "ORGANZA",
        "TAFFETA",
        "GEORGETTE",
        "POPLIN",
        "CANVAS",
        "CORDUROY",
        "MUSLIN",
        "VOILE",
        "LAWN",
        "FLANNEL",
        "MESH",
        "INTERLOCK",
        "PIQUE",
        "PONTE",
        "SCUBA",
        "TERRY",
        "VELOUR",
    }
)
_runtime_fabric_types: set[str] = set(KNOWN_FABRIC_TYPES)


def load_runtime_fabric_types(types: set[str]) -> None:
    _runtime_fabric_types.clear()
    _runtime_fabric_types.update(KNOWN_FABRIC_TYPES)
    _runtime_fabric_types.update({t.upper() for t in types})


_COMPANY_INDICATORS: Final[re.Pattern[str]] = re.compile(
    r"\b(CO\.?\s*LTD|INC\.?|CORP\.?|TEXTILES?|FABRICS?|GROUP|MFG|INDUSTRY|INDUSTRIES|TRADING)\b",
    re.IGNORECASE,
)

_ALL_CAPS_LINE: Final[re.Pattern[str]] = re.compile(
    r"^([A-Z][A-Z\s\.\,\&\-]{3,60})$", re.MULTILINE
)


def extract_supplier(text: str) -> FieldResult:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines:
        if _COMPANY_INDICATORS.search(line) and line.isupper():
            return make_field(line.strip(), confidence=0.93, raw_fragment=line)
    for match in _ALL_CAPS_LINE.finditer(text):
        candidate = match.group(1).strip()
        if len(candidate.split()) >= 2:
            return make_field(candidate, confidence=0.70, raw_fragment=candidate)
    return empty_field()


_ITEM_NO_PREFIXES: Final[str] = (
    r"(?:ITEM\s*(?:NO\.?|NUMBER|#)|STYLE\s*(?:NO\.?)?|ART\.?\s*(?:NO\.?)?|"
    r"REF\.?\s*(?:NO\.?)?|CODE\s*(?:NO\.?)?|NO\.)"
)
_ORDER_NO_PREFIXES: Final[str] = (
    r"(?:ORDER\s*(?:NO\.?|NUMBER|#)?|ORD\.?\s*(?:NO\.?)?|P/?O\.?\s*(?:NO\.?)?|PURCHASE\s*ORDER)"
)
_REF_VALUE: Final[str] = r"[ \t]*[:\-#]?[ \t]*([A-Z0-9][^\n]{0,49})"
_ITEM_NO_RE: Final[re.Pattern[str]] = re.compile(
    _ITEM_NO_PREFIXES + _REF_VALUE, re.IGNORECASE
)
_ORDER_NO_RE: Final[re.Pattern[str]] = re.compile(
    _ORDER_NO_PREFIXES + _REF_VALUE, re.IGNORECASE
)
_COLUMN_SPLIT: Final[re.Pattern[str]] = re.compile(r"\s{3,}")


def _extract_reference(pattern: re.Pattern[str], text: str) -> FieldResult:
    match = pattern.search(text)
    if not match:
        return empty_field()
    raw_value = match.group(1).strip()
    parts = _COLUMN_SPLIT.split(raw_value)
    if len(parts) == 1:
        token_match = re.match(
            r"([A-Z0-9][\w\-]{0,24})", raw_value.strip(), re.IGNORECASE
        )
        clean = token_match.group(1).rstrip(".,") if token_match else raw_value.strip()
        return make_field(clean, confidence=0.92, raw_fragment=raw_value)
    token_match = re.match(r"([A-Z0-9][\w\-]{0,24})", parts[0].strip(), re.IGNORECASE)
    clean = token_match.group(1).rstrip(".,") if token_match else parts[0].strip()
    return make_field(clean, confidence=0.72, raw_fragment=raw_value)


def extract_item_no(text: str) -> tuple[FieldResult, list[str]]:
    match = _ITEM_NO_RE.search(text)
    if not match:
        return empty_field(), []
    raw_value = match.group(1).strip()
    parts = _COLUMN_SPLIT.split(raw_value)
    token_match = re.match(r"([A-Z0-9][\w\-]{0,24})", parts[0].strip(), re.IGNORECASE)
    primary = token_match.group(1).rstrip(".,") if token_match else parts[0].strip()
    confidence = 0.92 if len(parts) == 1 else 0.72
    return make_field(primary, confidence, raw_fragment=raw_value), parts[1:]


def extract_order_no(text: str) -> FieldResult:
    return _extract_reference(_ORDER_NO_RE, text)


_COMP_FORMAT_A: Final[re.Pattern[str]] = re.compile(
    r"(\d+(?:/\d+)+)\s*([A-Z\s]+(?:/[A-Z\s]+)+)", re.IGNORECASE
)
_COMP_FORMAT_B: Final[re.Pattern[str]] = re.compile(
    r"(\d{1,3}(?:\.\d+)?)%\s*([A-Z]{2,}(?:\s+[A-Z]{2,})?)", re.IGNORECASE
)
_COMP_FORMAT_C: Final[re.Pattern[str]] = re.compile(
    r"([A-Z]{2,})\s*(\d{1,3}(?:\.\d+)?)%", re.IGNORECASE
)


def _components_from_format_a(pct_str, mat_str):
    pcts = [float(p) for p in pct_str.split("/")]
    mats = [m.strip().upper() for m in mat_str.split("/")]
    if len(pcts) != len(mats):
        return None
    return [
        CompositionComponent(
            material=normalise_material(m), material_raw=m, percentage=p, tier=1
        )
        for p, m in zip(pcts, mats)
    ]


def _check_sum(components):
    total = sum(c.percentage for c in components)
    return total, abs(total - 100.0) <= COMPOSITION_SUM_TOLERANCE


def _apply_sum_tier(components, sum_ok):
    if sum_ok:
        return components
    return [
        CompositionComponent(
            material=c.material,
            material_raw=c.material_raw,
            percentage=c.percentage,
            tier=2,
        )
        for c in components
    ]


def extract_composition(text: str) -> CompositionResult:
    candidates: list[CompositionResult] = []
    for match in _COMP_FORMAT_A.finditer(text):
        components = _components_from_format_a(match.group(1), match.group(2))
        if components is None:
            continue
        total, sum_ok = _check_sum(components)
        components = _apply_sum_tier(components, sum_ok)
        candidates.append(
            CompositionResult(
                components=components,
                confidence=0.90 if sum_ok else 0.55,
                tier=1 if sum_ok else 2,
                construction_descriptor=None,
                percentage_sum=total,
                sum_ok=sum_ok,
            )
        )
    for match in _COMP_FORMAT_B.finditer(text):
        pct = float(match.group(1))
        mat_words = match.group(2).strip().upper().split()
        if not mat_words:
            continue
        material_raw = mat_words[0]
        descriptor = " ".join(mat_words[1:]) if len(mat_words) > 1 else None
        sum_ok = abs(pct - 100.0) <= COMPOSITION_SUM_TOLERANCE
        tier = 1 if sum_ok else 2
        component = CompositionComponent(
            material=normalise_material(material_raw),
            material_raw=material_raw,
            percentage=pct,
            tier=tier,
        )
        candidates.append(
            CompositionResult(
                components=[component],
                confidence=0.85 if sum_ok else 0.60,
                tier=tier,
                construction_descriptor=descriptor,
                percentage_sum=pct,
                sum_ok=sum_ok,
            )
        )
    matches_c = _COMP_FORMAT_C.findall(text)
    if len(matches_c) >= 2:
        components_c = [
            CompositionComponent(
                material=normalise_material(mat),
                material_raw=mat.upper(),
                percentage=float(pct),
                tier=1,
            )
            for mat, pct in matches_c
        ]
        total, sum_ok = _check_sum(components_c)
        components_c = _apply_sum_tier(components_c, sum_ok)
        candidates.append(
            CompositionResult(
                components=components_c,
                confidence=0.88 if sum_ok else 0.55,
                tier=1 if sum_ok else 2,
                construction_descriptor=None,
                percentage_sum=total,
                sum_ok=sum_ok,
            )
        )
    if not candidates:
        return CompositionResult(
            components=[],
            confidence=0.0,
            tier=3,
            construction_descriptor=None,
            percentage_sum=0.0,
            sum_ok=False,
        )
    return max(candidates, key=lambda r: r.confidence)


def extract_fabric_type(text: str) -> FieldResult:
    upper = text.upper()
    for line in upper.splitlines():
        stripped = line.strip()
        for fabric in _runtime_fabric_types:
            if stripped.endswith(fabric):
                return make_field(fabric, confidence=0.91, raw_fragment=stripped)
    for fabric in _runtime_fabric_types:
        if fabric in upper:
            return make_field(fabric, confidence=0.72, raw_fragment=fabric)
    return empty_field()


_WIDTH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:WIDTH(?:/HEIGHT)?|W/H|W\.?|WIDE)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:[/\-]\s*(\d+(?:\.\d+)?))?\s*(CM|IN(?:CH(?:ES)?)?|\")?",
    re.IGNORECASE,
)
_BARE_WIDTH_RE: Final[re.Pattern[str]] = re.compile(
    r"(\d{2,3})\s*/\s*(\d{2,3})\s*(\"|\bIN\b|\bCM\b)?", re.IGNORECASE
)


def extract_width(text: str):
    match = _WIDTH_RE.search(text)
    if match:
        min_val = float(match.group(1))
        max_val = float(match.group(2)) if match.group(2) else min_val
        unit = _normalise_unit(match.group(3) or "")
        confidence = 0.91 if match.group(2) else 0.88
        return (
            make_field(min_val, confidence, raw_fragment=match.group(0)),
            make_field(max_val, confidence, raw_fragment=match.group(0)),
            make_field(
                unit or None, 0.85 if unit else 0.40, raw_fragment=match.group(3) or ""
            ),
        )
    match2 = _BARE_WIDTH_RE.search(text)
    if match2:
        min_val = float(match2.group(1))
        max_val = float(match2.group(2))
        unit = _normalise_unit(match2.group(3) or "")
        return (
            make_field(min_val, 0.78, raw_fragment=match2.group(0)),
            make_field(max_val, 0.78, raw_fragment=match2.group(0)),
            make_field(
                unit or None, 0.80 if unit else 0.30, raw_fragment=match2.group(3) or ""
            ),
        )
    return empty_field(), empty_field(), empty_field()


def _normalise_unit(raw: str) -> str:
    u = raw.strip().upper().rstrip(".")
    if u in ('"', "INCH", "INCHES", "IN"):
        return "IN"
    if u == "CM":
        return "CM"
    return ""


_GSM_RE: Final[re.Pattern[str]] = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:G/M2|G/M²|GSM|GR/M2|G/SQM)", re.IGNORECASE
)
_GSM_PAREN_RE: Final[re.Pattern[str]] = re.compile(
    r"\(\s*(\d+(?:\.\d+)?)\s*GSM\s*\)", re.IGNORECASE
)
_GYD_RE: Final[re.Pattern[str]] = re.compile(r"(\d+(?:\.\d+)?)\s*G/YD", re.IGNORECASE)
_TOLERANCE_RE: Final[re.Pattern[str]] = re.compile(r"[+\-±]{1,2}\s*(\d+(?:\.\d+)?)\s*%")


def extract_weights(text: str):
    gsm_field = empty_field()
    match = _GSM_RE.search(text)
    if match:
        gsm_field = make_field(
            float(match.group(1)), confidence=0.95, raw_fragment=match.group(0)
        )
    else:
        match2 = _GSM_PAREN_RE.search(text)
        if match2:
            gsm_field = make_field(
                float(match2.group(1)), confidence=0.88, raw_fragment=match2.group(0)
            )
    gyd_field = empty_field()
    match3 = _GYD_RE.search(text)
    if match3:
        gyd_field = make_field(
            float(match3.group(1)), confidence=0.90, raw_fragment=match3.group(0)
        )
    tol_field = empty_field()
    match4 = _TOLERANCE_RE.search(text)
    if match4:
        tol_field = make_field(
            float(match4.group(1)), confidence=0.92, raw_fragment=match4.group(0)
        )
    return gsm_field, gyd_field, tol_field


_KNOWN_CONSTRUCTIONS: Final[frozenset[str]] = frozenset(
    {
        "TWO LAYER",
        "THREE LAYER",
        "DOUBLE LAYER",
        "SINGLE LAYER",
        "HONEYCOMB",
        "MESH",
        "KNIT",
        "WARP KNIT",
        "WEFT KNIT",
        "PLAIN WEAVE",
        "TWILL",
        "SATIN WEAVE",
    }
)
_CONSTRUCTION_CODE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:MESH|KNIT|WEAVE|KNT)\s*-?\s*([A-Z0-9]{2,8})", re.IGNORECASE
)


def extract_construction(text: str):
    upper = text.upper()
    found = [kw for kw in _KNOWN_CONSTRUCTIONS if kw in upper]
    if not found:
        return empty_field(), empty_field()
    const_value = " / ".join(found)
    const_field = make_field(const_value, confidence=0.82, raw_fragment=const_value)
    code_match = _CONSTRUCTION_CODE_RE.search(text)
    code_field = (
        make_field(
            code_match.group(1), confidence=0.78, raw_fragment=code_match.group(0)
        )
        if code_match
        else empty_field()
    )
    return const_field, code_field


NO_TEXT_MIN_CHARS: Final[int] = 5


def parse_label(ocr_text: str) -> ParsedLabel:
    text = ocr_text.strip()
    if len(text) < NO_TEXT_MIN_CHARS:
        return _empty_parsed_label(no_label_detected=True)
    supplier_field = extract_supplier(text)
    item_field, _ = extract_item_no(text)
    order_field = extract_order_no(text)
    fabric_field = extract_fabric_type(text)
    const_field, _ = extract_construction(text)
    composition = extract_composition(text)
    w_min, w_max, w_unit = extract_width(text)
    gsm, gyd, tol = extract_weights(text)
    parsed = ParsedLabel(
        supplier=supplier_field,
        item_no=item_field,
        order_no=order_field,
        fabric_type=fabric_field,
        construction=const_field,
        composition=composition,
        width_min=w_min,
        width_max=w_max,
        width_unit=w_unit,
        weight_gsm=gsm,
        weight_gyd=gyd,
        tolerance_pct=tol,
        needs_review=False,
        no_label_detected=False,
    )
    return ParsedLabel(
        supplier=parsed.supplier,
        item_no=parsed.item_no,
        order_no=parsed.order_no,
        fabric_type=parsed.fabric_type,
        construction=parsed.construction,
        composition=parsed.composition,
        width_min=parsed.width_min,
        width_max=parsed.width_max,
        width_unit=parsed.width_unit,
        weight_gsm=parsed.weight_gsm,
        weight_gyd=parsed.weight_gyd,
        tolerance_pct=parsed.tolerance_pct,
        needs_review=parsed.any_tier_2_or_3,
        no_label_detected=False,
    )


def _empty_parsed_label(no_label_detected: bool = False) -> ParsedLabel:
    empty_comp = CompositionResult(
        components=[],
        confidence=0.0,
        tier=3,
        construction_descriptor=None,
        percentage_sum=0.0,
        sum_ok=False,
    )
    return ParsedLabel(
        supplier=empty_field(),
        item_no=empty_field(),
        order_no=empty_field(),
        fabric_type=empty_field(),
        construction=empty_field(),
        composition=empty_comp,
        width_min=empty_field(),
        width_max=empty_field(),
        width_unit=empty_field(),
        weight_gsm=empty_field(),
        weight_gyd=empty_field(),
        tolerance_pct=empty_field(),
        needs_review=not no_label_detected,
        no_label_detected=no_label_detected,
    )


print("field_parser loaded (local)")


# In[ ]:


import difflib

_CANON = sorted(
    set(_BUILTIN_ALIASES.values())
    | {
        "POLYESTER",
        "COTTON",
        "NYLON",
        "RAYON",
        "SILK",
        "SPANDEX",
        "WOOL",
        "LINEN",
        "ACRYLIC",
        "LUREX",
    }
)
_LOOKUP = list(_CANON) + list(_BUILTIN_ALIASES.keys())


def _fuzzy_mat(raw):
    u = re.sub(r"[^A-Za-z]", "", raw).upper()
    if u in _BUILTIN_ALIASES:
        return _BUILTIN_ALIASES[u]
    if u in _CANON:
        return u
    m = difflib.get_close_matches(
        u, _LOOKUP, n=1, cutoff=0.78
    )  # OPOLYSETER -> POLYESTER
    return _BUILTIN_ALIASES.get(m[0], m[0]) if m else u


def _clean_comp(t):
    t = t.replace("²", "2").replace("^2", "2")
    t = re.sub(r"(?<=\d)[A-Za-z](?=\d)", "/", t)  # 54A34 -> 54/34  (separator misread)
    return t


_PCT_RUN = re.compile(r"(\d{1,3}(?:/\d{1,3})+)\s*([A-Za-z\s]+(?:/[A-Za-z\s]+)+)")


def tolerant_composition(text):
    """Returns (components, sum_ok, counts_ok). Keeps partial parses, flags them."""
    t = _clean_comp(text)
    best = None
    for m in _PCT_RUN.finditer(t):
        pcts = [int(x) for x in m.group(1).split("/")]
        mats = [_fuzzy_mat(x) for x in m.group(2).split("/")]
        n = min(len(pcts), len(mats))
        comps = list(zip([mm for mm in mats[:n]], pcts[:n]))
        total = sum(p for _, p in comps)
        cand = (comps, abs(total - 100) <= 2, len(pcts) == len(mats))
        score = (cand[2], cand[1], n)  # prefer matched-count, sum≈100, more parts
        if best is None or score > best[0]:
            best = (score, cand)
    return best[1] if best else ([], False, False)


def gsm_fallback(text):
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*g\s*/\s*m\s*\^?\s*[2²]", text, re.I
    )  # handles g/m^2
    return float(m.group(1)) if m else None


print("tolerant composition + gsm fallback ready")


# In[ ]:


from tqdm.auto import tqdm


def best_extract(text):
    a = parse_label(text)
    if a.composition.components:
        comps = [(c.material, c.percentage) for c in a.composition.components]
        return a, comps, a.composition.sum_ok, True
    comps, sum_ok, counts_ok = tolerant_composition(text)
    return a, comps, sum_ok, counts_ok


recs = []
for p in tqdm(paths, desc="OCR+parse"):
    txt, rot, conf = ocr_label(p)
    a, comps, sum_ok, counts_ok = best_extract(txt)
    used_hard = False
    if not comps or not txt.strip():  # only pay for ocr_hard when needed
        txt2 = ocr_hard(p)
        if len(txt2) > len(txt):
            a2, comps2, sum_ok2, counts_ok2 = best_extract(txt2)
            txt, a, comps, sum_ok, counts_ok = txt2, a2, comps2, sum_ok2, counts_ok2
            used_hard = True
    comp_str = "; ".join(f"{m} {pct:g}%" for m, pct in comps)
    gsm = a.weight_gsm.value if a.weight_gsm.value is not None else gsm_fallback(txt)
    recs.append(
        {
            "file": p.name,
            "raw_text": txt,
            "rot": rot,
            "ocr_conf": round(conf, 2),
            "hard": used_hard,
            "supplier": a.supplier.value,
            "fabric_type": a.fabric_type.value,
            "composition": comp_str,
            "comp_sum_ok": sum_ok,
            "comp_counts_ok": counts_ok,
            "gsm": gsm,
            "needs_review": (a.needs_review or not comps or not sum_ok),
        }
    )
    if len(recs) % 100 == 0 and len(recs) > 0:
        gc.collect()
        log_mem(f"OCR progress {len(recs)}/{len(paths)}")
_flush_ocr_cache()
fields_df = pd.DataFrame(recs)
fields_df


# In[ ]:


n = len(fields_df)
got = int((fields_df.composition.str.len() > 0).sum())
blank = int((fields_df.raw_text.str.strip().str.len() == 0).sum())
print(f"images:                {n}")
print(f"composition found:     {got}  ({got/n:.0%})")
print(f"recovered by ocr_hard: {int(fields_df.hard.sum())}")
print(f"no text at all:        {blank}  ({blank/n:.0%})   <- manual-entry queue")
print(f"needs_review:          {int(fields_df.needs_review.sum())}")
print("\n--- still missing composition ---")
fields_df.loc[
    fields_df.composition.str.len() == 0, ["file", "raw_text", "needs_review"]
]


# In[ ]:


import sqlite3

con = sqlite3.connect(":memory:")
con.execute(
    "CREATE VIRTUAL TABLE labels USING fts5(file, raw_text, tokenize='trigram')"
)
con.executemany(
    "INSERT INTO labels(file, raw_text) VALUES (?,?)",
    [(r.file, r.raw_text or "") for _, r in fields_df.iterrows()],
)
con.commit()


def text_search(q, limit=10):
    # trigram MATCH = substring + typo-tolerant; query must be >= 3 chars
    cur = con.execute(
        "SELECT file, snippet(labels,1,'[',']','…',10) AS match, bm25(labels) AS rank "
        "FROM labels WHERE labels MATCH ? ORDER BY rank LIMIT ?",
        (q, limit),
    )
    return pd.DataFrame(cur.fetchall(), columns=["file", "match", "rank"])


text_search("polyester")  # also surfaces POLYSETER / OPOLYSETER via shared trigrams


# In[ ]:


empty = fields_df[fields_df.composition.fillna("").str.len() == 0]
print(f"{len(empty)} / {len(fields_df)} images with empty composition\n")
path_by_name = {p.name: p for p in paths}
empty_texts = {}
for fn in empty.file:
    p = path_by_name[fn]
    txt, rot, conf = ocr_label(p)
    empty_texts[fn] = txt
    print(f"\n===== {fn}   (rot={rot}, conf={conf:.2f}) =====")
    print(txt if txt.strip() else "<no text detected>")


# In[ ]:


fields_df
