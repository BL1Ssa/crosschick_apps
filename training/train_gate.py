"""Tahap B — gerbang `is_chicken` ("daging ayam mentah atau bukan") di embedding model aplikasi (2 Des 2026).

    training/.venv/Scripts/python.exe training/train_gate.py            (+ --reuse-cache untuk lewati ekstraksi)

Tidak mengubah aplikasi maupun model kesegaran. Gerbang = regresi logistik di embedding 1.280-d backbone (lapisan
`features`), sehingga saat export (Tahap C) cukup 1 lapisan Dense tambahan dan output kesegaran tetap identik.

Data (semua sudah ada di dataset/, lihat CLAUDE.md §7.8):
  positif : 2.658 foto ayam (3 sumber India) — crop ROI daging (= mode `roi`) + K view augmentasi
            (crop acak di dalam ROI, flip, galat white balance/eksposur, JPEG ulang).
  negatif : dataset/manifest_negatives.csv (Open Images 21 kategori, LOCBEEF, latar India) — view dasar + 1 augmentasi
            (kategori permukaan: crop dalam 30–60% luas, meniru kamera yang diarahkan dekat ke meja).
  uji luar: 42 foto pasar (dataset/gambar_dari_wa) — potongan `galeri` (center-crop) & `kotak_live` (70%) = aplikasi.
Preprocessing = aplikasi: crop persegi → tf.image.resize bilinear antialias=False (C++ CropResizeRgb) → float 0..255.

Ambang: dipilih dari NEGATIF — skor out-of-fold (5 lipatan per group_id), kuantil berbobot-kategori 1 − FPR
(default FPR 1%). Bukti: CLAUDE.md §7.8 (ambang dari ayam India menolak ayam lokal).

Jenis fitur yang dibandingkan (FEATURE_SETS): A2 1.280-d (output backbone aplikasi), A2 960-d (lapisan `gap`,
sebelum conv head), ImageNet 1.280-d / 960-d (backbone timm asli; di aplikasi butuh backbone kedua).
Uji pertama 2 Des 2026 (A2 1.280-d saja): negatif lolos 0–3,5% tetapi ayam WA hanya lolos 50% → perbandingan ini.

Evaluasi per jenis fitur & per FPR (semua ditulis ke training/runs/<exp>/):
  1. MAIN: ambang, lolos 42 foto WA, negatif lolos per kategori (OOF = kategori dikenal).
  2. Kategori baru: leave-one-category-out (kategori disisihkan dari latih & penentuan ambang).
  3. Ayam sumber baru: fitur A2 dari model A2_market_lodo/<fold> (backbone tidak pernah melihat sumber uji).
     Fitur final TIDAK dipakai untuk ini karena backbone final dilatih dengan semua ayam.
  4. Ablation tanpa LOCBEEF. 5. Pembanding: aturan HSV (fraksi ≥ 0,40) & MSP head kesegaran.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import keras_backend

BACKEND = keras_backend.use("auto")
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402  (crop/resize identik aplikasi; CPU)
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import config  # noqa: E402
from data_manifest import WB_CCT, WB_RESIDUAL, WB_TINT, _wb_log_gain, load_records  # noqa: E402
from mobilenetv4 import build_freshness_model  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "training" / "runs"
FINAL_RUN = RUNS / "A2_market_final" / "final"
LODO_RUNS = {s: RUNS / "A2_market_lodo" / f"lodo_{s}" for s in ("MD_CBR_2026", "MD_CGB_2025", "MD_CQE_2023")}
SIZE = config.IMAGE_SIZE
LONG_SIDE = 1024            # = ImageUtils.loadBitmap
GUIDE_FRAC = 0.70           # = GuideGeometry (kotak panduan live)
SURFACE_CATS = {"table", "desk", "countertop", "cutting_board", "latar_india"}
HSV_MIN_FRACTION = 0.40     # aturan "bukan daging" aplikasi saat ini (calibration.json)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------------------------------------------
# Gambar
# ----------------------------------------------------------------------------------------------------------------
def decode_jpeg(path: str | Path) -> np.ndarray:
    return tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3, dct_method="INTEGER_ACCURATE").numpy()


def crop_resize(arr: np.ndarray, x0: int, y0: int, s: int) -> np.ndarray:
    c = tf.image.crop_to_bounding_box(tf.constant(arr), y0, x0, s, s)
    out = tf.image.resize(c, [SIZE, SIZE], method="bilinear", antialias=False).numpy()
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return 255.0 * np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def photometric(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Galat white balance (Planck, porsi residu AWB) + tint + eksposur, di ruang linear; lalu JPEG ulang."""
    cct = float(np.exp(rng.uniform(np.log(WB_CCT[0]), np.log(WB_CCT[1]))))
    gain = np.exp(_wb_log_gain(cct, rng.uniform(*WB_RESIDUAL), rng.uniform(-WB_TINT, WB_TINT)))
    gain = gain * float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))
    out = lin_to_srgb(srgb_to_lin(img.astype(np.float32)) * gain[None, None, :])
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.round(out), 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(50, 91)))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def rng_for(*parts: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1("|".join(parts).encode()).hexdigest()[:12], 16))


def meat_fraction(img: np.ndarray) -> float:
    """Sama dengan C++ image_ops.cpp: hue ≤ 50° atau ≥ 320°, S ≥ 0,14, V ≥ 0,10 (calibration.json)."""
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-8), 0)
    dd = np.maximum(d, 1e-8)
    h = np.where(mx == r, 60 * ((g - b) / dd), np.where(mx == g, 60 * ((b - r) / dd + 2), 60 * ((r - g) / dd + 4)))
    h = np.where(h < 0, h + 360, h)
    return float(((d > 0) & ((h <= 50) | (h >= 320)) & (s >= 0.14) & (mx >= 0.10)).mean())


# ----------------------------------------------------------------------------------------------------------------
# Daftar view
# ----------------------------------------------------------------------------------------------------------------
def build_views(ds: Path, k_pos_aug: int) -> list[dict]:
    views = []
    for r in load_records(ds):
        base = {"kind": "pos", "item": r["image_id"], "label": r["source_key"], "group": r["session_id"],
                "path": r["img_path"], "roi": r["roi"]}
        views.append({**base, "view": "base"})
        views += [{**base, "view": f"aug{k}"} for k in range(k_pos_aug)]
    for r in csv.DictReader(open(ds / "manifest_negatives.csv", encoding="utf-8")):
        if r["exclude"] != "0":
            continue
        base = {"kind": "neg", "item": r["neg_id"], "label": r["category"], "group": r["group_id"],
                "path": str(ds / r["path"]), "source": r["source_key"]}
        views.append({**base, "view": "base"})
        views.append({**base, "view": "aug0"})
    for p in sorted((ds / "gambar_dari_wa").glob("*.jpeg")):
        for v in ("galeri", "kotak_live"):
            views.append({"kind": "wa", "item": p.name, "label": "ayam_pasar_wa", "group": p.name,
                          "path": str(p), "view": v})
    return views


def render(v: dict, cache: dict) -> np.ndarray:
    if v["kind"] == "wa":
        if v["path"] not in cache:
            im = ImageOps.exif_transpose(Image.open(v["path"])).convert("RGB")
            if max(im.size) > LONG_SIDE:
                s = LONG_SIDE / max(im.size)
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
            cache.clear()
            cache[v["path"]] = np.asarray(im)
        arr = cache[v["path"]]
        h, w = arr.shape[:2]
        s = min(w, h) if v["view"] == "galeri" else round(GUIDE_FRAC * min(w, h))
        return crop_resize(arr, (w - s) // 2, (h - s) // 2, s)
    if v["path"] not in cache:
        cache.clear()
        cache[v["path"]] = decode_jpeg(v["path"])
    arr = cache[v["path"]]
    h, w = arr.shape[:2]
    if v["kind"] == "pos":
        x0, y0, s = v["roi"]
        if v["view"] == "base":
            return crop_resize(arr, x0, y0, s)
        rng = rng_for(v["item"], v["view"])
        side = max(32, round(np.sqrt(rng.uniform(0.5, 1.0)) * s))
        x = x0 + int(rng.integers(0, s - side + 1))
        y = y0 + int(rng.integers(0, s - side + 1))
        img = crop_resize(arr, x, y, side)
    else:
        if v["view"] == "base":
            return crop_resize(arr, 0, 0, min(w, h))
        rng = rng_for(v["item"], v["view"])
        lo, hi = (0.3, 0.6) if v["label"] in SURFACE_CATS else (0.6, 1.0)
        side = max(32, round(np.sqrt(rng.uniform(lo, hi)) * min(w, h)))
        x = int(rng.integers(0, w - side + 1))
        y = int(rng.integers(0, h - side + 1))
        img = crop_resize(arr, x, y, side)
    if rng.random() < 0.5:
        img = img[:, ::-1]
    return photometric(np.ascontiguousarray(img), rng)


# ----------------------------------------------------------------------------------------------------------------
# Ekstraksi fitur
# ----------------------------------------------------------------------------------------------------------------
IMAGENET_WEIGHTS = REPO / "training" / "weights" / "mnv4_conv_small_imagenet.weights.h5"


def _two_layer(backbone):
    """Sub-model backbone → [gap 960-d (sebelum conv head), features 1280-d]."""
    return keras.Model(backbone.input, [backbone.get_layer("gap").output, backbone.output])


def load_extractor(run_dir: Path | None):
    """run_dir = model CrossChick (A2) → [gap, features, freshness_class]; None = backbone ImageNet asli (timm)."""
    inp = keras.Input(shape=config.INPUT_SHAPE, name="image")
    if run_dir is None:
        from mobilenetv4 import build_backbone
        backbone, _ = build_backbone()
        backbone.load_weights(IMAGENET_WEIGHTS)
        x = keras.layers.Rescaling(1.0 / 255.0)(inp)
        x = keras.layers.Normalization(mean=list(config.IMAGENET_MEAN),
                                       variance=[s ** 2 for s in config.IMAGENET_STD])(x)
        g, f = _two_layer(backbone)(x)
        return keras.Model(inp, [g, f])
    meta = json.loads((run_dir / "training_meta.json").read_text(encoding="utf-8"))
    model, backbone = build_freshness_model(dropout=meta["args"]["dropout"])
    model.load_weights(run_dir / "model.weights.h5")
    x = model.get_layer("imagenet_norm")(model.get_layer("rescale")(inp))
    g, f = _two_layer(backbone)(x)
    ext = keras.Model(inp, [g, f, model.get_layer(config.OUTPUT_CLASS)(f)])
    probe = np.random.default_rng(0).uniform(0, 255, (4, SIZE, SIZE, 3)).astype(np.float32)
    ref = model.predict(probe, verbose=0)[config.OUTPUT_CLASS]
    got = ext.predict(probe, verbose=0)[2]
    if np.abs(ref - got).max() > 1e-4:
        raise SystemExit(f"Ekstraktor tidak cocok dengan model {run_dir} (selisih {np.abs(ref - got).max():.2e})")
    return ext


def extract_all(views: list[dict], models: dict[str, Path | None], chunk: int = 512) -> dict[str, np.ndarray]:
    """Kunci hasil: feat1280_<model>, feat960_<model>, probs (head kesegaran model final), hsv."""
    exts = {name: load_extractor(p) for name, p in models.items()}
    out = {f"feat{d}_{n}": np.zeros((len(views), d), np.float16) for n in exts for d in (960, 1280)}
    out["probs"] = np.zeros((len(views), len(config.CLASS_NAMES)), np.float32)
    out["hsv"] = np.zeros(len(views), np.float32)
    cache: dict = {}
    t0 = time.time()
    for i in range(0, len(views), chunk):
        batch = np.stack([render(v, cache) for v in views[i:i + chunk]])
        sl = slice(i, i + len(batch))
        out["hsv"][sl] = [meat_fraction(b) for b in batch]
        xb = batch.astype(np.float32)
        for name, ext in exts.items():
            res = ext.predict(xb, batch_size=128, verbose=0)
            out[f"feat960_{name}"][sl] = res[0].reshape(len(batch), -1).astype(np.float16)
            out[f"feat1280_{name}"][sl] = res[1].astype(np.float16)
            if name == "final":
                out["probs"][sl] = res[2]
        print(f"  ekstraksi {i + len(batch)}/{len(views)} ({time.time() - t0:.0f} s)", flush=True)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Regresi logistik berbobot (torch, LBFGS)
# ----------------------------------------------------------------------------------------------------------------
class Gate:
    def __init__(self, l2: float):
        self.l2 = l2

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "Gate":
        X = X.astype(np.float32)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, device=DEVICE)
        yt = torch.tensor(y, dtype=torch.float32, device=DEVICE)
        wt = torch.tensor(w / w.sum(), dtype=torch.float32, device=DEVICE)
        W = torch.zeros(X.shape[1], device=DEVICE, requires_grad=True)
        b = torch.zeros(1, device=DEVICE, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = Xt @ W + b
            loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="none")).sum()
            loss = loss + self.l2 * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W = W.detach().cpu().numpy().astype(np.float64)
        self.b = float(b.detach().cpu().numpy()[0])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return ((X.astype(np.float64) - self.mu) / self.sd) @ self.W + self.b

    def folded(self) -> tuple[np.ndarray, float]:
        """Bobot setara tanpa standardisasi: z = w·f + b (untuk 1 lapisan Dense saat export)."""
        w = self.W / self.sd
        return w, float(self.b - (self.W * self.mu / self.sd).sum())


def weights_for(views: list[dict], idx: np.ndarray) -> np.ndarray:
    """Positif: tiap sumber berbobot sama; negatif: tiap kategori sama; total positif = total negatif.
    View-view dari satu item berbagi bobot item."""
    w = np.zeros(len(idx))
    for kind in ("pos", "neg"):
        sel = [j for j, i in enumerate(idx) if views[i]["kind"] == kind]
        by_label = defaultdict(lambda: defaultdict(list))
        for j in sel:
            by_label[views[idx[j]]["label"]][views[idx[j]]["item"]].append(j)
        for items in by_label.values():
            for js in items.values():
                for j in js:
                    w[j] = 1.0 / (len(by_label) * len(items) * len(js))
    return w


def fold_of(group: str, k: int = 5) -> int:
    return int(hashlib.sha1(group.encode()).hexdigest(), 16) % k


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def neg_base_weights(views, idx) -> np.ndarray:
    by_cat = defaultdict(int)
    for i in idx:
        by_cat[views[i]["label"]] += 1
    return np.array([1.0 / (len(by_cat) * by_cat[views[i]["label"]]) for i in idx])


FEATURE_SETS = {  # nama → (kunci fitur model final, kunci per fold LODO atau None = fitur sama untuk semua fold)
    "A2_1280": ("feat1280_final", "feat1280_{src}"),
    "A2_960": ("feat960_final", "feat960_{src}"),
    "ImageNet_1280": ("feat1280_imagenet", None),
    "ImageNet_960": ("feat960_imagenet", None),
}
DEPLOY_NOTE = {
    "A2_1280": "≈0 MB (Dense di atas output backbone aplikasi)",
    "A2_960": "≈0 MB (Dense di atas lapisan gap backbone aplikasi)",
    "ImageNet_1280": "backbone kedua ±5 MB fp16, inferensi ±2×",
    "ImageNet_960": "backbone kedua ±5 MB fp16, inferensi ±2×",
}


def fit_with_threshold(F, views, train_idx, fprs, l2: float):
    """Latih gerbang pada train_idx; ambang per FPR dari skor OOF negatif (view dasar), 5 lipatan per group."""
    y = np.array([1.0 if views[i]["kind"] == "pos" else 0.0 for i in train_idx])
    folds = np.array([fold_of(views[i]["group"]) for i in train_idx])
    neg_base = np.array([views[i]["kind"] == "neg" and views[i]["view"] == "base" for i in train_idx])
    oof = np.full(len(train_idx), np.nan)
    for k in range(5):
        tr = folds != k
        g = Gate(l2).fit(F[train_idx[tr]], y[tr], weights_for(views, train_idx[tr]))
        te = (folds == k) & neg_base
        oof[te] = g.score(F[train_idx[te]])
    nb = train_idx[neg_base]
    w = neg_base_weights(views, nb)
    thr = {f: wquantile(oof[neg_base], w, 1.0 - f) for f in fprs}
    gate = Gate(l2).fit(F[train_idx], y, weights_for(views, train_idx))
    return gate, thr, dict(zip(nb.tolist(), oof[neg_base].tolist()))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def rate(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, bool)
    k, n = int(mask.sum()), int(mask.size)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "ci95": [lo, hi]}


def fk(f: float) -> str:
    return f"fpr{round(f * 100)}"


def evaluate_set(name, data, views, ix, fprs, l2, out: Path) -> dict:
    main_key, lodo_key = FEATURE_SETS[name]
    F = data[main_key].astype(np.float32)
    label, kind = ix["label"], ix["kind"]
    trainable, pos_base, neg_base, wa, cats = ix["trainable"], ix["pos_base"], ix["neg_base"], ix["wa"], ix["cats"]
    r: dict = {"deploy": DEPLOY_NOTE[name]}

    gate, thr, oof = fit_with_threshold(F, views, trainable, fprs, l2)
    w_eff, b_eff = gate.folded()
    np.savez(out / f"gate_{name}.npz", w=w_eff.astype(np.float32), b=np.float32(b_eff),
             **{f"threshold_logit_{fk(f)}": np.float32(t) for f, t in thr.items()})
    r["main"] = {fk(f): {
        "threshold_logit": t,
        "wa_lolos": {v: rate(gate.score(F[i]) >= t) for v, i in wa.items()},
        "ayam_india_lolos_insample": rate(gate.score(F[pos_base]) >= t),
        "negatif_lolos_oof": {c: rate([oof[i] >= t for i in neg_base if label[i] == c]) for c in cats},
    } for f, t in thr.items()}

    idx = trainable[label[trainable] != "beef"]
    g2, thr2, _ = fit_with_threshold(F, views, idx, fprs, l2)
    r["tanpa_locbeef"] = {fk(f): {"wa_lolos": {v: rate(g2.score(F[i]) >= t) for v, i in wa.items()}}
                          for f, t in thr2.items()}

    loco = {}
    for c in cats:
        g3, thr3, _ = fit_with_threshold(F, views, trainable[label[trainable] != c], fprs, l2)
        held = neg_base[label[neg_base] == c]
        s_pos, s_neg = g3.score(F[pos_base]), g3.score(F[held])
        loco[c] = {"auroc": float(roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))], np.r_[s_pos, s_neg])),
                   **{fk(f): rate(s_neg >= t) for f, t in thr3.items()}}
    r["kategori_baru_loco"] = loco

    lodo = {}
    for src in LODO_RUNS:
        Fs = data[lodo_key.format(src=src)].astype(np.float32) if lodo_key else F
        g4, thr4, _ = fit_with_threshold(Fs, views, trainable[~((kind[trainable] == "pos") & (label[trainable] == src))],
                                         fprs, l2)
        held = pos_base[label[pos_base] == src]
        lodo[src] = {fk(f): {"ayam_sumber_baru_lolos": rate(g4.score(Fs[held]) >= t),
                             **{f"wa_{v}_lolos": rate(g4.score(Fs[i]) >= t) for v, i in wa.items()}}
                     for f, t in thr4.items()}
    r["ayam_sumber_baru_lodo"] = lodo
    for f in fprs:
        m = r["main"][fk(f)]
        print(f"[{name} {fk(f)}] WA galeri {m['wa_lolos']['galeri']['rate']:.0%} kotak {m['wa_lolos']['kotak_live']['rate']:.0%}"
              f" | LODO " + " ".join(f"{s[3:6]} {lodo[s][fk(f)]['ayam_sumber_baru_lolos']['rate']:.0%}" for s in lodo)
              + f" | LOCO rata2 {np.mean([loco[c][fk(f)]['rate'] for c in cats]):.1%}", flush=True)
    return r


# ----------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(REPO / "dataset"))
    ap.add_argument("--exp", default="G1_gate")
    ap.add_argument("--k-pos-aug", type=int, default=3)
    ap.add_argument("--fprs", default="0.01,0.05", help="target lolos negatif (kategori seimbang), pisahkan koma")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--feature-sets", default=",".join(FEATURE_SETS))
    ap.add_argument("--reuse-cache", action="store_true")
    args = ap.parse_args()
    ds = Path(args.dataset_dir)
    out = RUNS / args.exp
    out.mkdir(parents=True, exist_ok=True)
    fprs = [float(x) for x in args.fprs.split(",")]
    sets = [s for s in args.feature_sets.split(",") if s]
    print(f"Backend {BACKEND}, device {DEVICE}", flush=True)

    views = build_views(ds, args.k_pos_aug)
    cache_path, meta_path = out / "features_cache.npz", out / "views.json"
    models = {"final": FINAL_RUN, **LODO_RUNS, "imagenet": None}
    data = None
    if args.reuse_cache and cache_path.exists() and meta_path.read_text(encoding="utf-8") == json.dumps(views):
        data = dict(np.load(cache_path))
        if not all(k in data for s in sets for k in [FEATURE_SETS[s][0]]):
            data = None
    if data is None:
        print(f"Ekstraksi {len(views)} view × {len(models)} model ...", flush=True)
        data = extract_all(views, models)
        np.savez(cache_path, **data)
        meta_path.write_text(json.dumps(views), encoding="utf-8")

    kind = np.array([v["kind"] for v in views])
    vtype = np.array([v["view"] for v in views])
    label = np.array([v["label"] for v in views])
    all_idx = np.arange(len(views))
    ix = {"kind": kind, "label": label, "trainable": all_idx[kind != "wa"],
          "pos_base": all_idx[(kind == "pos") & (vtype == "base")],
          "neg_base": all_idx[(kind == "neg") & (vtype == "base")],
          "wa": {v: all_idx[(kind == "wa") & (vtype == v)] for v in ("galeri", "kotak_live")}}
    ix["cats"] = sorted(set(label[ix["neg_base"]]))
    res: dict = {"args": vars(args), "n_views": len(views), "categories": ix["cats"], "sets": {}}
    for s in sets:
        res["sets"][s] = evaluate_set(s, data, views, ix, fprs, args.l2, out)

    hsv, msp = data["hsv"], data["probs"].max(1)
    nbw = neg_base_weights(views, ix["neg_base"])
    res["pembanding"] = {"hsv": {}, "msp": {}}
    for f in fprs:
        mt = wquantile(msp[ix["neg_base"]], nbw, 1.0 - f)
        res["pembanding"]["msp"][fk(f)] = {
            "threshold": mt, "wa_lolos": {v: rate(msp[i] >= mt) for v, i in ix["wa"].items()},
            "per_kategori": {c: rate(msp[ix["neg_base"][label[ix["neg_base"]] == c]] >= mt) for c in ix["cats"]}}
    res["pembanding"]["hsv"] = {
        "wa_lolos": {v: rate(hsv[i] >= HSV_MIN_FRACTION) for v, i in ix["wa"].items()},
        "ayam_india_lolos": {s: rate(hsv[ix["pos_base"][label[ix["pos_base"]] == s]] >= HSV_MIN_FRACTION) for s in LODO_RUNS},
        "per_kategori": {c: rate(hsv[ix["neg_base"][label[ix["neg_base"]] == c]] >= HSV_MIN_FRACTION) for c in ix["cats"]}}

    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(out, res, ix["cats"], fprs)
    print(f"SELESAI → {out / 'gate_report.md'}", flush=True)
    return 0


def pct(r: dict, ci: bool = True) -> str:
    s = f"{r['rate']:.1%}"
    return f"{s} ({r['k']}/{r['n']}; {r['ci95'][0]:.0%}–{r['ci95'][1]:.0%})" if ci else s


def write_report(out: Path, res: dict, cats: list[str], fprs: list[float]) -> None:
    L = ["# Gerbang `is_chicken` — hasil Tahap B", "",
         "Ambang dipilih dari negatif: target lolos negatif (OOF, kategori seimbang) = FPR. Selang = Wilson 95%.",
         "Ayam sumber baru: fitur A2 memakai model `A2_market_lodo` (backbone tidak pernah melihat sumber uji).", "",
         "## Ringkasan per jenis fitur", "",
         "| Fitur | FPR | WA galeri lolos | WA kotak live lolos | Ayam sumber baru lolos (CBR / CGB / CQE) | "
         "Negatif kategori BARU lolos (rata-rata / terburuk) | Sapi baru lolos | Biaya di aplikasi |",
         "|---|---|---|---|---|---|---|---|"]
    for s, r in res["sets"].items():
        for f in fprs:
            k = fk(f)
            m = r["main"][k]
            lodo = " / ".join(pct(r["ayam_sumber_baru_lodo"][src][k]["ayam_sumber_baru_lolos"], False)
                              for src in r["ayam_sumber_baru_lodo"])
            loco = {c: r["kategori_baru_loco"][c][k]["rate"] for c in cats}
            worst = max((c for c in cats if c != "beef"), key=lambda c: loco[c])
            L.append(f"| {s} | {f:.0%} | {pct(m['wa_lolos']['galeri'])} | {pct(m['wa_lolos']['kotak_live'])} | {lodo} | "
                     f"{np.mean([loco[c] for c in cats if c != 'beef']):.1%} / {loco[worst]:.1%} ({worst}) | "
                     f"{loco['beef']:.1%} | {r['deploy']} |")
    p = res["pembanding"]
    L += ["", "Pembanding tanpa pelatihan:",
          f"- Aturan HSV 0,40 (aplikasi sekarang): WA galeri {pct(p['hsv']['wa_lolos']['galeri'])}, "
          f"kotak {pct(p['hsv']['wa_lolos']['kotak_live'])}; ayam India " +
          ", ".join(f"{s} {pct(v, False)}" for s, v in p["hsv"]["ayam_india_lolos"].items()) + ".",
          *[f"- MSP head kesegaran ({fk(f)}): WA galeri {pct(p['msp'][fk(f)]['wa_lolos']['galeri'])}, "
            f"kotak {pct(p['msp'][fk(f)]['wa_lolos']['kotak_live'])}." for f in fprs], "",
          "## Negatif per kategori — lolos saat kategori itu BARU (disisihkan dari latih & ambang)", ""]
    head = ["Kategori"] + [f"{s} {f:.0%}" for s in res["sets"] for f in fprs] + ["HSV 0,40"] + [f"MSP {f:.0%}" for f in fprs]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in cats:
        row = [c] + [pct(res["sets"][s]["kategori_baru_loco"][c][fk(f)], False) for s in res["sets"] for f in fprs]
        row += [pct(p["hsv"]["per_kategori"][c], False)] + [pct(p["msp"][fk(f)]["per_kategori"][c], False) for f in fprs]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "AUROC (ayam India vs kategori baru): " + "; ".join(
        f"{s}: min {min(r['kategori_baru_loco'][c]['auroc'] for c in cats):.3f}" for s, r in res["sets"].items()), ""]
    (out / "gate_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
