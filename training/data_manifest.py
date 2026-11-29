"""Pipeline data berbasis manifest untuk training & evaluasi CrossChick v1.0.

Sumber : dataset/manifest_labels.csv (label, waktu, grup) + dataset/manifest_preprocess.csv (img1024, masker, ROI).
Hanya memakai tf.data + operasi tf.image/tf.raw_ops (tanpa layer Keras), sehingga identik di backend Keras
torch maupun tensorflow. Metode & alasan: penjelasan_metode/01_image_preprocessing.md §6 dan
penjelasan_metode/training_explanation.md.

Mode
  train       crop acak di dalam ROI → bilinear 224 → flip H/V → affine (rotasi, translasi, + RandAugment terbatas)
              → contrast/brightness → clip 0..255
  train_full  (ablation) sama dengan `train`, tetapi wilayah dasar = center-crop 1:1 seluruh foto (tanpa ROI)
  roi         evaluasi: crop ROI persis → bilinear 224 (≈ aplikasi + panduan foto "isi kotak dengan daging")
  full        evaluasi: center-crop 1:1 seluruh foto → bilinear 224 (= C++ CropResize, aplikasi tanpa panduan)
  bg_only     evaluasi "latar saja": piksel daging (masker) diganti abu-abu 128 → crop ROI → bilinear 224
  bgswap      evaluasi "tukar latar": latar foto diganti latar foto KELAS LAWAN dari data uji yang sama (masker,
              tepi dihaluskan) → bila akurasi turun jauh dari `roi`, model memakai latar (Xiao dkk., 2021)
  light_*     evaluasi ketahanan cahaya pada crop ROI: light_warm (3000 K), light_cool (9000 K), light_pink
              (tint magenta), light_dim (eksposur 0,5) — lihat LIGHT_TESTS

Profil augmentasi latih (`aug_profile`)
  base        augmentasi dokumen preprocessing §6 (dipakai E1/E2/A1/R0/final; tidak berubah)
  market      eksperimen A2: base + penggantian latar lintas kelas (bank latar + tekstur sintetis) + simulasi
              cahaya pasar (galat white balance 2850–10000 K & tint, eksposur, bayangan) + blur/noise ringan.
              Hanya saat training → alur aplikasi (C++ CropResize) tidak berubah.

Resize = tf.image.resize(bilinear, antialias=False): half-pixel centers, sama dengan C++ `CropResize`
(inference_cpp/src/freshness_classifier.cpp). Input model = RGB float32 0..255 (normalisasi ada di dalam model).
"""
from __future__ import annotations

import csv
import functools
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from config import CLASS_NAMES, IMAGE_SIZE, OUTPUT_CLASS, OUTPUT_TIME

TIME_SOURCE = "MD_CQE_2023"
SESSION_GAP_S = 600  # jeda > 10 menit = sesi pemotretan baru (temuan QC 27 Nov 2026)

# ---- Augmentasi (penjelasan_metode/01_image_preprocessing.md §6) ------------------------------
ROI_EXPAND = (1.00, 1.15)   # wilayah dasar = ROI diperbesar 0–15% (variasi framing pengguna)
CROP_AREA = (0.50, 1.00)    # random-resized crop: fraksi luas wilayah dasar
CROP_RATIO = (0.90, 1.10)   # rasio sisi crop (log-uniform)
ROT_DEG = 15.0              # rotasi dasar ±15°
TRANSLATE = 0.10            # translasi dasar ±10% sisi
BRIGHTNESS = 0.08           # brightness aditif ±8% × 255
CONTRAST = 0.10             # kontras ±10% (terhadap rerata per kanal)
RA_PROB = 0.5               # RandAugment terbatas: peluang diterapkan
RA_NUM_OPS = 2              # jumlah operasi yang dipilih
RA_MAGNITUDE = 0.3          # magnitude 3/10
# Nilai maksimum tiap operasi RandAugment pada magnitude 10/10 (dikalikan RA_MAGNITUDE):
RA_MAX = {"rotate_deg": 30.0, "shear": 0.30, "translate": 0.20, "brightness": 0.16, "contrast": 0.20}
# Urutan operasi RandAugment terbatas (operasi warna sengaja tidak ada):
RA_OPS = ("identity", "rotate", "shear_x", "shear_y", "translate_x", "translate_y", "brightness", "contrast")
BG_FILL = 128.0             # nilai abu-abu pengganti piksel daging pada mode bg_only

# ---- Profil augmentasi "market" (eksperimen A2; hanya data latih → aplikasi tidak berubah) -------------------
# Tujuan: memutus jalan pintas latar/pencahayaan sesi (training_explanation.md §9.2) dan meniru kondisi pasar
# tradisional (lampu kuning/putih/pink, bayangan, foto buram, noise HP murah).
AUG_PROFILES = ("base", "market")
BG_MANIFEST = "manifest_backgrounds.csv"   # dibuat training/build_backgrounds.py
BG_EXTRA_DIR = "backgrounds_extra"         # opsional: foto alas pasar dari tim (A31), dipakai di semua split
BG_SYNTH_PROB = 0.5         # latar pengganti: 50% tekstur sintetis, 50% potongan latar asli (dipilih lintas kelas)
MASK_FEATHER_SIGMA = 1.0    # px pada 224: tepi masker dihaluskan agar tepi tempelan tidak jadi isyarat
WB_CCT = (2850.0, 10000.0)  # K: rentang preset WB kamera tungsten → shade (Afifi & Brown, 2019)
WB_RESIDUAL = (0.0, 0.5)    # porsi galat WB yang tersisa setelah AWB HP (0 = AWB sempurna)
WB_TINT = 0.08              # log-gain kanal G ±0,08 (hijau ↔ magenta, mis. lampu pink pedagang)
EXPOSURE = (0.7, 1.4)       # faktor eksposur cahaya linear (log-uniform)
SHADOW_PROB, SHADOW_GAIN = 0.3, (0.55, 0.85)   # bayangan lembut (tepi sigmoid) melintasi foto
BLUR_PROB, BLUR_SIGMA = 0.15, (0.4, 1.2)       # blur Gaussian (px pada 224): tangan goyang / tidak fokus
NOISE_PROB, NOISE_STD = 0.2, (1.0, 4.0)        # noise sensor (skala 0..255)
# Uji ketahanan cahaya (ditetapkan di muka; pink & redup sedikit di luar rentang latih = uji ekstrapolasi).
LIGHT_TESTS = {
    "light_warm": {"cct": 3000.0, "beta": 0.5},    # lampu kuning/pijar
    "light_cool": {"cct": 9000.0, "beta": 0.5},    # lampu putih dingin / tempat teduh
    "light_pink": {"tint": -0.10},                 # lampu pink/magenta pedagang
    "light_dim": {"exposure": 0.5},                # kios redup
}

MODES = ("train", "train_full", "roi", "full", "bg_only", "bgswap") + tuple(LIGHT_TESTS)

# ---- Kolorimetri (numpy, dihitung sekali) -----------------------------------------------------------------------
_XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                         [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]])


def _planck_white_rgb(t: float) -> np.ndarray:
    """Titik putih iluminan Planck bersuhu t (K) dalam sRGB linear, dinormalisasi G = 1 (pendekatan Kim dkk.)."""
    if t <= 4000.0:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    rgb = _XYZ_TO_SRGB @ np.array([x / y, 1.0, (1.0 - x - y) / y])
    return rgb / rgb[1]


def _wb_log_gain(cct: float = 6504.0, beta: float = 1.0, tint: float = 0.0) -> np.ndarray:
    """Log-gain per kanal: scene diterangi iluminan `cct` sementara WB kamera tetap D65; `beta` = porsi galat
    yang tersisa (0 = AWB sempurna), `tint` = log-gain tambahan kanal G (negatif = magenta)."""
    g = beta * np.log(_planck_white_rgb(cct) / _planck_white_rgb(6504.0))
    g[1] += tint
    return g.astype(np.float32)


_CCT_GRID = np.geomspace(WB_CCT[0], WB_CCT[1], 64)
_CCT_LOG_GAINS = np.stack([_wb_log_gain(t) for t in _CCT_GRID]).astype(np.float32)  # 64 suhu × 3 kanal, beta 1


def fail(msg: str) -> None:
    raise SystemExit(f"GAGAL: {msg}")


# =================================================================================================
# Record & bobot (Python murni)
# =================================================================================================
def load_records(dataset_dir: str | Path) -> list[dict]:
    """Gabungkan manifest label + preprocess (hanya baris exclude=0). Urut menurut image_id."""
    ds = Path(dataset_dir)
    with open(ds / "manifest_labels.csv", encoding="utf-8") as f:
        labels = {r["image_id"]: r for r in csv.DictReader(f)}
    with open(ds / "manifest_preprocess.csv", encoding="utf-8") as f:
        prep = list(csv.DictReader(f))
    recs = []
    for p in prep:
        lab = labels.get(p["image_id"])
        if lab is None:
            fail(f"image_id {p['image_id']} ada di manifest_preprocess tetapi tidak di manifest_labels")
        if lab["exclude"] != "0":
            fail(f"image_id {p['image_id']} ditandai exclude tetapi masih ada di manifest_preprocess")
        recs.append({
            "image_id": p["image_id"],
            "source_key": lab["source_key"],
            "freshness_class": lab["freshness_class"],
            "class_idx": CLASS_NAMES.index(lab["freshness_class"]),
            "group_id": lab["group_id"],
            "sample_id": lab["sample_id"],
            "capture_time": lab["capture_time"],
            "storage_h": float(lab["storage_h"]) if lab["storage_h"] else 0.0,
            "time_mask": int(lab["time_target_mask"]),
            "onset_h": float(lab["onset_h"]) if lab["onset_h"] else float("nan"),
            "img_path": str(ds / p["img1024_path"]),
            "mask_path": str(ds / p["mask_path"]),
            "roi": (int(p["roi_x"]), int(p["roi_y"]), int(p["roi_side"])),
            "quality_flag": p["quality_flag"],
        })
    _add_sessions(recs)
    recs.sort(key=lambda r: r["image_id"])
    return recs


def _add_sessions(recs: list[dict]) -> None:
    """session_id: MD_CQE = sampel (potongan fisik); sumber lain = klaster waktu dengan jeda > 10 menit."""
    by_src = defaultdict(list)
    for r in recs:
        by_src[r["source_key"]].append(r)
    for src, rows in by_src.items():
        if src == TIME_SOURCE:
            for r in rows:
                r["session_id"] = f"{src}:sampel_{r['sample_id']}"
            continue
        rows.sort(key=lambda r: (r["capture_time"], r["image_id"]))
        k, prev = 0, None
        for r in rows:
            t = datetime.strptime(r["capture_time"], "%Y-%m-%d %H:%M:%S")
            if prev is not None and (t - prev).total_seconds() > SESSION_GAP_S:
                k += 1
            r["session_id"] = f"{src}:sesi_{k}"
            prev = t


def class_sample_weights(recs: list[dict]) -> np.ndarray:
    """Bobot head kelas (dokumen preprocessing §5.6).

    1) Di dalam (sumber, kelas), bobot foto ∝ 1/sqrt(ukuran group_id-nya): burst/klaster besar tidak mendominasi,
       tetapi grup berisi 1 foto juga tidak dibesar-besarkan (1/n akan memberi foto tunggal bobot ratusan kali lipat).
    2) Total bobot tiap (sumber, kelas) disamakan → model tidak belajar mengenali asal dataset.
    3) Dinormalisasi agar rerata = 1.
    """
    n_group = Counter((r["source_key"], r["class_idx"], r["group_id"]) for r in recs)
    raw = np.array([1.0 / math.sqrt(n_group[(r["source_key"], r["class_idx"], r["group_id"])]) for r in recs])
    strata = [(r["source_key"], r["class_idx"]) for r in recs]
    tot = defaultdict(float)
    for s, w in zip(strata, raw):
        tot[s] += w
    w = np.array([wi / tot[s] for s, wi in zip(strata, raw)])
    return (w * len(recs) / w.sum()).astype(np.float32)


def time_sample_weights(recs: list[dict]) -> np.ndarray:
    """Bobot head waktu = mask / p (p = fraksi foto bertarget waktu).

    Keras membagi loss dengan ukuran batch, bukan dengan jumlah bobot. Pembagian dengan p membuat ekspektasi loss
    waktu per batch = rerata loss pada foto bertarget saja, sehingga `time_loss_weight` bermakna apa adanya.
    """
    m = np.array([r["time_mask"] for r in recs], dtype=np.float32)
    p = float(m.mean())
    return m / p if p > 0 else m


# =================================================================================================
# tf.data
# =================================================================================================
def _tf():
    import tensorflow as tf  # diimpor lambat: keras_backend.use() harus dipanggil lebih dulu
    return tf


def _dataset_dir(recs: list[dict]) -> Path:
    return Path(recs[0]["img_path"]).parents[2]   # <dataset>/interim/img1024/<id>.jpg


@functools.lru_cache(maxsize=4)
def _load_backgrounds(dataset_dir: str) -> tuple[dict, tuple]:
    """Bank latar: {image_id: [path potongan]} dari manifest_backgrounds.csv + foto alas ekstra (opsional)."""
    ds = Path(dataset_dir)
    p = ds / BG_MANIFEST
    if not p.exists():
        fail(f"{p} belum ada — jalankan training/build_backgrounds.py")
    bank = defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bank[r["image_id"]].append(str(ds / r["path"]))
    extra_dir = ds / BG_EXTRA_DIR
    extra = tuple(sorted(str(q) for q in extra_dir.glob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".png"))) \
        if extra_dir.exists() else ()
    return dict(bank), extra


def train_background_paths(recs: list[dict]) -> list[str]:
    """Latar untuk augmentasi: HANYA dari foto split latih (+ ekstra) → tidak ada informasi sumber uji yang bocor."""
    bank, extra = _load_backgrounds(str(_dataset_dir(recs)))
    return [p for r in recs for p in bank.get(r["image_id"], [])] + list(extra)


def _bgswap_donors(recs: list[dict]) -> list[str]:
    """Mode uji bgswap: tiap foto mendapat latar dari foto KELAS LAWAN pada data uji yang sama (seed 0)."""
    bank, _ = _load_backgrounds(str(_dataset_dir(recs)))
    rng = np.random.default_rng(0)
    usable = [r for r in recs if bank.get(r["image_id"])]
    if not usable:
        fail("mode bgswap: tidak ada potongan latar untuk foto uji (jalankan training/build_backgrounds.py)")
    pools = {c: [r for r in usable if r["class_idx"] == c] for c in range(len(CLASS_NAMES))}
    out = []
    for r in recs:
        pool = pools[1 - r["class_idx"]] or usable
        donor = pool[int(rng.integers(len(pool)))]
        out.append(bank[donor["image_id"]][0])
    return out


def make_dataset(recs: list[dict], mode: str, batch_size: int = 32, shuffle: bool = False, seed: int = 42,
                 class_w: np.ndarray | None = None, time_w: np.ndarray | None = None, aug_profile: str = "base"):
    """Return tf.data.Dataset → (image, {freshness_class, storage_h}, {bobot per output})."""
    tf = _tf()
    if mode not in MODES:
        fail(f"mode tidak dikenal: {mode}")
    if aug_profile not in AUG_PROFILES:
        fail(f"profil augmentasi tidak dikenal: {aug_profile}")
    n = len(recs)
    if n == 0:
        fail("record kosong")
    is_train = mode.startswith("train")
    market = is_train and aug_profile == "market"
    data = {
        "img": np.array([r["img_path"] for r in recs]),
        "mask": np.array([r["mask_path"] for r in recs]),
        "bg": np.array(_bgswap_donors(recs) if mode == "bgswap" else [""] * n),
        "roi": np.array([r["roi"] for r in recs], dtype=np.int32),
        "y_cls": np.eye(len(CLASS_NAMES), dtype=np.float32)[[r["class_idx"] for r in recs]],
        "y_time": np.array([[r["storage_h"]] for r in recs], dtype=np.float32),
        "w_cls": (class_w if class_w is not None else np.ones(n, np.float32)).astype(np.float32),
        "w_time": (time_w if time_w is not None
                   else np.array([r["time_mask"] for r in recs], np.float32)).astype(np.float32),
    }
    need_mask = mode in ("bg_only", "bgswap") or market
    need_bg = mode == "bgswap"

    def read(d):
        d = dict(d)
        d["img_bytes"] = tf.io.read_file(d["img"])
        d["mask_bytes"] = tf.io.read_file(d["mask"]) if need_mask else tf.constant(b"")
        d["bg_bytes"] = tf.io.read_file(d["bg"]) if need_bg else tf.constant(b"")
        return d

    ds = tf.data.Dataset.from_tensor_slices(data).map(read, num_parallel_calls=tf.data.AUTOTUNE)
    if is_train:
        ds = ds.cache()  # byte JPEG (±0,5 GB) di RAM; dekode + augmentasi tetap per epoch
    if shuffle:
        ds = ds.shuffle(n, seed=seed, reshuffle_each_iteration=True)
    if is_train:
        seeds = tf.data.Dataset.random(seed=seed).batch(2)
        full = mode == "train_full"
        bg_paths = None
        if market:
            paths = train_background_paths(recs)
            print(f"Profil augmentasi market: {len(paths)} potongan latar dari split latih", flush=True)
            bg_paths = tf.constant(paths) if paths else None
        ds = tf.data.Dataset.zip((ds, seeds)).map(lambda d, s: _train_map(d, s, full, market, bg_paths),
                                                  num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda d: _eval_map(d, mode), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _targets(d):
    return ({OUTPUT_CLASS: d["y_cls"], OUTPUT_TIME: d["y_time"]},
            {OUTPUT_CLASS: d["w_cls"], OUTPUT_TIME: d["w_time"]})


def _decode(tf, b):
    # INTEGER_ACCURATE = IDCT presisi (setara libjpeg-turbo ISLOW yang dipakai Android).
    return tf.cast(tf.io.decode_jpeg(b, channels=3, dct_method="INTEGER_ACCURATE"), tf.float32)


def _crop_resize(tf, img, y0, x0, h, w, channels: int = 3):
    crop = tf.image.crop_to_bounding_box(img, y0, x0, h, w)
    out = tf.image.resize(crop, [IMAGE_SIZE, IMAGE_SIZE], method="bilinear", antialias=False)
    out.set_shape([IMAGE_SIZE, IMAGE_SIZE, channels])
    return out


def _decode_mask(tf, b):
    return tf.cast(tf.io.decode_png(b, channels=1) > 0, tf.float32)


def _eval_map(d, mode):
    tf = _tf()
    img = _decode(tf, d["img_bytes"])
    if mode == "bg_only":
        mask = tf.io.decode_png(d["mask_bytes"], channels=1) > 0
        img = tf.where(mask, tf.constant(BG_FILL, tf.float32), img)
    if mode == "full":
        h, w = tf.shape(img)[0], tf.shape(img)[1]
        side = tf.minimum(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2   # pembulatan sama dengan C++ CropResize
    else:
        x0, y0, side = d["roi"][0], d["roi"][1], d["roi"][2]
    if mode == "bgswap":
        both = _crop_resize(tf, tf.concat([img, _decode_mask(tf, d["mask_bytes"])], axis=-1), y0, x0, side, side, 4)
        bg = tf.image.resize(_decode_any(tf, d["bg_bytes"]), [IMAGE_SIZE, IMAGE_SIZE], method="bilinear",
                             antialias=False)
        out = _paste(tf, both[..., :3], both[..., 3:], bg)
    else:
        out = _crop_resize(tf, img, y0, x0, side, side)
    if mode in LIGHT_TESTS:
        p = LIGHT_TESTS[mode]
        log_gain = _wb_log_gain(p.get("cct", 6504.0), p.get("beta", 1.0), p.get("tint", 0.0))
        out = _relight(tf, out, tf.constant(log_gain), p.get("exposure", 1.0))
    out.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])
    y, w = _targets(d)
    return out, y, w


def _train_map(d, seed, full: bool, market: bool = False, bg_paths=None):
    tf = _tf()
    u = tf.random.stateless_uniform([17], seed=seed)  # semua bilangan acak satu elemen, reprodusibel
    img = _decode(tf, d["img_bytes"])
    nch = 3
    if market:  # masker ikut crop/flip/affine yang persis sama sebagai kanal ke-4
        img = tf.concat([img, _decode_mask(tf, d["mask_bytes"])], axis=-1)
        nch = 4
    hi, wi = tf.shape(img)[0], tf.shape(img)[1]
    hf, wf = tf.cast(hi, tf.float32), tf.cast(wi, tf.float32)

    # ---- 1) wilayah dasar: ROI (atau center-crop penuh untuk ablation) diperbesar 0–15% ----
    if full:
        rs = tf.minimum(hf, wf)
        rx, ry = (wf - rs) / 2.0, (hf - rs) / 2.0
    else:
        roi = tf.cast(d["roi"], tf.float32)
        rx, ry, rs = roi[0], roi[1], roi[2]
    cx, cy = rx + rs / 2.0, ry + rs / 2.0
    big = tf.minimum(rs * (ROI_EXPAND[0] + u[0] * (ROI_EXPAND[1] - ROI_EXPAND[0])), tf.minimum(hf, wf))
    bx = tf.clip_by_value(cx - big / 2.0, 0.0, wf - big)
    by = tf.clip_by_value(cy - big / 2.0, 0.0, hf - big)

    # ---- 2) random-resized crop di dalam wilayah dasar ----
    area = CROP_AREA[0] + u[1] * (CROP_AREA[1] - CROP_AREA[0])
    log_r = math.log(CROP_RATIO[0]) + u[2] * (math.log(CROP_RATIO[1]) - math.log(CROP_RATIO[0]))
    ratio = tf.exp(log_r)
    cw = tf.minimum(big * tf.sqrt(area * ratio), big)
    ch = tf.minimum(big * tf.sqrt(area / ratio), big)
    ox = bx + u[3] * (big - cw)
    oy = by + u[4] * (big - ch)
    x0 = tf.clip_by_value(tf.cast(tf.floor(ox), tf.int32), 0, wi - 1)
    y0 = tf.clip_by_value(tf.cast(tf.floor(oy), tf.int32), 0, hi - 1)
    w = tf.clip_by_value(tf.cast(tf.round(cw), tf.int32), 1, wi - x0)
    h = tf.clip_by_value(tf.cast(tf.round(ch), tf.int32), 1, hi - y0)
    img = _crop_resize(tf, img, y0, x0, h, w, nch)

    # ---- 3) flip horizontal & vertikal ----
    img = tf.where(u[5] < 0.5, tf.reverse(img, axis=[1]), img)
    img = tf.where(u[6] < 0.5, tf.reverse(img, axis=[0]), img)

    # ---- 4) parameter affine & fotometrik dasar ----
    size = float(IMAGE_SIZE)
    rot = (u[7] * 2.0 - 1.0) * ROT_DEG
    tx = (u[8] * 2.0 - 1.0) * TRANSLATE * size
    ty = (u[9] * 2.0 - 1.0) * TRANSLATE * size
    shx = tf.constant(0.0)
    shy = tf.constant(0.0)
    bright = (u[10] * 2.0 - 1.0) * BRIGHTNESS * 255.0
    contrast = 1.0 + (u[11] * 2.0 - 1.0) * CONTRAST

    # ---- 5) RandAugment terbatas: p=0,5, 2 operasi dari RA_OPS, tanda acak, magnitude 3/10 ----
    apply = tf.cast(u[12] < RA_PROB, tf.float32)
    m = RA_MAGNITUDE
    for k in range(RA_NUM_OPS):
        op = tf.minimum(tf.cast(tf.floor(u[13 + k] * len(RA_OPS)), tf.int32), len(RA_OPS) - 1)
        sign = tf.where(u[15 + k] < 0.5, -1.0, 1.0) * apply

        def is_op(name, op=op):
            return tf.cast(tf.equal(op, RA_OPS.index(name)), tf.float32)

        rot += is_op("rotate") * sign * RA_MAX["rotate_deg"] * m
        shx += is_op("shear_x") * sign * RA_MAX["shear"] * m
        shy += is_op("shear_y") * sign * RA_MAX["shear"] * m
        tx += is_op("translate_x") * sign * RA_MAX["translate"] * m * size
        ty += is_op("translate_y") * sign * RA_MAX["translate"] * m * size
        bright += is_op("brightness") * sign * RA_MAX["brightness"] * m * 255.0
        contrast *= 1.0 + is_op("contrast") * sign * RA_MAX["contrast"] * m

    img = _affine(tf, img, rot, shx, shy, tx, ty)
    if market:  # ganti latar lintas kelas + cahaya scene (WB, eksposur, bayangan)
        img = _market_scene(tf, img[..., :3], img[..., 3:], seed, bg_paths)

    # ---- 6) kontras (terhadap rerata per kanal) lalu brightness aditif; tanpa operasi hue/saturasi ----
    mean = tf.reduce_mean(img, axis=[0, 1], keepdims=True)
    img = tf.clip_by_value((img - mean) * contrast + mean + bright, 0.0, 255.0)
    if market:  # kamera: blur & noise sensor
        img = tf.clip_by_value(_market_camera(tf, img, seed), 0.0, 255.0)
    img.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])
    y, wts = _targets(d)
    return img, y, wts


# =================================================================================================
# Profil augmentasi "market" (eksperimen A2) & uji ketahanan
# =================================================================================================
def _fold(tf, seed, k: int):
    return tf.random.experimental.stateless_fold_in(seed, k)


def _to_linear(tf, x):
    c = tf.clip_by_value(x / 255.0, 0.0, 1.0)
    return tf.where(c <= 0.04045, c / 12.92, tf.pow((c + 0.055) / 1.055, 2.4))


def _to_srgb(tf, lin):
    c = tf.clip_by_value(lin, 0.0, 1.0)
    return tf.where(c <= 0.0031308, c * 12.92, 1.055 * tf.pow(tf.maximum(c, 1e-8), 1.0 / 2.4) - 0.055) * 255.0


def _relight(tf, img, log_gain, exposure=1.0, shade=None):
    """Ubah cahaya di ruang linear: gain per kanal (luminans dijaga) × eksposur (× peta bayangan) → sRGB 0..255."""
    g = tf.exp(tf.cast(log_gain, tf.float32))
    g = g / (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2])
    lin = _to_linear(tf, img) * g[None, None, :] * exposure
    if shade is not None:
        lin = lin * shade[..., None]
    return _to_srgb(tf, lin)


def _gauss_blur(tf, img, sigma):
    """Blur Gaussian 5×5 per kanal (pad reflect); `sigma` boleh tensor."""
    x = tf.range(-2.0, 3.0)
    k = tf.exp(-(x ** 2) / (2.0 * tf.cast(sigma, tf.float32) ** 2))
    k = k / tf.reduce_sum(k)
    k2 = tf.tile((k[:, None] * k[None, :])[:, :, None, None], [1, 1, img.shape[-1], 1])
    pad = tf.pad(img[None], [[0, 0], [2, 2], [2, 2], [0, 0]], mode="REFLECT")
    return tf.nn.depthwise_conv2d(pad, k2, strides=[1, 1, 1, 1], padding="VALID")[0]


def _paste(tf, img, alpha, bg):
    """Komposit daging di atas latar baru; tepi masker dihaluskan (Dwibedi dkk., 2017)."""
    a = tf.clip_by_value(_gauss_blur(tf, alpha, MASK_FEATHER_SIGMA), 0.0, 1.0)
    return a * img + (1.0 - a) * bg


def _decode_any(tf, b):
    return tf.cast(tf.io.decode_image(b, channels=3, expand_animations=False), tf.float32)


def _grid(tf):
    s = tf.linspace(-1.0, 1.0, IMAGE_SIZE)
    return tf.meshgrid(s, s, indexing="ij")


def _synth_background(tf, v, seed):
    """Latar sintetis: warna dasar acak (HSV) + variasi frekuensi rendah + gradien + noise halus → 0..255."""
    n = IMAGE_SIZE
    base = tf.image.hsv_to_rgb(tf.stack([v[0], v[1] * 0.6, 0.25 + v[2] * 0.7]))
    low = tf.random.stateless_uniform([1, 4, 4, 3], seed=_fold(tf, seed, 1), minval=-1.0, maxval=1.0)
    low = tf.image.resize(low, [n, n], method="bicubic")[0] * (v[3] * 0.15)
    yy, xx = _grid(tf)
    ang = v[4] * 2.0 * math.pi
    grad = (tf.cos(ang) * xx + tf.sin(ang) * yy)[..., None] * (v[5] * 0.15)
    fine = tf.random.stateless_normal([n, n, 3], seed=_fold(tf, seed, 2)) * (v[6] * 0.03)
    return tf.clip_by_value(base[None, None, :] + low + grad + fine, 0.0, 1.0) * 255.0


def _bank_background(tf, paths, v):
    """Potongan latar asli acak dari bank (crop 60–100%, flip, rotasi 90°) → 224×224."""
    n = tf.shape(paths)[0]
    idx = tf.minimum(tf.cast(v[0] * tf.cast(n, tf.float32), tf.int32), n - 1)
    img = _decode_any(tf, tf.io.read_file(tf.gather(paths, idx)))
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    side = tf.cast(tf.cast(tf.minimum(h, w), tf.float32) * (0.6 + 0.4 * v[1]), tf.int32)
    y0 = tf.cast(v[2] * tf.cast(h - side, tf.float32), tf.int32)
    x0 = tf.cast(v[3] * tf.cast(w - side, tf.float32), tf.int32)
    out = _crop_resize(tf, img, y0, x0, side, side)
    out = tf.where(v[4] < 0.5, tf.reverse(out, axis=[1]), out)
    return tf.image.rot90(out, k=tf.minimum(tf.cast(v[5] * 4.0, tf.int32), 3))


def _shadow_map(tf, v):
    """Bayangan lembut: setengah bidang dengan tepi sigmoid, gain SHADOW_GAIN di sisi gelap."""
    yy, xx = _grid(tf)
    ang = v[0] * 2.0 * math.pi
    dist = tf.cos(ang) * xx + tf.sin(ang) * yy - (v[1] * 1.2 - 0.6)
    gain = SHADOW_GAIN[0] + v[3] * (SHADOW_GAIN[1] - SHADOW_GAIN[0])
    return 1.0 - (1.0 - gain) * tf.sigmoid(dist / (0.05 + v[2] * 0.25))


def _market_scene(tf, img, alpha, seed, bg_paths):
    """Latar diganti (50% sintetis, 50% bank lintas kelas), lalu cahaya scene: galat WB + tint, eksposur, bayangan."""
    v = tf.random.stateless_uniform([24], seed=_fold(tf, seed, 101))
    if bg_paths is None:
        bg = _synth_background(tf, v[0:7], seed)
    else:
        bg = tf.cond(v[7] < BG_SYNTH_PROB, lambda: _synth_background(tf, v[0:7], seed),
                     lambda: _bank_background(tf, bg_paths, v[8:14]))
    img = _paste(tf, img, alpha, bg)
    idx = tf.minimum(tf.cast(v[14] * len(_CCT_GRID), tf.int32), len(_CCT_GRID) - 1)
    beta = WB_RESIDUAL[0] + v[15] * (WB_RESIDUAL[1] - WB_RESIDUAL[0])
    tint = (v[16] * 2.0 - 1.0) * WB_TINT
    log_gain = beta * tf.gather(tf.constant(_CCT_LOG_GAINS), idx) + tf.stack([0.0, tint, 0.0])
    expo = tf.exp(math.log(EXPOSURE[0]) + v[17] * (math.log(EXPOSURE[1]) - math.log(EXPOSURE[0])))
    shade = tf.where(v[18] < SHADOW_PROB, _shadow_map(tf, v[19:23]), tf.ones([IMAGE_SIZE, IMAGE_SIZE]))
    return _relight(tf, img, log_gain, expo, shade)


def _market_camera(tf, img, seed):
    """Blur Gaussian (p = BLUR_PROB) dan noise sensor (p = NOISE_PROB)."""
    v = tf.random.stateless_uniform([4], seed=_fold(tf, seed, 202))
    sigma = BLUR_SIGMA[0] + v[1] * (BLUR_SIGMA[1] - BLUR_SIGMA[0])
    img = tf.where(v[0] < BLUR_PROB, _gauss_blur(tf, img, sigma), img)
    std = NOISE_STD[0] + v[3] * (NOISE_STD[1] - NOISE_STD[0])
    noise = tf.random.stateless_normal([IMAGE_SIZE, IMAGE_SIZE, 3], seed=_fold(tf, seed, 303)) * std
    return img + noise * tf.cast(v[2] < NOISE_PROB, tf.float32)


def _affine(tf, img, rot_deg, shx, shy, tx, ty):
    """Satu kali warp bilinear (fill reflect) untuk rotasi + shear + translasi di sekitar pusat gambar."""
    c = (IMAGE_SIZE - 1) / 2.0
    th = rot_deg * (math.pi / 180.0)
    cos, sin = tf.cos(th), tf.sin(th)
    one, zero = tf.constant(1.0), tf.constant(0.0)

    def mat(rows):
        return tf.reshape(tf.stack([tf.cast(v, tf.float32) for row in rows for v in row]), [3, 3])

    to_origin = mat([[one, zero, -c], [zero, one, -c], [zero, zero, one]])
    shear = mat([[one, shx, zero], [shy, one, zero], [zero, zero, one]])
    rotate = mat([[cos, -sin, zero], [sin, cos, zero], [zero, zero, one]])
    back = mat([[one, zero, c + tx], [zero, one, c + ty], [zero, zero, one]])
    forward = back @ rotate @ shear @ to_origin           # koordinat input → output
    inv = tf.linalg.inv(forward)                           # ImageProjectiveTransform butuh output → input
    inv = inv / inv[2, 2]
    t8 = tf.reshape(tf.concat([inv[0], inv[1], inv[2, :2]], axis=0), [1, 8])
    out = tf.raw_ops.ImageProjectiveTransformV3(
        images=img[None], transforms=t8, output_shape=tf.constant([IMAGE_SIZE, IMAGE_SIZE], tf.int32),
        fill_value=tf.constant(0.0), interpolation="BILINEAR", fill_mode="REFLECT")
    return out[0]


def eval_images(recs: list[dict], mode: str = "roi") -> np.ndarray:
    """Gambar evaluasi (N, 224, 224, 3) float32 0..255 sebagai numpy (untuk TFLite / referensi)."""
    ds = make_dataset(recs, mode=mode, batch_size=64)
    return np.concatenate([x.numpy() for x, _, _ in ds], axis=0)
