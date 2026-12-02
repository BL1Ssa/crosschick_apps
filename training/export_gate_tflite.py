"""Tahap C1 — export gerbang `is_chicken` ke TFLite sebagai MODEL KEDUA + uji kesetaraan + benchmark CPU (2 Des 2026).

    training/.venv/Scripts/python.exe training/export_gate_tflite.py

Tidak mengubah aplikasi. Hasil di training/runs/G1_gate/export/:
    chicken_gate_fp16.tflite, chicken_gate_int8.tflite   kandidat model
    chicken_gate.tflite                                  kandidat terpilih (aturan di bawah)
    calibration_fpr{1,2,3,5}.json                        calibration.json aplikasi + blok "gate" (satu per FPR)
    export_report.json / export_report.md                kesetaraan, keputusan per FPR, benchmark

Model (backend Keras TensorFlow, sama dengan export_tflite.py):
    image [1,224,224,3] float32 0..255 → Rescaling → Normalization ImageNet → backbone MobileNetV4-Conv-Small
    ImageNet-1k timm ASLI (tidak di-fine-tune) → Dense(1) → output `chicken_logit` [1,1] (LOGIT, bukan sigmoid).
    Bobot Dense = gate_ImageNet_1280.npz dari training/train_gate.py (standardisasi sudah dilipat ke bobot).
    Output logit dipilih karena ambang sangat kecil di skala probabilitas (p ≈ 0,002–0,012): output sigmoid int8
    beresolusi 1/256 tidak mampu membedakannya. Aturan aplikasi: tolak bila chicken_logit < gate_min_logit.

Kesetaraan: logit TFLite vs logit dari cache fitur Tahap B (features_cache.npz, fitur fp16) pada SEMUA view dasar
(ayam India, negatif, 42 foto WA × 2 potongan). Preprocessing view = train_gate.py (crop → bilinear antialias=False).
Aturan pilih: int8 hanya bila keputusan lolos/tolak sama dengan referensi ≥ 99,5% di setiap FPR DAN identik di
foto WA; selain itu fp16.
Benchmark: tf.lite.Interpreter (XNNPACK, 4 thread) di CPU laptop — hanya perbandingan RELATIF dengan model
kesegaran; angka A31 harus diukur di HP.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import keras_backend  # noqa: E402

keras_backend.use("tensorflow")
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import config  # noqa: E402
from export_tflite import SIGNATURE, convert, tflite_predict  # noqa: E402
from mobilenetv4 import build_backbone  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GATE_DIR = REPO / "training" / "runs" / "G1_gate"
FRESH_TFLITE = REPO / "training" / "runs" / "A2_market_final" / "final" / "export" / "freshness_mnv4s_r224_fp16.tflite"
APP_CALIBRATION = REPO / "android" / "app" / "src" / "main" / "assets" / "calibration.json"  # dibaca saja
IMAGENET_WEIGHTS = REPO / "training" / "weights" / "mnv4_conv_small_imagenet.weights.h5"
FEATURE_SET = "ImageNet_1280"
OUTPUT = "chicken_logit"
SIZE = config.IMAGE_SIZE
LONG_SIDE, GUIDE_FRAC = 1024, 0.70   # = train_gate.py / aplikasi
INT8_MIN_AGREEMENT = 0.995


def build_gate_model(w: np.ndarray, b: float):
    backbone, _ = build_backbone()
    backbone.load_weights(IMAGENET_WEIGHTS)
    inp = keras.Input(shape=config.INPUT_SHAPE, name="image")
    x = keras.layers.Rescaling(1.0 / 255.0, name="rescale")(inp)
    x = keras.layers.Normalization(mean=list(config.IMAGENET_MEAN),
                                   variance=[s ** 2 for s in config.IMAGENET_STD], name="imagenet_norm")(x)
    dense = keras.layers.Dense(1, dtype="float32", name=OUTPUT)
    out = dense(backbone(x))
    dense.set_weights([w.reshape(-1, 1).astype(np.float32), np.array([b], np.float32)])
    return keras.Model(inp, {OUTPUT: out}, name="chicken_gate_mnv4s")


# ---- view dasar (identik dengan train_gate.render untuk view "base"/"galeri"/"kotak_live") -------------------------
def crop_resize(arr: np.ndarray, x0: int, y0: int, s: int) -> np.ndarray:
    c = tf.image.crop_to_bounding_box(tf.constant(arr), y0, x0, s, s)
    out = tf.image.resize(c, [SIZE, SIZE], method="bilinear", antialias=False).numpy()
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def render_base(v: dict) -> np.ndarray:
    if v["kind"] == "wa":
        im = ImageOps.exif_transpose(Image.open(v["path"])).convert("RGB")
        if max(im.size) > LONG_SIDE:
            s = LONG_SIDE / max(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
        arr = np.asarray(im)
        h, w = arr.shape[:2]
        s = min(w, h) if v["view"] == "galeri" else round(GUIDE_FRAC * min(w, h))
        return crop_resize(arr, (w - s) // 2, (h - s) // 2, s)
    arr = tf.io.decode_jpeg(tf.io.read_file(v["path"]), channels=3, dct_method="INTEGER_ACCURATE").numpy()
    if v["kind"] == "pos":
        x0, y0, s = v["roi"]
        return crop_resize(arr, x0, y0, s)
    h, w = arr.shape[:2]
    return crop_resize(arr, 0, 0, min(w, h))


def bench(path_or_bytes, runs: int, threads: int = 4) -> dict:
    kw = {"model_path": str(path_or_bytes)} if isinstance(path_or_bytes, Path) else {"model_content": path_or_bytes}
    it = tf.lite.Interpreter(num_threads=threads, **kw)
    r = it.get_signature_runner(SIGNATURE)
    det = r.get_input_details()["image"]
    x = np.random.default_rng(0).uniform(0, 255, (1, SIZE, SIZE, 3)).astype(np.float32)
    if det["dtype"] != np.float32:
        scale, zp = det["quantization"]
        x = np.clip(np.round(x / scale + zp), 0, 255).astype(det["dtype"])
    for _ in range(20):
        r(image=x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        r(image=x)
        t.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-runs", type=int, default=200)
    ap.add_argument("--rep-n", type=int, default=300, help="jumlah gambar representative int8")
    args = ap.parse_args()
    out = GATE_DIR / "export"
    out.mkdir(parents=True, exist_ok=True)

    gate = np.load(GATE_DIR / f"gate_{FEATURE_SET}.npz")
    w, b = gate["w"].astype(np.float64), float(gate["b"])
    thresholds = {int(k.split("fpr")[1]): float(gate[k]) for k in gate.files if k.startswith("threshold_logit_fpr")}
    views = json.loads((GATE_DIR / "views.json").read_text(encoding="utf-8"))
    feats = np.load(GATE_DIR / "features_cache.npz")["feat1280_imagenet"]
    sel = [i for i, v in enumerate(views) if v["view"] in ("base", "galeri", "kotak_live")]
    ref_logit = feats[sel].astype(np.float64) @ w + b
    kinds = np.array([views[i]["kind"] for i in sel])
    print(f"View dasar: {len(sel)} (ayam {int((kinds == 'pos').sum())}, negatif {int((kinds == 'neg').sum())}, "
          f"WA {int((kinds == 'wa').sum())}); ambang logit: {thresholds}", flush=True)

    print("Render view dasar ...", flush=True)
    imgs = np.stack([render_base(views[i]) for i in sel])  # uint8 (±2 GB); float hanya per batch

    model = build_gate_model(w, b)
    keras_logit = np.concatenate([model.predict(imgs[i:i + 256].astype(np.float32), verbose=0)[OUTPUT][:, 0]
                                  for i in range(0, len(imgs), 256)]).astype(np.float64)
    rng = np.random.default_rng(0)
    rep_idx = np.r_[rng.choice(np.where(kinds == "pos")[0], args.rep_n // 2, replace=False),
                    rng.choice(np.where(kinds == "neg")[0], args.rep_n - args.rep_n // 2, replace=False)]

    report: dict = {"feature_set": FEATURE_SET, "output": OUTPUT, "thresholds_logit": thresholds, "n_views": len(sel),
                    "keras_vs_cache_max_abs_logit": float(np.abs(keras_logit - ref_logit).max()), "variants": {}}
    print(f"Keras-TF vs cache: maks |Δlogit| = {report['keras_vs_cache_max_abs_logit']:.4f}", flush=True)
    wa_mask = kinds == "wa"
    for quant in ("fp16", "int8"):
        print(f"Konversi {quant} ...", flush=True)
        blob = convert(model, quant, imgs[rep_idx].astype(np.float32) if quant == "int8" else None)
        path = out / f"chicken_gate_{quant}.tflite"
        path.write_bytes(blob)
        lt = tflite_predict(blob, imgs)[OUTPUT][:, 0].astype(np.float64)
        agree = {f: {"semua": float(((lt >= t) == (ref_logit >= t)).mean()),
                     "wa_identik": bool(((lt >= t) == (ref_logit >= t))[wa_mask].all()),
                     "lolos_wa": float((lt[wa_mask] >= t).mean()),
                     "lolos_ayam_india": float((lt[kinds == "pos"] >= t).mean()),
                     "lolos_negatif": float((lt[kinds == "neg"] >= t).mean())} for f, t in thresholds.items()}
        report["variants"][quant] = {
            "size_mb": path.stat().st_size / 1e6,
            "max_abs_logit_vs_cache": float(np.abs(lt - ref_logit).max()),
            "p99_abs_logit_vs_cache": float(np.percentile(np.abs(lt - ref_logit), 99)),
            "agreement_per_fpr": agree,
        }
        print(f"  {quant}: {path.stat().st_size / 1e6:.2f} MB, maks |Δlogit| {report['variants'][quant]['max_abs_logit_vs_cache']:.3f}, "
              + ", ".join(f"FPR{f}% setuju {a['semua']:.2%}{'' if a['wa_identik'] else ' (WA beda!)'}" for f, a in agree.items()),
              flush=True)

    int8_ok = all(a["semua"] >= INT8_MIN_AGREEMENT and a["wa_identik"]
                  for a in report["variants"]["int8"]["agreement_per_fpr"].values())
    chosen = "int8" if int8_ok else "fp16"
    shutil.copyfile(out / f"chicken_gate_{chosen}.tflite", out / "chicken_gate.tflite")
    report["chosen"] = chosen

    print("Benchmark CPU laptop (relatif) ...", flush=True)
    report["bench_cpu_laptop"] = {
        "freshness_fp16": bench(FRESH_TFLITE, args.bench_runs),
        **{f"gate_{q}": bench(out / f"chicken_gate_{q}.tflite", args.bench_runs) for q in ("fp16", "int8")},
    }

    base_cal = json.loads(APP_CALIBRATION.read_text(encoding="utf-8"))
    for f, t in thresholds.items():
        cal = dict(base_cal)
        cal["gate"] = {
            "gate_min_logit": round(t, 6),
            "gate_fpr": f / 100,
            "gate_model": "chicken_gate.tflite",
            "gate_quant": chosen,
            "gate_features": f"{FEATURE_SET} (backbone ImageNet-1k timm asli + Dense)",
            "gate_source": "training/train_gate.py + training/export_gate_tflite.py (runs/G1_gate)",
            "gate_rule": "tolak (status kNotMeat + kQualityNotChicken) bila chicken_logit < gate_min_logit",
        }
        (out / f"calibration_fpr{f}.json").write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding="utf-8")

    (out / "export_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(out, report)
    print(f"SELESAI. Terpilih: {chosen} → {out / 'chicken_gate.tflite'}", flush=True)
    return 0


def write_md(out: Path, r: dict) -> None:
    bm = r["bench_cpu_laptop"]
    fr = bm["freshness_fp16"]["median_ms"]
    L = ["# Export gerbang `is_chicken` (C1)", "",
         f"Output `{r['output']}` (logit). Kandidat terpilih: **{r['chosen']}**. Keras-TF vs cache fitur: maks |Δlogit| "
         f"{r['keras_vs_cache_max_abs_logit']:.4f}.", "",
         "| Varian | Ukuran | maks / p99 \\|Δlogit\\| | FPR | Keputusan sama | WA identik | WA lolos | Ayam India lolos | Negatif lolos |",
         "|---|---|---|---|---|---|---|---|---|"]
    for q, v in r["variants"].items():
        for f, a in v["agreement_per_fpr"].items():
            L.append(f"| {q} | {v['size_mb']:.2f} MB | {v['max_abs_logit_vs_cache']:.3f} / {v['p99_abs_logit_vs_cache']:.3f} | "
                     f"{f}% | {a['semua']:.2%} | {'ya' if a['wa_identik'] else 'TIDAK'} | {a['lolos_wa']:.1%} | "
                     f"{a['lolos_ayam_india']:.1%} | {a['lolos_negatif']:.1%} |")
    L += ["", "Benchmark CPU laptop (XNNPACK, 4 thread; relatif saja — A31 wajib diukur):", ""]
    for k, v in bm.items():
        L.append(f"- {k}: median {v['median_ms']:.2f} ms, p95 {v['p95_ms']:.2f} ms ({v['median_ms'] / fr:.2f}× model kesegaran)")
    L.append("")
    (out / "export_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
