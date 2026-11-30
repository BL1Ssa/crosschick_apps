"""Uji model CrossChick pada folder foto bebas (foto pasar / uji lapangan) dengan alur = aplikasi.

Jalankan dari folder root project (crosschick_apps), atau dari folder lain dengan --repo <root>.
Simpan hasil di bawah dataset/ (di-gitignore).

  # 1) Model aplikasi (default = android/app/src/main/assets/freshness_model.tflite), semua foto diketahui segar
  training/.venv/Scripts/python.exe -I training/eval_folder.py --folder dataset/gambar_dari_wa \
      --truth segar --out dataset/hasil_uji/pasar_29nov

  # 2) Model sendiri — --model boleh diulang untuk membandingkan beberapa model sekaligus
  training/.venv/Scripts/python.exe -I training/eval_folder.py --folder dataset/field_test \
      --truth-csv dataset/field_test/labels.csv \
      --model training/runs/A2_market_final/final/export/freshness_mnv4s_r224_fp16.tflite \
      --model training/runs/final/final --out dataset/hasil_uji/field_test

  # 3) Buat templat label (isi kolom label: segar / tidak_segar), lalu pakai di --truth-csv
  training/.venv/Scripts/python.exe -I training/eval_folder.py --folder dataset/field_test --make-label-template

Langkah per foto (sama dengan aplikasi; tidak ada yang dinilai manual):
  1. EXIF transpose → sisi terpanjang ≤ 1024 px (ImageUtils.loadBitmap)
  2. crop persegi: galeri (center-crop) | kotak_live (70% sisi pendek, tengah; TIRUAN kotak panduan) |
     roi_daging (kotak otomatis dari masker daging preprocessing = cara training)
  3. bilinear half-pixel ke ukuran input model (= C++ CropResizeRgb)
  4. model → probabilitas kelas (+ t̂ jam bila ada output waktu)
  5. aturan C++ FreshnessScorer + calibration.json → status, rentang persen & sisa jam, keyakinan, petunjuk kualitas

Format model yang diterima:
  .tflite (signature `serve` atau model lama tanpa signature; float/fp16/int8) | .keras (model utuh) |
  .weights.h5 atau folder run berisi model.weights.h5 (arsitektur CrossChick, training/mobilenetv4.py)
Kontrak input default = CrossChick: RGB float 0..255, normalisasi di dalam model. Model lain yang dilatih dengan
input 0..1 atau -1..1 → pakai --input-range. Output kelas: softmax [N, C] (logit otomatis di-softmax; sigmoid 1 nilai
dianggap p(kelas indeks 1)). Output waktu (opsional): [N, 1] bernama storage_h atau output kedua berukuran 1.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
LONG_SIDE = 1024           # = ImageUtils.loadBitmap(maxSide = 1024)
QUALITY_SIZE = 224         # statistik kualitas dihitung pada crop 224 (= C++ ComputeQualityStats)
SPOILED_NAMES = ("tidak_segar", "busuk")
CROPS_ALL = ("galeri", "kotak_live", "roi_daging")
DEFAULT_MODEL = "android/app/src/main/assets/freshness_model.tflite"
DEFAULT_CALIBRATION = "android/app/src/main/assets/calibration.json"


def fail(msg: str) -> None:
    print(f"GAGAL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Uji model pada folder foto dengan alur = aplikasi CrossChick.",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="folder foto (jpg/jpeg/png/webp)")
    ap.add_argument("--model", action="append",
                    help=f"file model (.tflite/.keras/.weights.h5) atau folder run; boleh diulang (default: {DEFAULT_MODEL})")
    ap.add_argument("--labels", help="labels.txt untuk semua model (default: labels.txt di samping model / export/)")
    ap.add_argument("--input-range", choices=["0-255", "0-1", "-1-1"], default="0-255",
                    help="rentang piksel yang diharapkan model (CrossChick = 0-255)")
    truth = ap.add_mutually_exclusive_group()
    truth.add_argument("--truth", help="label benar untuk SEMUA foto (mis. segar)")
    truth.add_argument("--truth-csv", help="CSV berkolom file,label (label benar per foto)")
    ap.add_argument("--crops", default=",".join(CROPS_ALL), help=f"cara potong, pisahkan koma: {', '.join(CROPS_ALL)}")
    ap.add_argument("--guide-frac", type=float, default=0.70, help="ukuran kotak live relatif sisi pendek (aplikasi: 0.70)")
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION, help="calibration.json (aturan tampilan aplikasi)")
    ap.add_argument("--out", help="folder hasil (prediksi.csv, ringkasan.txt, lembar visual)")
    ap.add_argument("--no-sheet", action="store_true", help="jangan buat lembar visual")
    ap.add_argument("--make-label-template", action="store_true", help="tulis labels_template.csv lalu berhenti")
    ap.add_argument("--repo", default=".", help="folder root project (default: folder saat ini)")
    return ap.parse_args()


args = parse_args()
repo = Path(args.repo).resolve()
if not (repo / "training" / "config.py").is_file():
    fail(f"{repo} bukan root project CrossChick (training/config.py tidak ada). Jalankan dari root atau pakai --repo.")
folder = Path(args.folder)
if not folder.is_dir():
    fail(f"folder foto tidak ada: {folder}")
files = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT), key=natural_key)
if not files:
    fail(f"tidak ada foto {IMG_EXT} di {folder}")

if args.make_label_template:
    out_dir = Path(args.out) if args.out else folder
    out_dir.mkdir(parents=True, exist_ok=True)
    tpl = out_dir / "labels_template.csv"
    if tpl.exists():
        fail(f"{tpl} sudah ada — tidak ditimpa")
    with open(tpl, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label"])
        w.writerows([p.name, ""] for p in files)
    print(f"Templat ditulis: {tpl} ({len(files)} foto). Isi kolom label (segar / tidak_segar), simpan sebagai labels.csv.")
    raise SystemExit(0)
if not args.out:
    fail("--out wajib diisi (folder hasil)")
crops = [c.strip() for c in args.crops.split(",") if c.strip()]
if not crops or any(c not in CROPS_ALL for c in crops):
    fail(f"--crops hanya boleh: {', '.join(CROPS_ALL)}")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(repo / "training"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras_backend  # noqa: E402
keras_backend.use("tensorflow")  # inferensi di CPU; sama dengan export_tflite.py
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

import config  # noqa: E402
from calibrate_quality_gate import quality_stats  # noqa: E402
from preprocess import meat_mask, square_roi  # noqa: E402

cal_path = Path(args.calibration)
if not cal_path.is_absolute():
    cal_path = repo / cal_path
if not cal_path.is_file():
    fail(f"calibration.json tidak ada: {cal_path}")
cal = json.loads(cal_path.read_text(encoding="utf-8"))
ONSET, DISP, QG = float(cal["onset_h"]), cal["display"], cal["quality_gate"]

report: list[str] = []


def say(line: str = "") -> None:
    print(line)
    report.append(line)


# ---------------------------------------------------------------------------------------------
# Gambar: alur = aplikasi
# ---------------------------------------------------------------------------------------------
def load_like_app(p: Path) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    if max(im.size) > LONG_SIDE:
        s = LONG_SIDE / max(im.size)
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
    return im


def crop_boxes(im: Image.Image) -> dict[str, tuple[int, int, int]]:
    w, h = im.size
    s = min(w, h)
    b = {}
    if "galeri" in crops:
        b["galeri"] = ((w - s) // 2, (h - s) // 2, s)                     # = C++ CenterCrop
    if "kotak_live" in crops:
        g = round(args.guide_frac * s)
        b["kotak_live"] = ((w - g) // 2, (h - g) // 2, g)
    if "roi_daging" in crops:
        b["roi_daging"] = tuple(int(v) for v in square_roi(meat_mask(im)[0]))
    return b


def crop_resize(arr: np.ndarray, box: tuple[int, int, int], size: int) -> np.ndarray:
    x0, y0, s = box
    c = tf.image.crop_to_bounding_box(tf.constant(arr), y0, x0, s, s)
    return tf.image.resize(c, [size, size], method="bilinear", antialias=False).numpy()  # = C++ bilinear half-pixel


def to_range(x: np.ndarray) -> np.ndarray:
    if args.input_range == "0-1":
        return x / 255.0
    if args.input_range == "-1-1":
        return x / 127.5 - 1.0
    return x


# ---------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------
def dequant(v: np.ndarray, det: dict) -> np.ndarray:
    if np.issubdtype(det["dtype"], np.integer):
        scale, zp = det["quantization"]
        if scale:
            return (v.astype(np.float32) - zp) * scale
    return v.astype(np.float32)


def load_tflite(path: Path):
    interp = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    sigs = interp.get_signature_list()
    if sigs:
        key = "serve" if "serve" in sigs else next(iter(sigs))
        runner = interp.get_signature_runner(key)
        in_name, in_det = next(iter(runner.get_input_details().items()))
        out_dets = runner.get_output_details()
        shape = in_det.get("shape")
        if shape is None or len(shape) != 4:
            interp.allocate_tensors()
            shape = interp.get_input_details()[0]["shape"]

        def run_one(x):
            return {k: dequant(v, out_dets[k]) for k, v in runner(**{in_name: x}).items()}
        kind = f"tflite, signature '{key}'"
    else:
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_dets = interp.get_output_details()
        shape = in_det["shape"]

        def run_one(x):
            interp.set_tensor(in_det["index"], x)
            interp.invoke()
            return {d["name"]: dequant(interp.get_tensor(d["index"]), d) for d in out_dets}
        kind = "tflite, tanpa signature (model lama)"
    if len(shape) != 4 or int(shape[3]) != 3:
        fail(f"{path.name}: input model harus [1, H, W, 3] RGB, didapat {list(shape)}")

    def predict(x: np.ndarray) -> dict[str, np.ndarray]:
        outs: dict[str, list] = {}
        for img in x:
            xi = img[None].astype(np.float32)
            if np.issubdtype(in_det["dtype"], np.integer):
                scale, zp = in_det["quantization"]
                lim = np.iinfo(in_det["dtype"])
                xi = np.clip(np.round(xi / scale + zp), lim.min, lim.max).astype(in_det["dtype"])
            for k, v in run_one(xi).items():
                outs.setdefault(k, []).append(v[0])
        return {k: np.stack(v) for k, v in outs.items()}
    return int(shape[1]), predict, kind


def load_keras(path: Path):
    import keras
    if path.is_dir():
        path = path / "model.weights.h5"
    if path.name.endswith(".weights.h5"):
        from mobilenetv4 import build_freshness_model
        meta = path.parent / "training_meta.json"
        dropout = json.loads(meta.read_text(encoding="utf-8"))["args"]["dropout"] if meta.is_file() else 0.3
        model, _ = build_freshness_model(dropout=dropout)
        model.load_weights(path)
        kind = "keras, bobot arsitektur CrossChick"
    else:
        try:
            import mobilenetv4  # noqa: F401  (mendaftarkan layer kustom bila ada)
            model = keras.saving.load_model(path, compile=False)
        except Exception as e:  # noqa: BLE001
            fail(f"{path.name} gagal dimuat sebagai model Keras utuh: {e}")
        kind = "keras, model utuh"
    shp = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    if len(shp) != 4 or shp[3] != 3 or shp[1] is None:
        fail(f"{path.name}: input model harus [N, H, W, 3] RGB, didapat {shp}")

    def predict(x: np.ndarray) -> dict[str, np.ndarray]:
        o = model.predict(x, verbose=0, batch_size=16)
        if isinstance(o, dict):
            return {k: np.asarray(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            names = list(getattr(model, "output_names", None) or [f"out{i}" for i in range(len(o))])
            return {n: np.asarray(v) for n, v in zip(names, o)}
        return {"out0": np.asarray(o)}
    return int(shp[1]), predict, kind


def split_outputs(outs: dict[str, np.ndarray], notes: list[str]):
    """→ (probabilitas [N, C], t̂ [N] atau None). Output per NAMA bila ada (kontrak CrossChick), selain itu per bentuk."""
    if config.OUTPUT_CLASS in outs:
        cls, t = outs[config.OUTPUT_CLASS], outs.get(config.OUTPUT_TIME)
    else:
        flat = {k: v.reshape(len(v), -1) for k, v in outs.items()}
        multi = [v for v in flat.values() if v.shape[1] > 1]
        single = [v for v in flat.values() if v.shape[1] == 1]
        if multi:
            cls, t = multi[0], (single[0] if single else None)
        elif len(single) == 1:
            cls, t = single[0], None
            notes.append("output 1 nilai dianggap sigmoid p(kelas indeks 1)")
        else:
            fail(f"tidak dapat menentukan output kelas dari {[(k, v.shape) for k, v in outs.items()]}")
    cls = cls.reshape(len(cls), -1).astype(np.float64)
    if cls.shape[1] == 1:
        cls = np.concatenate([1 - cls, cls], axis=1)
    if (cls < -1e-6).any() or np.abs(cls.sum(axis=1) - 1).max() > 1e-2:
        e = np.exp(cls - cls.max(axis=1, keepdims=True))
        cls = e / e.sum(axis=1, keepdims=True)
        notes.append("output kelas bukan probabilitas → softmax diterapkan")
    t = None if t is None else t.reshape(len(t), -1)[:, 0].astype(np.float64)
    return cls, t


def find_labels(model_path: Path) -> list[str]:
    if args.labels:
        cands = [Path(args.labels)]
    else:
        base = model_path if model_path.is_dir() else model_path.parent
        cands = [base / "labels.txt", base / "export" / "labels.txt"]
    for c in cands:
        if c.is_file():
            return [ln.strip() for ln in c.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.labels:
        fail(f"labels tidak ada: {args.labels}")
    return list(config.CLASS_NAMES)


def load_model(spec: str):
    p = Path(spec)
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else repo / p
    if not p.exists():
        fail(f"model tidak ada: {spec}")
    if p.suffix.lower() == ".tflite":
        size, predict, kind = load_tflite(p)
    else:
        size, predict, kind = load_keras(p)
    try:
        name = str(p.relative_to(repo)).replace("\\", "/")
    except ValueError:
        name = str(p)
    return {"name": name, "path": p, "size": size, "predict": predict, "kind": kind, "labels": find_labels(p)}


# ---------------------------------------------------------------------------------------------
# Aturan tampilan = C++ FreshnessScorer::Assess
# ---------------------------------------------------------------------------------------------
def level_of(conf: float) -> str:
    return "tinggi" if conf >= DISP["confidence_high"] else "sedang" if conf >= DISP["confidence_mid"] else "rendah"


def assess(probs: np.ndarray, t_hat: float | None, q: dict, spoiled: int) -> dict:
    k = int(np.argmax(probs))
    conf = float(probs[k])
    lvl = level_of(conf)
    r = {"kelas_idx": k, "keyakinan": round(conf, 4), "tingkat": lvl, "t_jam": "", "persen": "", "sisa_jam": ""}
    has_time = t_hat is not None and math.isfinite(t_hat)
    if has_time:
        t = max(0.0, t_hat)
        lo, hi = max(0.0, t - DISP["uncertainty_h"]), t + DISP["uncertainty_h"]
        pct = lambda hh: 100 * min(max(1 - hh / ONSET, 0.0), 1.0)  # noqa: E731
        r.update(t_jam=round(t_hat, 2), persen=f"{pct(hi):.0f}-{pct(lo):.0f}",
                 sisa_jam=f"{max(0.0, ONSET - hi):.1f}-{max(0.0, ONSET - lo):.1f}")
    not_meat = q["meat_fraction"] < QG["min_meat_fraction"]  # = C++ FreshnessScorer: dicek paling awal
    if spoiled < 0:
        r["status"] = "-"
    elif not_meat:
        r.update(status="BUKAN DAGING", persen="", sisa_jam="")
    elif k == spoiled:
        r.update(status="TIDAK DISARANKAN", persen="0" if has_time else "", sisa_jam="0" if has_time else "")
    elif lvl == "rendah" or (has_time and max(0.0, t_hat) >= ONSET):
        r["status"] = "TIDAK PASTI"
    else:
        r["status"] = "OK"
    flags = []
    if q["mean_luma"] < QG["min_mean_luma"]:
        flags.append("gelap")
    if q["mean_luma"] > QG["max_mean_luma"] or q["clipped_fraction"] > QG["max_clipped_fraction"]:
        flags.append("silau")
    if q["blur_variance"] < QG["min_blur_variance"]:
        flags.append("buram")
    if not_meat:
        flags.append("bukan_daging")
    r["petunjuk"] = "+".join(flags) or "-"
    r["frac_daging"] = round(q["meat_fraction"], 3)
    return r


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ---------------------------------------------------------------------------------------------
# Jalankan
# ---------------------------------------------------------------------------------------------
truth: dict[str, str] = {}
if args.truth:
    truth = {p.name: args.truth.strip() for p in files}
elif args.truth_csv:
    if not Path(args.truth_csv).is_file():
        fail(f"file label tidak ada: {args.truth_csv}")
    with open(args.truth_csv, encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        if not rd.fieldnames or "file" not in rd.fieldnames or "label" not in rd.fieldnames:
            fail("--truth-csv harus berkolom 'file' dan 'label'")
        by_lower = {p.name.lower(): p.name for p in files}
        for row in rd:
            fn, lb = (row["file"] or "").strip(), (row["label"] or "").strip()
            if lb and fn.lower() in by_lower:
                truth[by_lower[fn.lower()]] = lb
            elif lb:
                print(f"  peringatan: {fn} di CSV tidak ada di folder — dilewati")

models = [load_model(m) for m in (args.model or [DEFAULT_MODEL])]
for m in models:
    bad = sorted({lb for lb in truth.values() if lb not in m["labels"]})
    if bad:
        fail(f"label benar {bad} tidak ada di labels model {m['name']}: {m['labels']}")

print(f"Memuat {len(files)} foto ...")
images = [load_like_app(p) for p in files]
arrays = [np.asarray(im, dtype=np.float32) for im in images]
boxes = [crop_boxes(im) for im in images]
quality = {c: [quality_stats(crop_resize(a, b[c], QUALITY_SIZE), QG["meat_s_min"], QG["meat_v_min"])
               for a, b in zip(arrays, boxes)] for c in crops}

say(f"Folder : {folder} ({len(files)} foto; berlabel {len(truth)})")
say(f"Kalibrasi: {cal_path} (onset_h {ONSET}, ±{DISP['uncertainty_h']} j)")
say(f"Input  : rentang {args.input_range}; cara potong {', '.join(crops)}")

rows: list[dict] = []
results: dict[str, dict[str, list[dict]]] = {}
for m in models:
    labels = m["labels"]
    spoiled = next((labels.index(n) for n in SPOILED_NAMES if n in labels), -1)
    notes: list[str] = []
    res_m: dict[str, list[dict]] = {}
    for c in crops:
        x = np.stack([to_range(crop_resize(a, b[c], m["size"])) for a, b in zip(arrays, boxes)])
        probs, t_hat = split_outputs(m["predict"](x), notes)
        if probs.shape[1] != len(labels):
            fail(f"{m['name']}: model punya {probs.shape[1]} kelas, labels berisi {len(labels)}: {labels}")
        res_c = []
        for i, p in enumerate(files):
            a = assess(probs[i], None if t_hat is None else float(t_hat[i]), quality[c][i], spoiled)
            a["prediksi"] = labels[a["kelas_idx"]]
            a["label_benar"] = truth.get(p.name, "")
            a["benar"] = "" if not a["label_benar"] else int(a["prediksi"] == a["label_benar"])
            res_c.append(a)
            row = {"model": m["name"], "no": i + 1, "file": p.name, "cara_potong": c, "label_benar": a["label_benar"],
                   "prediksi": a["prediksi"], "benar": a["benar"]}
            row.update({f"p_{lb}": round(float(probs[i, j]), 4) for j, lb in enumerate(labels)})
            row.update({k: a[k] for k in ("keyakinan", "tingkat", "status", "t_jam", "persen", "sisa_jam",
                                          "petunjuk", "frac_daging")})
            rows.append(row)
        res_m[c] = res_c
    results[m["name"]] = res_m

    say()
    say(f"=== Model: {m['name']} ===")
    say(f"    {m['kind']}; input {m['size']}×{m['size']}; labels {labels}; output waktu: "
        f"{'ada' if any(r['t_jam'] != '' for r in res_m[crops[0]]) else 'tidak ada'}")
    for n_ in sorted(set(notes)):
        say(f"    catatan: {n_}")
    for c in crops:
        rc = res_m[c]
        lab = [r for r in rc if r["label_benar"]]
        line = f"  {c:11s}:"
        if lab:
            k = sum(r["benar"] for r in lab)
            lo, hi = wilson(k, len(lab))
            line += f" benar {k}/{len(lab)} ({100 * k / len(lab):.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)"
            if spoiled >= 0 and "segar" in labels:
                pos = [r for r in lab if r["label_benar"] == labels[spoiled]]
                neg = [r for r in lab if r["label_benar"] == "segar"]
                if pos:
                    ff = sum(r["prediksi"] == "segar" for r in pos)
                    line += f" | busuk dibilang segar (false-fresh) {ff}/{len(pos)}"
                else:
                    line += " | false-fresh: tidak terukur (tak ada foto tidak_segar)"
                if neg:
                    fa = sum(r["prediksi"] != "segar" for r in neg)
                    line += f" | segar dibilang tidak segar {fa}/{len(neg)}"
        else:
            cnt = {}
            for r in rc:
                cnt[r["prediksi"]] = cnt.get(r["prediksi"], 0) + 1
            line += f" prediksi {cnt} (tanpa label benar)"
        say(line)
        st, hint = {}, {}
        for r in rc:
            st[r["status"]] = st.get(r["status"], 0) + 1
            for h in r["petunjuk"].split("+"):
                hint[h] = hint.get(h, 0) + 1
        say(f"               semua foto → status {st} | petunjuk kualitas {hint}")
        if lab and len({r["label_benar"] for r in lab}) > 1:
            say("               matriks (baris = benar, kolom = prediksi):")
            say("               " + " " * 12 + "".join(f"{lb:>13s}" for lb in labels))
            for tl in labels:
                say("               " + f"{tl:12s}" + "".join(
                    f"{sum(r['label_benar'] == tl and r['prediksi'] == pl for r in lab):13d}" for pl in labels))
    if len(crops) > 1:
        unstable = [i + 1 for i in range(len(files)) if len({res_m[c][i]["prediksi"] for c in crops}) > 1]
        say(f"  kelas berubah antar cara potong: {len(unstable)}/{len(files)} foto {unstable if unstable else ''}")

if truth and len(set(truth.values())) == 1:
    say()
    say("PERHATIAN: semua foto berlabel sama → hanya satu jenis kesalahan yang terukur. Model yang selalu menjawab "
        f"'{next(iter(truth.values()))}' akan tampak 100% benar.")
say("Catatan: kotak_live = tiruan dari foto diam; kamera live asli memakai frame ±640×480 + penghalusan label.")

fields: list[str] = []
for r in rows:
    fields += [k for k in r if k not in fields]
with open(out / "prediksi.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
(out / "ringkasan.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

# Lembar visual per model: foto + kotak potong, lalu crop tiap cara potong dengan hasilnya
if not args.no_sheet:
    def font(size: int, bold: bool = False):
        for f in (f"C:/Windows/Fonts/segoeui{'b' if bold else ''}.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
        return ImageFont.load_default()
    f_bold, f_txt = font(14, True), font(12)
    col = {"galeri": (120, 120, 120), "kotak_live": (23, 87, 172), "roi_daging": (0, 160, 80)}
    T, TH, PER = 200, 300, 2
    thumb_w = int(TH * 0.62)
    pane_w, pane_h = thumb_w + len(crops) * (T + 6) + 12, TH + 8
    for mi, m in enumerate(models):
        res_m = results[m["name"]]
        n_rows = (len(files) + PER - 1) // PER
        sheet = Image.new("RGB", (PER * pane_w + 8, n_rows * pane_h + 8), "white")
        dr = ImageDraw.Draw(sheet)
        for i in range(len(files)):
            ox, oy = 6 + (i % PER) * pane_w, 6 + (i // PER) * pane_h
            im = images[i].copy()
            d2 = ImageDraw.Draw(im)
            for c in crops:
                x0, y0, s = boxes[i][c]
                d2.rectangle([x0, y0, x0 + s - 1, y0 + s - 1], outline=col[c], width=6)
            im.thumbnail((thumb_w, TH))
            sheet.paste(im, (ox, oy))
            dr.text((ox + 2, oy + 2), f"#{i + 1}", fill="yellow", font=f_bold, stroke_width=2, stroke_fill="black")
            for j, c in enumerate(crops):
                cx = ox + thumb_w + 6 + j * (T + 6)
                crop_img = Image.fromarray(crop_resize(arrays[i], boxes[i][c], T).clip(0, 255).astype(np.uint8))
                sheet.paste(crop_img, (cx, oy))
                dr.rectangle([cx, oy, cx + T - 1, oy + T - 1], outline=col[c], width=3)
                a = res_m[c][i]
                mark = "" if a["benar"] == "" else (" ✔" if a["benar"] else " ✘ SALAH")
                txt = (f"{c}{mark}\n{a['prediksi'].upper()} ({a['keyakinan']:.2f})\n{a['status']} · {a['tingkat']}\n"
                       f"{a['persen'] or '-'}% · {a['sisa_jam'] or '-'} j\npetunjuk: {a['petunjuk']}")
                dr.multiline_text((cx + 2, oy + T + 2), txt, fill="black", font=f_txt, spacing=0)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", m["name"])[-60:]
        sheet.save(out / f"visual_{mi + 1}_{safe}.jpg", quality=88)

print(f"\nHasil: {out.resolve()}\\prediksi.csv, ringkasan.txt" + ("" if args.no_sheet else ", visual_*.jpg"))
