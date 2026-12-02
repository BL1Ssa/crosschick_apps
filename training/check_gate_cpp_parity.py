"""Tahap C6 — uji kesamaan C++ (kode aplikasi) vs Python TFLite untuk gerbang `is_chicken` + model kesegaran.

    training/.venv/Scripts/python.exe training/check_gate_cpp_parity.py [--cli build/Release/classify_image.exe]

Prasyarat: CLI desktop sudah dibangun (docs/02_inference_cpp.md) dan aset aplikasi sudah disalin
(scripts/copy_model_to_android.ps1). Model, labels, dan calibration.json dibaca dari android/app/src/main/assets,
jadi yang diuji = file yang benar-benar masuk APK.

Cara uji: view dasar (sama dengan export_gate_tflite.render_base) disimpan sebagai PNG 224×224 (lossless). CLI
membaca PNG itu tanpa --roi → center-crop 224 → resize 224→224 (identitas pada bilinear half-pixel), jadi input C++
= input Python bit-per-bit. Yang dibandingkan:
  1. chicken_logit C++ vs Python (tf.lite.Interpreter, model gerbang yang sama) + keputusan pada gate_min_logit;
  2. probabilitas kelas & t̂ model kesegaran C++ vs Python (memastikan refactor C++ tidak mengubah jalur lama);
  3. fraksi piksel daging C++ vs train_gate.meat_fraction;
  4. status akhir aplikasi (warna + gerbang) untuk 42 foto WA × 2 potongan.
Tidak mengubah file aplikasi. Hasil: training/runs/G1_gate/cpp_parity/{parity_report.json, parity_report.md}.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from export_gate_tflite import GATE_DIR, render_base  # noqa: E402  (backend Keras TF)
from export_tflite import tflite_predict  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "android" / "app" / "src" / "main" / "assets"
OUT = GATE_DIR / "cpp_parity"

RE_LOGIT = re.compile(r"chicken_logit (-?[\d.]+|nan|-?inf) \(ambang (-?[\d.]+|-?inf)\) -> (\w+) \| ([\d.]+) ms")
RE_PROB = re.compile(r"^\s+- (\S+)\s+([\d.]+)%$", re.M)
RE_THAT = re.compile(r"t_hat\s+: (-?[\d.]+) jam")
RE_MEAT = re.compile(r"daging ([\d.]+)")
RE_STATUS = re.compile(r"Status\s+: (.+)")
RE_BENCH = re.compile(r"Benchmark\s+: \d+ run, rata-rata ([\d.]+) ms")
RE_BENCH_GATE = re.compile(r"Bench gate : \d+ run, rata-rata ([\d.]+) ms")


def meat_fraction(img: np.ndarray) -> float:
    """Salinan train_gate.meat_fraction (tidak di-import: train_gate mengganti backend Keras saat di-import)."""
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-8), 0)
    dd = np.maximum(d, 1e-8)
    h = np.where(mx == r, 60 * ((g - b) / dd), np.where(mx == g, 60 * ((b - r) / dd + 2), 60 * ((r - g) / dd + 4)))
    h = np.where(h < 0, h + 360, h)
    return float(((d > 0) & ((h <= 50) | (h >= 320)) & (s >= 0.14) & (mx >= 0.10)).mean())


def pick_views(views: list[dict], n_pos_per_source: int, n_neg_per_cat: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    idx = [i for i, v in enumerate(views) if v["kind"] == "wa"]
    groups: dict[tuple, list[int]] = {}
    for i, v in enumerate(views):
        if v["view"] == "base" and v["kind"] in ("pos", "neg"):
            groups.setdefault((v["kind"], v["label"]), []).append(i)
    for (kind, _), ii in sorted(groups.items()):
        k = n_pos_per_source if kind == "pos" else n_neg_per_cat
        idx += [int(x) for x in rng.choice(ii, min(k, len(ii)), replace=False)]
    return idx


def run_cli(cli: Path, png: Path, bench: int = 0) -> str:
    cmd = [str(cli), str(ASSETS / "freshness_model.tflite"), str(ASSETS / "labels.txt"), str(png),
           "--calibration", str(ASSETS / "calibration.json"), "--gate", str(ASSETS / "chicken_gate.tflite"),
           "--threads", "4"]
    if bench:
        cmd += ["--bench", str(bench)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"CLI gagal ({png.name}): {r.stderr.strip()}")
    return r.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", type=Path, default=REPO / "build" / "Release" / "classify_image.exe")
    ap.add_argument("--n-pos-per-source", type=int, default=20)
    ap.add_argument("--n-neg-per-cat", type=int, default=5)
    ap.add_argument("--bench", type=int, default=50, help="run benchmark CLI pada 1 gambar (0 = lewati)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.cli.exists():
        print(f"CLI tidak ditemukan: {args.cli} (bangun dulu, lihat docs/02_inference_cpp.md)")
        return 1

    cal = json.loads((ASSETS / "calibration.json").read_text(encoding="utf-8"))
    thr = float(cal["gate"]["gate_min_logit"])
    labels = (ASSETS / "labels.txt").read_text(encoding="utf-8").split()
    views = json.loads((GATE_DIR / "views.json").read_text(encoding="utf-8"))
    sel = pick_views(views, args.n_pos_per_source, args.n_neg_per_cat, args.seed)
    print(f"{len(sel)} view (WA {sum(views[i]['kind'] == 'wa' for i in sel)}); ambang gate {thr}", flush=True)

    png_dir = OUT / "png"
    png_dir.mkdir(parents=True, exist_ok=True)
    imgs = np.stack([render_base(views[i]) for i in sel])
    pngs = []
    for k, img in enumerate(imgs):
        p = png_dir / f"{k:04d}.png"
        Image.fromarray(img).save(p)
        pngs.append(p)

    py_gate = tflite_predict((ASSETS / "chicken_gate.tflite").read_bytes(), imgs)["chicken_logit"][:, 0]
    py_fresh = tflite_predict((ASSETS / "freshness_model.tflite").read_bytes(), imgs)
    py_meat = np.array([meat_fraction(im) for im in imgs])

    rows = []
    for k, p in enumerate(pngs):
        out = run_cli(args.cli, p)
        m = RE_LOGIT.search(out)
        if not m:
            raise RuntimeError(f"Baris gerbang tidak ditemukan di output CLI ({p.name}):\n{out}")
        probs = {name: float(v) / 100 for name, v in RE_PROB.findall(out)}
        v = views[sel[k]]
        rows.append({
            "png": p.name, "kind": v["kind"], "label": v.get("label"), "view": v["view"], "path": v["path"],
            "cpp_logit": float(m.group(1)), "py_logit": float(py_gate[k]),
            "cpp_lolos_gate": m.group(3) == "lolos", "py_lolos_gate": bool(py_gate[k] >= thr),
            "cpp_probs": [probs[n] for n in labels], "py_probs": [float(x) for x in py_fresh["freshness_class"][k]],
            "cpp_t": float(RE_THAT.search(out).group(1)), "py_t": float(py_fresh["storage_h"][k][0]),
            "cpp_meat": float(RE_MEAT.search(out).group(1)), "py_meat": float(py_meat[k]),
            "status": RE_STATUS.search(out).group(1).strip(),
        })
        if (k + 1) % 50 == 0:
            print(f"  CLI {k + 1}/{len(pngs)}", flush=True)

    d_logit = np.array([abs(r["cpp_logit"] - r["py_logit"]) for r in rows])
    d_prob = np.array([max(abs(a - b) for a, b in zip(r["cpp_probs"], r["py_probs"])) for r in rows])
    d_t = np.array([abs(r["cpp_t"] - r["py_t"]) for r in rows])
    d_meat = np.array([abs(r["cpp_meat"] - r["py_meat"]) for r in rows])
    same_gate = np.array([r["cpp_lolos_gate"] == r["py_lolos_gate"] for r in rows])
    wa = {vw: [r for r in rows if r["kind"] == "wa" and r["view"] == vw] for vw in ("galeri", "kotak_live")}
    rep = {
        "n": len(rows), "gate_min_logit": thr, "cli": str(args.cli),
        "max_abs_logit": float(d_logit.max()), "gate_decision_agreement": float(same_gate.mean()),
        "max_abs_prob": float(d_prob.max()), "max_abs_t_hat": float(d_t.max()), "max_abs_meat_fraction": float(d_meat.max()),
        "wa_lolos_aplikasi": {vw: float(np.mean([not r["status"].startswith("BUKAN") for r in rr])) for vw, rr in wa.items()},
        "wa_n": {vw: len(rr) for vw, rr in wa.items()},
        "per_kelompok_lolos_gate_cpp": {},
    }
    for r in rows:
        key = f"{r['kind']}:{r['label'] if r['kind'] != 'wa' else r['view']}"
        rep["per_kelompok_lolos_gate_cpp"].setdefault(key, []).append(r["cpp_lolos_gate"])
    rep["per_kelompok_lolos_gate_cpp"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(rep["per_kelompok_lolos_gate_cpp"].items())}
    if args.bench:
        out = run_cli(args.cli, pngs[0], bench=args.bench)
        rep["bench_cli_desktop_ms"] = {"kesegaran": float(RE_BENCH.search(out).group(1)),
                                       "gerbang": float(RE_BENCH_GATE.search(out).group(1))}

    (OUT / "parity_report.json").write_text(json.dumps({"ringkasan": rep, "baris": rows}, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
    lines = [
        "# Uji kesamaan C++ vs Python — gerbang `is_chicken` + model kesegaran (C6)", "",
        f"{rep['n']} gambar 224 px (PNG lossless; WA {sum(rep['wa_n'].values())}, ayam India & negatif per kelompok). "
        f"Model & kalibrasi = isi `android/app/src/main/assets`. Ambang gerbang {thr}.", "",
        "| Besaran | Selisih maks C++ vs Python |", "|---|---|",
        f"| chicken_logit | {rep['max_abs_logit']:.5f} |",
        f"| keputusan gerbang sama | {rep['gate_decision_agreement']:.2%} |",
        f"| probabilitas kelas | {rep['max_abs_prob']:.5f} (CLI mencetak 2 desimal %) |",
        f"| t̂ (jam) | {rep['max_abs_t_hat']:.3f} (CLI mencetak 2 desimal) |",
        f"| fraksi piksel daging | {rep['max_abs_meat_fraction']:.4f} (CLI mencetak 3 desimal) |", "",
        "Status akhir aplikasi (aturan warna + gerbang) pada foto WA: " + ", ".join(
            f"{vw} {v:.1%} lolos (n={rep['wa_n'][vw]})" for vw, v in rep["wa_lolos_aplikasi"].items()) + ".", "",
        "Lolos gerbang (C++) per kelompok: " + ", ".join(f"{k} {v}" for k, v in rep["per_kelompok_lolos_gate_cpp"].items()) + ".",
    ]
    if "bench_cli_desktop_ms" in rep:
        b = rep["bench_cli_desktop_ms"]
        lines += ["", f"Benchmark CLI desktop (4 thread, {args.bench} run, termasuk pra-proses): kesegaran {b['kesegaran']:.2f} ms, "
                      f"gerbang {b['gerbang']:.2f} ms. Angka A31 tetap harus diukur di HP (baris waktu di halaman hasil)."]
    (OUT / "parity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
