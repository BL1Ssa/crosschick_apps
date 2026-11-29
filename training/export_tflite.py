"""Export model CrossChick v1.0 (2 output) ke TensorFlow Lite untuk C++/Android.

    python training/export_tflite.py --run-dir training/runs/final/final --quant fp16
    python training/export_tflite.py --run-dir training/runs/final/final --quant int8 --split final

- Selalu memakai backend Keras **TensorFlow** (model dilatih di backend torch; bobot .weights.h5 sama).
- Signature `serve`: input `image` [1,224,224,3] float32 0..255 → output `freshness_class` [1,2] (softmax,
  urutan labels.txt) dan `storage_h` [1,1] (t̂ jam). C++ harus mengambil output **per nama**, bukan indeks.
- Verifikasi: (1) Keras-TF vs TFLite, (2) prediksi saat training (backend torch, ref_predictions.npz) vs TFLite.
- Menulis juga labels.txt dan calibration.json (onset_h untuk FreshnessScorer).

Mode kuantisasi: none (float32) | fp16 (default, bobot float16) | dynamic (bobot int8) |
                 int8 (full integer, input/output uint8; representative = foto train split, mode roi).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

SIGNATURE = "serve"


def build_from_run(run_dir: Path):
    import config
    from mobilenetv4 import build_freshness_model
    meta = json.loads((run_dir / "training_meta.json").read_text(encoding="utf-8"))
    model, _ = build_freshness_model(dropout=meta["args"]["dropout"])
    model.load_weights(run_dir / "model.weights.h5")
    return model, meta, config


def convert(model, quant: str, rep_images: np.ndarray | None) -> bytes:
    import keras
    import tensorflow as tf
    from config import IMAGE_SIZE

    with tempfile.TemporaryDirectory() as tmp:
        saved = str(Path(tmp) / "saved_model")
        export = keras.export.ExportArchive()
        export.track(model)
        export.add_endpoint(
            name=SIGNATURE,
            fn=lambda image: model(image, training=False),
            input_signature=[tf.TensorSpec([1, IMAGE_SIZE, IMAGE_SIZE, 3], tf.float32, name="image")],
        )
        export.write_out(saved)
        conv = tf.lite.TFLiteConverter.from_saved_model(saved, signature_keys=[SIGNATURE])
        if quant == "fp16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif quant == "dynamic":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        elif quant == "int8":
            if rep_images is None:
                raise SystemExit("GAGAL: int8 butuh --split (representative dataset)")

            def rep():
                for img in rep_images:
                    yield {"image": img[None].astype(np.float32)}
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = rep
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            conv.inference_input_type = tf.uint8
            conv.inference_output_type = tf.uint8
        return conv.convert()


def tflite_predict(tflite_bytes: bytes, images: np.ndarray) -> dict[str, np.ndarray]:
    """Jalankan TFLite per gambar lewat signature runner; output didekuantisasi bila perlu."""
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    runner = interp.get_signature_runner(SIGNATURE)
    in_det = runner.get_input_details()["image"]
    out_det = runner.get_output_details()
    outs: dict[str, list] = {k: [] for k in out_det}
    for img in images:
        x = img[None].astype(np.float32)
        if in_det["dtype"] != np.float32:
            scale, zp = in_det["quantization"]
            x = np.clip(np.round(x / scale + zp), 0, 255).astype(in_det["dtype"])
        res = runner(image=x)
        for k, v in res.items():
            v = v[0]
            if out_det[k]["dtype"] != np.float32:
                scale, zp = out_det[k]["quantization"]
                v = (v.astype(np.float32) - zp) * scale
            outs[k].append(v)
    return {k: np.stack(v) for k, v in outs.items()}


UNCERTAINTY_H = 2.0      # ± jam rentang tampilan awal (≥ MAE LOSO 0,7–1,2 j; dipersempit setelah uji lapangan)
CONFIDENCE_HIGH = 0.80
CONFIDENCE_MID = 0.65


def write_calibration(out_dir: Path, config) -> dict:
    """labels.txt + calibration.json untuk aplikasi (C++ FreshnessScorer via Kotlin Calibration.parse).

    Nama kunci dibuat unik di seluruh file (CLI C++ membaca kunci datar)."""
    gate_file = config.DATASET_DIR / "quality_gate.json"
    if gate_file.exists():
        gate = json.loads(gate_file.read_text(encoding="utf-8"))["quality_gate"]
        gate_source = "dataset/quality_gate.json (training/calibrate_quality_gate.py)"
    else:
        print("PERINGATAN: dataset/quality_gate.json belum ada → ambang kualitas bawaan C++/Kotlin dipakai")
        gate, gate_source = {}, "bawaan aplikasi"
    (out_dir / config.LABELS_FILENAME).write_text("\n".join(config.CLASS_NAMES) + "\n", encoding="utf-8")
    calib = {
        "version": 2,
        "onset_h": config.ONSET_H,
        "onset_source": "rerata titik tengah [Good terakhir, Bad pertama] 5 sampel MD_CQE_2023 (labels_report.md)",
        "time_unit": "jam sejak foto pertama (kondisi data latih); kalibrasi ulang dengan uji lapangan",
        "percent_formula": "100 * clip(1 - storage_h / onset_h, 0, 1)",
        "remaining_formula": "max(0, onset_h - storage_h)",
        "outputs": {"class": config.OUTPUT_CLASS, "time": config.OUTPUT_TIME},
        "labels": list(config.CLASS_NAMES),
        "display": {
            "uncertainty_h": UNCERTAINTY_H,
            "confidence_high": CONFIDENCE_HIGH,
            "confidence_mid": CONFIDENCE_MID,
            "note": "rentang tampilan = t_hat ± uncertainty_h; tingkat keyakinan dari probabilitas kelas tertinggi",
        },
        "quality_gate": {**gate, "source": gate_source},
    }
    (out_dir / config.CALIBRATION_FILENAME).write_text(json.dumps(calib, indent=1, ensure_ascii=False),
                                                       encoding="utf-8")
    return calib


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--quant", default="fp16", help="none | fp16 | dynamic | int8 (boleh dipisah koma)")
    ap.add_argument("--split", default=None, help="split untuk representative dataset int8 (subset train)")
    ap.add_argument("--num-calib", type=int, default=300)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--calibration-only", action="store_true",
                    help="hanya menulis ulang labels.txt + calibration.json (tanpa konversi model)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.calibration_only:
        import config
        calib = write_calibration(out_dir, config)
        print(json.dumps({k: calib[k] for k in ("onset_h", "display", "quality_gate")}, indent=1, ensure_ascii=False))
        print(f"Kalibrasi ditulis: {out_dir}")
        return 0

    import keras_backend
    keras_backend.use("tensorflow")
    model, meta, config = build_from_run(run_dir)

    rep_images = None
    if args.split:
        import data_manifest as dm
        import evaluate as ev
        recs = ev.select(dm.load_records(config.DATASET_DIR), ev.load_split(args.split)["train"])
        rng = np.random.default_rng(0)
        pick = sorted(rng.choice(len(recs), min(args.num_calib, len(recs)), replace=False))
        rep_images = dm.eval_images([recs[i] for i in pick], "roi")

    ref = np.load(run_dir / "ref_predictions.npz")
    ref_x = ref["images"]
    keras_out = model.predict(ref_x, verbose=0)
    report = {"run": str(run_dir), "exports": {}}
    for quant in [q.strip() for q in args.quant.split(",") if q.strip()]:
        tfl = convert(model, quant, rep_images)
        name = f"{config.TFLITE_BASENAME}{'' if quant == 'none' else '_' + quant}.tflite"
        (out_dir / name).write_bytes(tfl)
        t = tflite_predict(tfl, ref_x)
        chk = {
            "size_mb": round(len(tfl) / 1e6, 3),
            "max_abs_diff_probs_vs_keras_tf": float(np.abs(t[config.OUTPUT_CLASS] - keras_out[config.OUTPUT_CLASS]).max()),
            "max_abs_diff_hours_vs_keras_tf": float(np.abs(t[config.OUTPUT_TIME] - keras_out[config.OUTPUT_TIME]).max()),
            "max_abs_diff_probs_vs_torch_train": float(np.abs(t[config.OUTPUT_CLASS] - ref["probs"]).max()),
            "max_abs_diff_hours_vs_torch_train": float(np.abs(t[config.OUTPUT_TIME] - ref["storage_h"]).max()),
            "argmax_agreement_vs_torch_train": float((t[config.OUTPUT_CLASS].argmax(1) == ref["probs"].argmax(1)).mean()),
        }
        report["exports"][name] = chk
        print(f"{name}: {chk['size_mb']} MB | Δprob vs torch {chk['max_abs_diff_probs_vs_torch_train']:.4f} | "
              f"Δjam vs torch {chk['max_abs_diff_hours_vs_torch_train']:.3f} | argmax sama "
              f"{chk['argmax_agreement_vs_torch_train'] * 100:.0f}%", flush=True)

    write_calibration(out_dir, config)
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Export selesai: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
