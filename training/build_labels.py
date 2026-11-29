"""Bangun skema label CrossChick v1.0 dari inventaris dataset publik (tanpa menyentuh gambar).

Input : <dataset>/manifest_raw.csv      (hasil inventaris EXIF dari dataset/raw/)
Output: <out>/manifest_labels.csv       (1 baris per foto; default <out> = <dataset>)
        <out>/labels_report.md          (ringkasan + aturan derivasi + peringatan)

Skema (lihat CLAUDE.md §7.6):
- freshness_class : segar / tidak_segar, dari label pembuat dataset (Good/Bad), semua sumber.
- storage_h       : jam sejak foto pertama sampel (EXIF DateTimeOriginal), hanya MD_CQE_2023.
- onset_*_h       : interval awal "tidak segar" per sampel MD_CQE ([Good terakhir, Bad pertama], titik tengah).
  Persentase & sisa jam TIDAK disimpan di sini: dihitung di C++ FreshnessScorer dari t̂ dan onset_h.
- group_id        : unit independen untuk split (sampel / burst / klaster waktu). Satu grup tidak boleh
                    muncul di train dan test sekaligus.
- is_duplicate    : SHA-256 identik di sumber yang sama; salinan yang dipertahankan dipilih secara deterministik.

Pemakaian:  python -I training/build_labels.py [--dataset-dir dataset] [--out-dir DIR] [--cluster-gap-s 60]
Hanya pustaka standar. Idempoten: input sama -> output byte-identik.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CLASS_MAP = {"Good": "segar", "Bad": "tidak_segar"}
TIER = {
    "MD_CQE_2023": "A_timeseries",
    "MD_CBR_2026": "B_author",
    "MD_CGB_2025": "C_author_burst",
}
TIME_SOURCE = "MD_CQE_2023"  # satu-satunya sumber dengan sumbu waktu (CLAUDE.md §7.2)
FN_MISMATCH_S = 120          # selisih nama file vs EXIF yang dianggap "nama file sudah diubah"
BURST_RE = re.compile(r"^(IMG_\d{8}_\d{9})_BURST")
EXIF_FMT = "%Y:%m:%d %H:%M:%S"
FN_FMT = "%Y-%m-%d %H:%M:%S"

OUT_COLUMNS = [
    "image_id", "source_key", "local_path", "sha256", "label_original", "freshness_class", "label_tier",
    "capture_time", "sample_id", "group_id", "storage_h", "onset_lo_h", "onset_hi_h", "onset_h",
    "time_target_mask", "time_censor", "is_duplicate", "dup_of", "exclude", "exclude_reason",
    "camera_model", "exif_orientation", "width", "height",
]


def fail(msg: str) -> None:
    raise SystemExit(f"GAGAL: {msg}")


def parse_exif_time(row: dict) -> datetime:
    raw = row["exif_datetime_original"].strip()
    if not raw:
        fail(f"EXIF DateTimeOriginal kosong: {row['local_path']}")
    return datetime.strptime(raw, EXIF_FMT)


def filename_mismatch_s(row: dict, t: datetime) -> float:
    """Selisih (detik) antara jam di nama file dan EXIF; inf bila nama file tidak berisi jam."""
    if not row["filename_datetime"]:
        return float("inf")
    return abs((datetime.strptime(row["filename_datetime"], FN_FMT) - t).total_seconds())


def time_clusters(rows: list[dict], gap_s: int) -> dict[str, int]:
    """Klaster waktu berurutan: jeda > gap_s detik memulai klaster baru. Return local_path -> indeks klaster."""
    ordered = sorted(rows, key=lambda r: (r["_t"], r["local_path"]))
    out, idx, prev = {}, 0, None
    for r in ordered:
        if prev is not None and (r["_t"] - prev).total_seconds() > gap_s:
            idx += 1
        out[r["local_path"]] = idx
        prev = r["_t"]
    return out


def hours(a: datetime, b: datetime) -> float:
    return round((a - b).total_seconds() / 3600.0, 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"))
    ap.add_argument("--out-dir", default=None, help="folder output (default: sama dengan --dataset-dir)")
    ap.add_argument("--cluster-gap-s", type=int, default=60,
                    help="jeda (detik) pemisah klaster waktu untuk grup MD_CBR & foto non-burst MD_CGB")
    args = ap.parse_args()

    ds = Path(args.dataset_dir)
    out_dir = Path(args.out_dir) if args.out_dir else ds
    out_dir.mkdir(parents=True, exist_ok=True)
    src_csv = ds / "manifest_raw.csv"
    if not src_csv.exists():
        fail(f"{src_csv} tidak ditemukan — jalankan inventaris dulu.")
    raw_bytes = src_csv.read_bytes()
    rows = list(csv.DictReader(raw_bytes.decode("utf-8").splitlines()))
    if not rows:
        fail("manifest_raw.csv kosong.")

    unknown = {r["source_key"] for r in rows} - set(TIER)
    if unknown:
        fail(f"source_key tidak dikenal: {sorted(unknown)}")
    for r in rows:
        if r["label_original"] not in CLASS_MAP:
            fail(f"label_original tidak dikenal '{r['label_original']}': {r['local_path']}")
        r["_t"] = parse_exif_time(r)
        r["_mismatch"] = filename_mismatch_s(r, r["_t"])

    # ---- 1) Duplikat SHA-256 per sumber (deterministik) -------------------------------------------
    by_sha: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_sha[(r["source_key"], r["sha256"])].append(r)
    dup_pairs = []
    for (src, sha), grp in sorted(by_sha.items()):
        # Prioritas simpan: nama file konsisten dengan EXIF -> nama file terpendek -> path leksikografis.
        grp.sort(key=lambda r: (r["_mismatch"] > FN_MISMATCH_S, len(r["orig_filename"]), r["local_path"]))
        keep = grp[0]
        keep["_image_id"] = f"{src}_{sha[:12]}"
        keep["_dup_of"] = ""
        for i, d in enumerate(grp[1:], 1):
            d["_image_id"] = f"{src}_{sha[:12]}_d{i}"
            d["_dup_of"] = keep["_image_id"]
            dup_pairs.append((keep, d))
    sha_sources: dict[str, set] = defaultdict(set)
    for r in rows:
        sha_sources[r["sha256"]].add(r["source_key"])
    cross_src = [s for s, srcs in sha_sources.items() if len(srcs) > 1]
    if cross_src:
        fail(f"Ada file identik lintas sumber ({len(cross_src)}) — periksa manual sebelum melanjutkan.")

    # ---- 2) Grup untuk split ----------------------------------------------------------------------
    for src in TIER:
        srows = [r for r in rows if r["source_key"] == src]
        if src == TIME_SOURCE:
            for r in srows:
                if not r["sample_id"]:
                    fail(f"sample_id kosong di {src}: {r['local_path']}")
                r["_group"] = f"{src}:sampel_{r['sample_id']}"
        elif src == "MD_CGB_2025":
            non_burst = [r for r in srows if not BURST_RE.match(r["orig_filename"])]
            cl = time_clusters(non_burst, args.cluster_gap_s) if non_burst else {}
            for r in srows:
                m = BURST_RE.match(r["orig_filename"])
                r["_group"] = f"{src}:burst_{m.group(1)}" if m else f"{src}:waktu_{cl[r['local_path']]:02d}"
        else:  # MD_CBR_2026
            cl = time_clusters(srows, args.cluster_gap_s)
            for r in srows:
                r["_group"] = f"{src}:waktu_{cl[r['local_path']]:02d}"

    # ---- 3) Sumbu waktu MD_CQE (EXIF; duplikat tidak dipakai untuk menentukan t0/onset) -------------
    onset_by_sample: dict[str, dict] = {}
    cqe = [r for r in rows if r["source_key"] == TIME_SOURCE]
    for sample in sorted({r["sample_id"] for r in cqe}):
        s_all = [r for r in cqe if r["sample_id"] == sample]
        s_keep = [r for r in s_all if not r["_dup_of"]]
        t0 = min(r["_t"] for r in s_keep)
        good = [r["_t"] for r in s_keep if r["label_original"] == "Good"]
        bad = [r["_t"] for r in s_keep if r["label_original"] == "Bad"]
        if not good or not bad:
            fail(f"Sampel {sample} tidak punya kedua kelas — onset tidak dapat ditentukan.")
        lo, hi = hours(max(good), t0), hours(min(bad), t0)
        if not lo < hi:
            fail(f"Sampel {sample}: Good terakhir ({lo} j) tidak lebih awal dari Bad pertama ({hi} j).")
        onset_by_sample[sample] = {
            "t0": t0, "lo": lo, "hi": hi, "mid": round((lo + hi) / 2, 4),
            "n": len(s_keep), "max_h": hours(max(r["_t"] for r in s_keep), t0),
        }
        for r in s_all:
            r["_storage_h"] = hours(r["_t"], t0)

    # ---- 4) Baris output ---------------------------------------------------------------------------
    out_rows = []
    for r in sorted(rows, key=lambda r: (r["source_key"], r["local_path"])):
        is_time = r["source_key"] == TIME_SOURCE
        cls = CLASS_MAP[r["label_original"]]
        o = onset_by_sample.get(r["sample_id"]) if is_time else None
        out_rows.append({
            "image_id": r["_image_id"],
            "source_key": r["source_key"],
            "local_path": r["local_path"],
            "sha256": r["sha256"],
            "label_original": r["label_original"],
            "freshness_class": cls,
            "label_tier": TIER[r["source_key"]],
            "capture_time": r["_t"].strftime(FN_FMT),
            "sample_id": r["sample_id"] if is_time else "",
            "group_id": r["_group"],
            "storage_h": f'{r["_storage_h"]:.4f}' if is_time else "",
            "onset_lo_h": f'{o["lo"]:.4f}' if o else "",
            "onset_hi_h": f'{o["hi"]:.4f}' if o else "",
            "onset_h": f'{o["mid"]:.4f}' if o else "",
            "time_target_mask": 1 if is_time else 0,
            "time_censor": "exact" if is_time else ("before_onset" if cls == "segar" else "after_onset"),
            "is_duplicate": 1 if r["_dup_of"] else 0,
            "dup_of": r["_dup_of"],
            "exclude": 1 if r["_dup_of"] else 0,
            "exclude_reason": "duplikat_sha256" if r["_dup_of"] else "",
            "camera_model": r["exif_model"],
            "exif_orientation": r["exif_orientation"],
            "width": r["width"],
            "height": r["height"],
            "_orig_folder": r["orig_folder"],
        })

    # ---- 5) Validasi -------------------------------------------------------------------------------
    if len(out_rows) != len(rows):
        fail("Jumlah baris output tidak sama dengan input.")
    if len({o["image_id"] for o in out_rows}) != len(out_rows):
        fail("image_id tidak unik.")
    group_src: dict[str, set] = defaultdict(set)
    for o in out_rows:
        group_src[o["group_id"]].add(o["source_key"])
    if any(len(s) > 1 for s in group_src.values()):
        fail("Ada group_id yang dipakai lebih dari satu sumber.")
    for o in out_rows:
        if o["source_key"] == TIME_SOURCE and not o["exclude"]:
            t, lo, hi = float(o["storage_h"]), float(o["onset_lo_h"]), float(o["onset_hi_h"])
            if o["freshness_class"] == "tidak_segar" and t < hi:
                fail(f"tidak_segar sebelum onset_hi: {o['local_path']}")
            if o["freshness_class"] == "segar" and t > lo:
                fail(f"segar setelah onset_lo: {o['local_path']}")

    out_csv = out_dir / "manifest_labels.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)

    write_report(out_dir / "labels_report.md", out_rows, onset_by_sample, dup_pairs, args,
                 hashlib.sha256(raw_bytes).hexdigest())
    kept = sum(1 for o in out_rows if not o["exclude"])
    print(f"OK: {len(out_rows)} baris -> {out_csv} (dipakai {kept}, duplikat {len(out_rows) - kept})")
    return 0


def write_report(path: Path, out_rows, onset_by_sample, dup_pairs, args, input_sha: str) -> None:
    L: list[str] = []
    add = L.append
    add("# Laporan Label CrossChick v1.0")
    add("")
    add("Dibuat oleh `training/build_labels.py` dari `manifest_raw.csv` "
        f"(SHA-256 `{input_sha[:16]}…`). Gambar di `raw/` tidak diubah.")
    add("")
    add("## 1. Jumlah per sumber × kelas")
    add("")
    add("| Sumber | Tier | segar | tidak_segar | Total | Duplikat (exclude) | Dipakai |")
    add("|---|---|---|---|---|---|---|")
    for src in TIER:
        s = [o for o in out_rows if o["source_key"] == src]
        seg = sum(o["freshness_class"] == "segar" for o in s)
        dup = sum(o["exclude"] for o in s)
        add(f"| `{src}` | {TIER[src]} | {seg} | {len(s) - seg} | {len(s)} | {dup} | {len(s) - dup} |")
    add("")
    add("Setelah duplikat dibuang (dipakai):")
    add("")
    add("| Sumber | segar | tidak_segar |")
    add("|---|---|---|")
    for src in TIER:
        s = [o for o in out_rows if o["source_key"] == src and not o["exclude"]]
        seg = sum(o["freshness_class"] == "segar" for o in s)
        add(f"| `{src}` | {seg} | {len(s) - seg} |")
    add("")

    add("## 2. Grup untuk split (unit independen)")
    add("")
    add(f"Parameter klaster waktu: jeda > **{args.cluster_gap_s} detik** memulai klaster baru.")
    add("")
    add("| Sumber | Dasar grup | Jumlah grup | Grup 1 kelas | Grup 2 kelas | Ukuran grup (min / median / maks) |")
    add("|---|---|---|---|---|---|")
    basis = {"MD_CQE_2023": "sampel A–E", "MD_CBR_2026": "klaster waktu",
             "MD_CGB_2025": "ID burst (+ klaster waktu untuk foto non-burst)"}
    for src in TIER:
        g: dict[str, list] = defaultdict(list)
        for o in out_rows:
            if o["source_key"] == src and not o["exclude"]:
                g[o["group_id"]].append(o["freshness_class"])
        sizes = sorted(len(v) for v in g.values())
        mixed = sum(len(set(v)) > 1 for v in g.values())
        add(f"| `{src}` | {basis[src]} | {len(g)} | {len(g) - mixed} | {mixed} | "
            f"{sizes[0]} / {sizes[len(sizes) // 2]} / {sizes[-1]} |")
    add("")

    add("## 3. Sumbu waktu `MD_CQE_2023` (EXIF DateTimeOriginal)")
    add("")
    add("`storage_h` = jam sejak foto pertama sampel. `onset` = interval awal \"tidak segar\" = "
        "[foto Good terakhir, foto Bad pertama]; `onset_h` = titik tengahnya.")
    add("")
    add("| Sampel | Foto (dipakai) | t0 (EXIF) | storage_h maks | onset_lo_h | onset_hi_h | onset_h | Lebar interval (j) |")
    add("|---|---|---|---|---|---|---|---|")
    for s, o in sorted(onset_by_sample.items()):
        add(f"| {s} | {o['n']} | {o['t0'].strftime('%Y-%m-%d %H:%M:%S')} | {o['max_h']:.2f} | "
            f"{o['lo']:.2f} | {o['hi']:.2f} | {o['mid']:.2f} | {o['hi'] - o['lo']:.2f} |")
    mids = [o["mid"] for o in onset_by_sample.values()]
    add("")
    add(f"Rerata `onset_h` = **{sum(mids) / len(mids):.2f} jam** (nilai awal `calibration.json`; dikalibrasi ulang "
        "dengan uji lapangan). Lebar interval adalah ketidakpastian label: pembuat dataset tidak memotret di "
        "antara dua titik itu.")
    add("")

    add("## 4. Duplikat (SHA-256 identik dalam sumber yang sama)")
    add("")
    add(f"Total **{len(dup_pairs)}** salinan ditandai `exclude=1`. Aturan simpan: nama file konsisten dengan EXIF "
        f"(selisih ≤ {FN_MISMATCH_S} s) → nama file terpendek → path leksikografis.")
    add("")
    by_folder = Counter((d["source_key"], d["orig_folder"]) for _, d in dup_pairs)
    add("| Sumber | Folder salinan yang dibuang | Jumlah |")
    add("|---|---|---|")
    for (src, folder), n in sorted(by_folder.items()):
        add(f"| `{src}` | `{folder}` | {n} |")
    add("")

    add("## 5. Peringatan untuk preprocessing & evaluasi")
    add("")
    add("- **`MD_CBR_2026`: kelas = sesi pemotretan** (Good 5 & 6 Des 2025, Bad 8 Des 2025). Model dapat membedakan "
        "kelas dari latar/cahaya hari itu. Evaluasi di dalam sumber ini tidak dapat memisahkan efek kesegaran dari "
        "efek sesi → wajib uji latar saja + LODO.")
    add("- **Latar (kertas & meja) berbeda antar kelas/waktu di ketiga sumber** → ROI di sekitar daging sangat "
        "disarankan (rekomendasi preprocessing B.2 #4).")
    # Ukuran asli vivo 1917 = 4000×3000 (lanskap) atau 3000×4000 (potret); selain itu = sudah di-crop.
    cropped = [o for o in out_rows if o["source_key"] == TIME_SOURCE and {o["width"], o["height"]} != {"4000", "3000"}]
    if cropped:
        folders = sorted({o["_orig_folder"].split("/")[1] for o in cropped})
        add(f"- **{len(cropped)} foto `MD_CQE_2023` sudah di-crop manual oleh pembuat** (resolusi tidak standar, tag "
            f"Orientation = `0`), di folder waktu: {', '.join(f'`{x}`' for x in folders)}. Framing-nya lebih rapat "
            "dari foto lain.")
    hdr = [o for o in out_rows if o["source_key"] == "MD_CGB_2025" and ":waktu_" in o["group_id"]]
    if hdr:
        add(f"- **{len(hdr)} foto `MD_CGB_2025` bukan burst** (mode HDR, resolusi berbeda) → digrupkan per klaster waktu.")
    add("- `storage_h` = jam sejak foto pertama, **bukan sejak ayam dipotong** (waktu potong tidak dilaporkan). "
        "Suhu ruang tidak dilaporkan. Klaim persen/sisa jam hanya berlaku untuk kondisi serupa data latih sampai "
        "dikalibrasi uji lapangan.")
    add("- Label kelas = label pembuat dataset, **tidak divalidasi laboratorium**.")
    add("")

    add("## 6. Kolom `manifest_labels.csv`")
    add("")
    add("`" + "`, `".join(OUT_COLUMNS) + "`")
    add("")
    add("- `time_target_mask=1` hanya untuk `MD_CQE_2023` (target regresi tersedia).")
    add("- `time_censor`: `exact` (MD_CQE), `before_onset` (segar sumber lain), `after_onset` (tidak_segar sumber "
        "lain) — untuk opsi loss tersensor nanti.")
    add("- Persentase & sisa jam **tidak** disimpan: dihitung di C++ `FreshnessScorer` = "
        "100·clip(1 − t̂/onset_h, 0, 1) dan max(0, onset_h − t̂).")
    add("")
    path.write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
