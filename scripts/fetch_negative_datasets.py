"""Unduh data NEGATIF ("bukan daging ayam mentah") untuk gerbang `is_chicken` (Tahap A, 2 Des 2026).

Data ini hanya dipakai sebagai contoh negatif gerbang, BUKAN untuk label kesegaran (lihat CLAUDE.md §4/§7).
Sumber (endpoint resmi, tanpa scraping):
  1. Open Images V7 (Google) — split validation + test. Anotasi kotak & metadata dari
     https://storage.googleapis.com/openimages/..., gambar dari bucket resmi
     https://open-images-dataset.s3.amazonaws.com/<split>/<ImageID>.jpg.
     Lisensi gambar dicek per gambar (hanya CC BY 2.0); anotasi CC BY 4.0.
  2. LOCBEEF (Mendeley Data, DOI 10.17632/7b67ynzr6k.1, CC BY 4.0) — hanya `test.zip`, lewat Public API Mendeley,
     diverifikasi SHA-256 dari repositori.

Aturan seleksi Open Images (keputusan developer 2 Des 2026):
  - Kategori = daftar CATEGORIES di bawah. "Food"/"Fast food" TIDAK dipakai (risiko berisi daging ayam).
  - Kotak: bukan group-of, bukan depiction (gambar/ilustrasi), luas >= MIN_BOX_AREA dari gambar.
  - Gambar dibuang bila punya kotak kelas makanan/daging (EXCLUDE_BOX_CLASSES / regex MEAT_RE) atau label
    tingkat-gambar terverifikasi manusia (Confidence=1) yang cocok MEAT_RE.
  - Maksimal `--cap` kotak per kategori dan `--max-per-image` kotak per gambar; urutan deterministik (hash).
Catatan teknis (dicek 2 Des 2026):
  - Koordinat kotak mengacu pada gambar MENTAH di bucket; kolom `Rotation` (derajat berlawanan jarum jam) diterapkan
    SETELAH crop (training/build_negatives.py).
  - Gambar di bucket sudah di-encode ulang (MD5/ukuran berbeda dari `OriginalMD5`/`OriginalSize` Flickr), jadi
    integritas dicatat dengan SHA-256 saat unduh + cek tanda JPEG.

Pemakaian (dari root repo):
    python -I scripts/fetch_negative_datasets.py --out dataset
    python -I scripts/fetch_negative_datasets.py --out dataset --select-only     # hanya metadata + seleksi
Hasil (di dalam dataset/, sudah di-gitignore):
    dataset/raw_neg/openimages/_meta/*.csv           metadata & anotasi asli
    dataset/raw_neg/openimages/selection.csv         kotak terpilih + lisensi/penulis per gambar
    dataset/raw_neg/openimages/<split>/<id>.jpg      gambar asli (jangan diubah)
    dataset/raw_neg/openimages/download_log.csv      SHA-256 & status per gambar
    dataset/raw_neg/MD_LOCBEEF/test.zip (+ test/)    arsip asli + hasil ekstrak
    dataset/raw_neg/sources_negatives.csv            1 baris per sumber (lisensi, sitasi)
Turunan (crop 256 px + manifest_negatives.csv) dibuat oleh training/build_negatives.py.
Hanya memakai pustaka standar Python.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# -I (isolated) tidak memasukkan folder skrip ke sys.path; helper Mendeley dipakai ulang dari skrip yang sudah ada.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_public_datasets import API, UA, download, get_json, sha256_of, write_csv  # noqa: E402

OI_BASE = "https://storage.googleapis.com/openimages"
OI_IMG = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
OI_LICENSE = "https://creativecommons.org/licenses/by/2.0/"
SPLIT_SHORT = {"validation": "val", "test": "test"}


def oi_meta_files(split: str) -> dict[str, str]:
    """Nama lokal -> URL resmi metadata per split (URL dicek HTTP 200 pada 2 Des 2026)."""
    return {
        f"{split}-annotations-bbox.csv": f"{OI_BASE}/v5/{split}-annotations-bbox.csv",
        f"{split}-images-with-rotation.csv": f"{OI_BASE}/2018_04/{split}/{split}-images-with-rotation.csv",
        f"oidv7-{SPLIT_SHORT[split]}-annotations-human-imagelabels.csv":
            f"{OI_BASE}/v7/oidv7-{SPLIT_SHORT[split]}-annotations-human-imagelabels.csv",
    }


OI_COMMON = {
    "oidv7-class-descriptions-boxable.csv": f"{OI_BASE}/v7/oidv7-class-descriptions-boxable.csv",
    "oidv7-class-descriptions.csv": f"{OI_BASE}/v7/oidv7-class-descriptions.csv",
}

# Nama kelas Open Images (boxable) -> (kategori, kelompok). Disetujui developer 2 Des 2026.
CATEGORIES = {
    "Human hand": ("human_hand", "manusia"),
    "Human arm": ("human_arm", "manusia"),
    "Human body": ("human_body", "manusia"),
    "Human face": ("human_face", "manusia"),
    "Human leg": ("human_leg", "manusia"),
    "Clothing": ("clothing", "manusia"),
    "Table": ("table", "permukaan"),
    "Kitchen & dining room table": ("table", "permukaan"),
    "Coffee table": ("table", "permukaan"),
    "Desk": ("desk", "permukaan"),
    "Countertop": ("countertop", "permukaan"),
    "Cutting board": ("cutting_board", "permukaan"),
    "Computer keyboard": ("computer_keyboard", "elektronik"),
    "Computer mouse": ("computer_mouse", "elektronik"),
    "Laptop": ("laptop", "elektronik"),
    "Mobile phone": ("mobile_phone", "elektronik"),
    "Box": ("box", "peralatan"),
    "Plate": ("plate", "peralatan"),
    "Tableware": ("tableware", "peralatan"),
    "Fish": ("fish", "makanan_lain"),
    "Seafood": ("seafood", "makanan_lain"),
    "Bread": ("bread", "makanan_lain"),
    "Cake": ("cake", "makanan_lain"),
}
# Gambar yang memuat kotak kelas ini dibuang seluruhnya (bisa berisi daging ayam/unggas).
EXCLUDE_BOX_CLASSES = {"Food", "Fast food", "Chicken", "Turkey"}
MEAT_RE = re.compile(
    r"\b(meat|meats|chicken|poultry|beef|pork|steak|bacon|ham|sausage|mutton|veal|bushmeat|butcher|"
    r"drumstick|fillet|kebab|satay|giblets|offal|gizzard|turkey|lamb)\b", re.IGNORECASE)
MIN_BOX_AREA = 0.05  # fraksi luas gambar

LOCBEEF_ID, LOCBEEF_KEY, LOCBEEF_FILE = "7b67ynzr6k", "MD_LOCBEEF", "test.zip"
ALLOWED_MENDELEY_LICENSES = {"CC BY 4.0", "CC0 1.0"}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_plain(url: str, dest: Path, retries: int = 5, require_jpeg: bool = False) -> tuple[str, int, str]:
    """Unduh tanpa hash acuan. Return (status, ukuran, sha256). Resume: file lengkap yang sudah ada dilewati."""
    if dest.exists() and dest.stat().st_size > 0 and not require_jpeg:
        return "skip-ada", dest.stat().st_size, ""
    if dest.exists() and require_jpeg and dest.stat().st_size > 2:
        with open(dest, "rb") as f:
            if f.read(2) == b"\xff\xd8":
                return "skip-ada", dest.stat().st_size, sha256_of(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                expected = int(r.headers.get("Content-Length") or -1)
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            size = tmp.stat().st_size
            if expected >= 0 and size != expected:
                raise IOError(f"unduhan terpotong ({size}/{expected} byte)")
            if require_jpeg:
                with open(tmp, "rb") as f:
                    if f.read(2) != b"\xff\xd8":
                        raise IOError("bukan file JPEG")
            tmp.replace(dest)
            return "ok", size, sha256_of(dest)
        except Exception as e:  # noqa: BLE001 — dicatat di log, lalu dicoba ulang
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                return f"FAIL: {e}", 0, ""
            time.sleep(3 * attempt)
    return "FAIL", 0, ""


def read_csv(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def stable_key(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ Open Images
def fetch_oi_metadata(oi_dir: Path, splits: list[str]) -> list[dict]:
    meta_dir = oi_dir / "_meta"
    files = dict(OI_COMMON)
    for s in splits:
        files.update(oi_meta_files(s))
    rows = []
    for name, url in files.items():
        status, size, sha = fetch_plain(url, meta_dir / name)
        if not sha and (meta_dir / name).exists():
            sha = sha256_of(meta_dir / name)
        print(f"  meta {status:9s} {name} ({size or (meta_dir / name).stat().st_size} byte)", flush=True)
        if status.startswith("FAIL"):
            raise SystemExit(f"Gagal mengunduh metadata {name}: {status}")
        rows.append({"file": name, "url": url, "sha256": sha, "retrieved_utc": now_utc()})
    write_csv(meta_dir / "_meta_files.csv", rows)
    return rows


def select_oi(oi_dir: Path, splits: list[str], cap: int, max_per_image: int) -> list[dict]:
    meta_dir = oi_dir / "_meta"
    boxable = {r[0]: r[1] for r in csv.reader(open(meta_dir / "oidv7-class-descriptions-boxable.csv", encoding="utf-8"))}
    all_names = {r[0]: r[1] for r in csv.reader(open(meta_dir / "oidv7-class-descriptions.csv", encoding="utf-8"))}
    missing = [n for n in CATEGORIES if n not in boxable.values()]
    if missing:
        raise SystemExit(f"Kelas tidak ditemukan di daftar boxable Open Images: {missing}")
    meat_labels = {mid for mid, n in all_names.items() if MEAT_RE.search(n)}
    excl_box_labels = {mid for mid, n in boxable.items() if n in EXCLUDE_BOX_CLASSES or MEAT_RE.search(n)}

    candidates: dict[str, list[dict]] = defaultdict(list)  # kategori -> kandidat
    stats = defaultdict(int)
    for split in splits:
        info = {r["ImageID"]: r for r in read_csv(meta_dir / f"{split}-images-with-rotation.csv")}
        bad_images = set()
        for r in read_csv(meta_dir / f"oidv7-{SPLIT_SHORT[split]}-annotations-human-imagelabels.csv"):
            if r["Confidence"] == "1" and r["LabelName"] in meat_labels:
                bad_images.add(r["ImageID"])
        stats[f"{split}: gambar dibuang (label daging tingkat-gambar)"] = len(bad_images)
        bbox_csv = meta_dir / f"{split}-annotations-bbox.csv"
        # Lintasan 1 (streaming, hemat memori): gambar yang memuat kotak makanan/daging.
        box_excl = {r["ImageID"] for r in read_csv(bbox_csv) if r["LabelName"] in excl_box_labels}
        stats[f"{split}: gambar dibuang (kotak makanan/daging)"] = len(box_excl - bad_images)
        # Lintasan 2: hanya kotak kategori terpilih yang disimpan.
        lic_bad = set()
        for k, b in enumerate(read_csv(bbox_csv)):
            name = boxable.get(b["LabelName"])
            if name not in CATEGORIES or b["IsGroupOf"] != "0" or b["IsDepiction"] != "0":
                continue
            image_id = b["ImageID"]
            if image_id in bad_images or image_id in box_excl:
                continue
            meta = info.get(image_id)
            if meta is None or meta["License"] != OI_LICENSE:
                lic_bad.add(image_id)
                continue
            x0, x1, y0, y1 = (float(b[c]) for c in ("XMin", "XMax", "YMin", "YMax"))
            if (x1 - x0) * (y1 - y0) < MIN_BOX_AREA:
                continue
            cat, group = CATEGORIES[name]
            candidates[cat].append({
                "split": split, "image_id": image_id, "category": cat, "category_group": group,
                "oi_label": b["LabelName"], "oi_class": name,
                "xmin": f"{x0:.6f}", "xmax": f"{x1:.6f}", "ymin": f"{y0:.6f}", "ymax": f"{y1:.6f}",
                "is_occluded": b.get("IsOccluded", ""), "is_truncated": b.get("IsTruncated", ""),
                "rotation": meta.get("Rotation", "") or "0",
                "license": meta["License"], "author": meta.get("Author", ""),
                "author_profile_url": meta.get("AuthorProfileURL", ""),
                "original_landing_url": meta.get("OriginalLandingURL", ""),
                "title": meta.get("Title", ""),
                "_order": stable_key(image_id, b["LabelName"], str(k)),
            })
        stats[f"{split}: gambar kategori dibuang (lisensi bukan CC BY 2.0 / tanpa metadata)"] = len(lic_bad)
        del info

    # Kategori paling langka dipilih lebih dulu agar batas per gambar tidak menghabiskan kategori langka.
    used_per_image: dict[str, int] = defaultdict(int)
    selected = []
    for cat in sorted(candidates, key=lambda c: len(candidates[c])):
        seen_images, taken = set(), 0
        for c in sorted(candidates[cat], key=lambda r: r["_order"]):
            if taken >= cap:
                break
            if c["image_id"] in seen_images or used_per_image[c["image_id"]] >= max_per_image:
                continue
            seen_images.add(c["image_id"])
            used_per_image[c["image_id"]] += 1
            taken += 1
            selected.append({k: v for k, v in c.items() if k != "_order"})
        stats[f"kategori {cat}: kandidat {len(candidates[cat])} -> dipilih"] = taken
    selected.sort(key=lambda r: (r["category"], r["split"], r["image_id"]))
    for k, v in stats.items():
        print(f"  {k}: {v}", flush=True)
    return selected


def download_oi_images(oi_dir: Path, selected: list[dict], workers: int) -> list[dict]:
    images = sorted({(r["split"], r["image_id"]) for r in selected})
    print(f"  mengunduh {len(images)} gambar Open Images ...", flush=True)
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for split, image_id in images:
            rel = Path("raw_neg") / "openimages" / split / f"{image_id}.jpg"
            url = OI_IMG.format(split=split, image_id=image_id)
            futs[ex.submit(fetch_plain, url, oi_dir / split / f"{image_id}.jpg", 5, True)] = (split, image_id, url, rel)
        for fut in as_completed(futs):
            split, image_id, url, rel = futs[fut]
            status, size, sha = fut.result()
            done += 1
            if done % 250 == 0 or status.startswith("FAIL"):
                print(f"  {done}/{len(images)} {status} {rel.as_posix()}", flush=True)
            rows.append({"split": split, "image_id": image_id, "url": url, "local_path": rel.as_posix(),
                         "size_bytes": size, "sha256": sha, "download_status": status, "retrieved_utc": now_utc()})
    rows.sort(key=lambda r: (r["split"], r["image_id"]))
    return rows


# ------------------------------------------------------------------ LOCBEEF (Mendeley)
def fetch_locbeef(out: Path) -> dict:
    meta = get_json(API.format(id=LOCBEEF_ID))
    lic = meta["data_licence"]["short_name"]
    if lic not in ALLOWED_MENDELEY_LICENSES:
        raise SystemExit(f"[{LOCBEEF_KEY}] lisensi '{lic}' tidak diizinkan — dibatalkan.")
    src_dir = out / "raw_neg" / LOCBEEF_KEY
    src_dir.mkdir(parents=True, exist_ok=True)
    with open(src_dir / "_mendeley_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    fi = next((x for x in meta["files"] if x["filename"] == LOCBEEF_FILE), None)
    if fi is None:
        raise SystemExit(f"[{LOCBEEF_KEY}] file {LOCBEEF_FILE} tidak ada di metadata API.")
    cd = fi["content_details"]
    print(f"  [{LOCBEEF_KEY}] {meta['name'].strip()} — {LOCBEEF_FILE} {cd['size'] / 1e6:.0f} MB", flush=True)
    status = download(cd["download_url"], src_dir / LOCBEEF_FILE, cd["sha256_hash"], cd["size"])
    print(f"  [{LOCBEEF_KEY}] unduh: {status}", flush=True)
    if status.startswith("FAIL"):
        raise SystemExit(f"[{LOCBEEF_KEY}] gagal: {status}")
    extract_dir = (src_dir / "test").resolve()
    n = 0
    with zipfile.ZipFile(src_dir / LOCBEEF_FILE) as z:
        for m in z.infolist():
            target = (extract_dir / m.filename).resolve()
            if extract_dir not in target.parents and target != extract_dir:  # cegah zip-slip
                raise SystemExit(f"[{LOCBEEF_KEY}] path arsip tidak aman: {m.filename}")
            if m.is_dir():
                continue
            if not target.exists() or target.stat().st_size != m.file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
            n += 1
    print(f"  [{LOCBEEF_KEY}] diekstrak: {n} file -> {extract_dir}", flush=True)
    return {
        "source_key": LOCBEEF_KEY,
        "name": meta["name"].strip(),
        "doi": meta["doi"]["id"],
        "version": meta["version"],
        "publish_date": meta.get("publish_date", "")[:10],
        "authors": "; ".join(f'{c.get("last_name", "").strip()}, {c.get("first_name", "").strip()}'
                             for c in meta.get("contributors", [])),
        "license": lic,
        "license_url": meta["data_licence"]["url"],
        "landing_page": f"https://data.mendeley.com/datasets/{LOCBEEF_ID}/{meta['version']}",
        "files_used": f"{LOCBEEF_FILE} (sha256 {cd['sha256_hash']})",
        "role": "negatif gerbang (daging lain); ablation dengan/tanpa",
        "retrieved_utc": now_utc(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dataset", help="folder dataset (default: dataset)")
    ap.add_argument("--splits", default="validation,test", help="split Open Images (default: validation,test)")
    ap.add_argument("--cap", type=int, default=400, help="maks. kotak per kategori (default 400)")
    ap.add_argument("--max-per-image", type=int, default=2, help="maks. kotak per gambar (default 2)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--select-only", action="store_true", help="hanya metadata + seleksi, tanpa unduh gambar")
    ap.add_argument("--skip-openimages", action="store_true")
    ap.add_argument("--skip-locbeef", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    bad = [s for s in splits if s not in SPLIT_SHORT]
    if bad:
        raise SystemExit(f"Split tidak dikenal: {bad} (pilihan: {list(SPLIT_SHORT)})")
    sources, fails = [], 0

    if not args.skip_openimages:
        oi_dir = out / "raw_neg" / "openimages"
        print("[OPENIMAGES_V7] metadata ...", flush=True)
        fetch_oi_metadata(oi_dir, splits)
        print("[OPENIMAGES_V7] seleksi ...", flush=True)
        selected = select_oi(oi_dir, splits, args.cap, args.max_per_image)
        write_csv(oi_dir / "selection.csv", selected)
        print(f"[OPENIMAGES_V7] {len(selected)} kotak dari {len({r['image_id'] for r in selected})} gambar", flush=True)
        if not args.select_only:
            log = download_oi_images(oi_dir, selected, args.workers)
            write_csv(oi_dir / "download_log.csv", log)
            fails += sum(r["download_status"].startswith("FAIL") for r in log)
        sources.append({
            "source_key": "OPENIMAGES_V7", "name": "Open Images Dataset V7 (validation + test)", "doi": "",
            "version": "V7 (anotasi kotak v5, metadata 2018_04)", "publish_date": "",
            "authors": "Kuznetsova, A. dkk. (2020), IJCV 128:1956–1981",
            "license": "gambar CC BY 2.0 (dicek per gambar); anotasi CC BY 4.0",
            "license_url": OI_LICENSE, "landing_page": "https://storage.googleapis.com/openimages/web/index.html",
            "files_used": f"splits={','.join(splits)}; cap={args.cap}; max_per_image={args.max_per_image}",
            "role": "negatif gerbang (manusia, permukaan, elektronik, peralatan, makanan lain)",
            "retrieved_utc": now_utc(),
        })

    if not args.skip_locbeef and not args.select_only:
        sources.append(fetch_locbeef(out))

    if sources:
        (out / "raw_neg").mkdir(parents=True, exist_ok=True)
        write_csv(out / "raw_neg" / "sources_negatives.csv", sources)
    print(f"SELESAI. Gagal unduh: {fails}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
