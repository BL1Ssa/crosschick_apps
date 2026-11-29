"""Unduh dataset publik CrossChick dari Mendeley Data lewat Public API resmi.

- Tanpa scraping HTML: metadata & URL unduhan diambil dari
  https://data.mendeley.com/public-api/datasets/<id> (endpoint publik resmi).
- Integritas: setiap file diverifikasi dengan SHA-256 yang diberikan repositori.
- Provenance: DOI, lisensi, path asli, SHA-256, dan waktu unduh dicatat di manifest.
- Dapat dilanjutkan (resume): file yang sudah ada dan hash-nya cocok dilewati.

Pemakaian (dari root repo):
    python -I scripts/fetch_public_datasets.py --out dataset

Hasil:
    dataset/raw/<source_key>/<struktur folder asli>/...   (salinan asli, jangan diubah)
    dataset/raw/<source_key>/_mendeley_metadata.json        (metadata asli dari API)
    dataset/sources.csv                                     (1 baris per sumber: DOI, lisensi, penulis)
    dataset/manifest_download.csv                           (1 baris per file: path, SHA-256, status)

Hanya memakai pustaka standar Python. Lihat CLAUDE.md §7 untuk alasan pemilihan sumber.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# (dataset_id Mendeley, source_key). Semua CC BY 4.0, diverifikasi 26 Nov 2026.
SOURCES = [
    ("7bbph66tn9", "MD_CQE_2023"),  # Sarkar dkk. 2023 — Dataset for Chicken Quality Evaluation
    ("myp3sd2zkh", "MD_CBR_2026"),  # Islam & Sarkar 2026 — Good and bad classification of chicken breast
    ("f9fpcn3rfp", "MD_CGB_2025"),  # Guchhait & Sarkar 2025 — Good and Bad classification of chicken
]
ALLOWED_LICENSES = {"CC BY 4.0", "CC0 1.0"}

API = "https://data.mendeley.com/public-api/datasets/{id}"
FOLDERS = "https://data.mendeley.com/public-api/datasets/{id}/folders/{ver}"
UA = "crosschick-dataset-fetch/1.0 (academic research; python-urllib)"


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha: str, expected_size: int, retries: int = 6) -> str:
    if dest.exists() and sha256_of(dest) == expected_sha:
        return "skip-ok"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            # http.client tidak melempar IncompleteRead pada read(amt) bila koneksi putus di tengah,
            # jadi unduhan terpotong harus dideteksi sendiri lewat ukuran file.
            size = tmp.stat().st_size
            if size != expected_size:
                raise IOError(f"unduhan terpotong ({size}/{expected_size} byte)")
            got = sha256_of(tmp)
            if got != expected_sha:
                raise IOError(f"SHA-256 tidak cocok ({got[:12]} != {expected_sha[:12]})")
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001 — dicatat di manifest, lalu dicoba ulang
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                return f"FAIL: {e}"
            time.sleep(5 * attempt)
    return "FAIL"


def fetch_source(ds_id: str, key: str, out: Path, retrieved: str, workers: int):
    meta = get_json(API.format(id=ds_id))
    lic = meta["data_licence"]["short_name"]
    if lic not in ALLOWED_LICENSES:
        raise SystemExit(f"[{key}] lisensi '{lic}' tidak diizinkan (CLAUDE.md §7.1) — dibatalkan.")
    ver = meta["version"]
    folders = {f["id"]: f for f in get_json(FOLDERS.format(id=ds_id, ver=ver))}

    def folder_path(fid: str) -> str:
        parts = []
        while fid in folders:
            # .strip(): Windows menolak nama folder berakhiran spasi (mis. "Good ").
            parts.append(folders[fid]["name"].strip())
            fid = folders[fid].get("parent_id")
        return "/".join(reversed(parts))

    src_dir = out / "raw" / key
    src_dir.mkdir(parents=True, exist_ok=True)
    with open(src_dir / "_mendeley_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    source_row = {
        "source_key": key,
        "doi": meta["doi"]["id"],
        "title": meta["name"].strip(),
        "version": ver,
        "publish_date": meta.get("publish_date", "")[:10],
        "authors": "; ".join(f'{c.get("last_name", "").strip()}, {c.get("first_name", "").strip()}'
                             for c in meta.get("contributors", [])),
        "license": lic,
        "license_url": meta["data_licence"]["url"],
        "landing_page": f"https://data.mendeley.com/datasets/{ds_id}/{ver}",
        "linked_articles": len(meta.get("articles", [])),
        "n_files": len(meta["files"]),
        "retrieved_utc": retrieved,
    }

    files = meta["files"]
    print(f"[{key}] {source_row['title']} — {len(files)} file", flush=True)
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for fi in files:
            fpath = folder_path(fi["folder_id"])
            rel = Path("raw") / key / fpath / fi["filename"]
            cd = fi["content_details"]
            futs[ex.submit(download, cd["download_url"], out / rel, cd["sha256_hash"], cd["size"])] = (
                fi, fpath, rel, cd)
        for fut in as_completed(futs):
            fi, fpath, rel, cd = futs[fut]
            status = fut.result()
            done += 1
            if done % 100 == 0 or status.startswith("FAIL"):
                print(f"  {done}/{len(files)} {status} {rel.as_posix()}", flush=True)
            rows.append({
                "source_key": key,
                "doi": source_row["doi"],
                "license": lic,
                "orig_folder": fpath,
                "orig_filename": fi["filename"],
                "local_path": rel.as_posix(),
                "mendeley_file_id": fi["id"],
                "size_bytes": cd["size"],
                "sha256": cd["sha256_hash"],
                "download_status": status,
            })
    return source_row, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dataset", help="folder tujuan (default: dataset)")
    ap.add_argument("--workers", type=int, default=8, help="jumlah unduhan paralel")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sources, rows = [], []
    for ds_id, key in SOURCES:
        s, r = fetch_source(ds_id, key, out, retrieved, args.workers)
        sources.append(s)
        rows.extend(r)

    rows.sort(key=lambda r: (r["source_key"], r["local_path"]))
    write_csv(out / "sources.csv", sources)
    write_csv(out / "manifest_download.csv", rows)
    fails = [r for r in rows if r["download_status"].startswith("FAIL")]
    print(f"SELESAI: {len(rows)} file, gagal {len(fails)}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
