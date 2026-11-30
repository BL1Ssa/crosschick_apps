# Bahan Rilis Google Play — Crosschick 0.1.0 (closed testing)

## 1. Sebelum upload

1. **Kebijakan privasi (URL publik):**
   - isi `[ISI EMAIL KONTAK DEVELOPER]` di `docs/privacy-policy.md`, lalu commit & push;
   - GitHub → repo `crosschick_apps` → Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/docs`;
   - URL: `https://bl1ssa.github.io/crosschick_apps/privacy-policy.html` (GitHub Pages gratis butuh repo publik);
   - buka URL itu di browser untuk memastikan halamannya tampil.
2. **AAB bertanda tangan:**
   - Android Studio → *Build → Generate Signed App Bundle or APK* → Android App Bundle → *Create new…* keystore;
   - simpan file `.jks` + password **di luar folder repo** dan cadangkan (hilang = tidak bisa update dengan kunci itu, kecuali Play App Signing reset);
   - build variant `release` → hasil: `android/app/release/app-release.aab`.
3. Aktifkan **Play App Signing** (default untuk aplikasi baru).

## 2. Detail aplikasi (Play Console → Buat aplikasi)

| Isian | Nilai |
|---|---|
| Nama aplikasi | Crosschick |
| Bahasa default | Indonesia – id-ID |
| Aplikasi atau game | Aplikasi |
| Gratis / berbayar | Gratis |
| Kategori | Makanan & Minuman |
| Email kontak | [email developer] |

**Deskripsi singkat (≤ 80 karakter):**
> Cek kesegaran daging ayam lewat kamera — offline & ramah buta warna.

**Deskripsi lengkap:**
> Crosschick membantu Anda memperkirakan kesegaran daging ayam langsung dari kamera HP, dirancang khusus untuk
> pengguna buta warna parsial (deuteranopia & protanopia).
>
> • Scan live: arahkan kotak ke satu potong daging ayam, label kesegaran muncul secara langsung.
> • Detail hasil: status (segar / tidak layak / tidak pasti), perkiraan rentang persentase kesegaran, dan perkiraan lama
>   tahan di suhu ruang.
> • Ramah buta warna: hasil selalu berupa teks + ikon, dengan tema warna Deuteranopia atau Protanopia.
> • Riwayat scan tersimpan hanya di HP Anda dan bisa dihapus kapan saja.
> • 100% offline: tanpa internet, tanpa iklan, tanpa akun. Foto tidak pernah dikirim ke mana pun.
>
> Penting: hasil berupa perkiraan dari model kecerdasan buatan, bukan pengganti uji laboratorium. Periksa juga bau,
> lendir, dan warna daging. Bila ragu, jangan dikonsumsi.
>
> Versi uji: model masih dikembangkan sebagai bagian dari penelitian skripsi.

**Aset grafis:**
- ikon `docs/play_store/icon_512.png` (512×512);
- feature graphic `docs/play_store/feature_graphic_1024x500.png`;
- **minimal 2 tangkapan layar HP** (ambil dari A31 setelah install: Beranda, Kamera, Hasil, Riwayat).

## 3. Isian kebijakan (App content)

| Formulir | Jawaban |
|---|---|
| Kebijakan privasi | URL GitHub Pages di atas |
| Iklan | Tidak berisi iklan |
| Akses aplikasi | Semua fitur tersedia tanpa akses khusus (tanpa login) |
| Rating konten (IARC) | Kategori *Utilitas/Produktivitas/lainnya*; jawab "Tidak" untuk kekerasan, seksual, bahasa kasar, zat terlarang, perjudian, interaksi pengguna, berbagi lokasi, pembelian digital |
| Target audiens | 18+ (atau 13+); bukan untuk anak |
| Aplikasi berita | Bukan |
| Aplikasi kesehatan | Tidak (bukan perangkat medis); bila ditanya fitur kesehatan, pilih tidak ada |
| Aplikasi pemerintah | Bukan |
| Fitur keuangan | Tidak ada |

**Keamanan data (Data safety):**
- *Apakah aplikasi mengumpulkan atau membagikan jenis data pengguna yang diwajibkan?* → **Tidak.**
  - Alasan: semua pemrosesan terjadi di perangkat, tidak ada data yang dikirim keluar perangkat. Data yang hanya
    diproses/ disimpan di perangkat **tidak dihitung "dikumpulkan"** menurut definisi Play.
- *Apakah data dienkripsi saat transit?* → tidak berlaku (tidak ada transmisi).
- *Bisakah pengguna meminta penghapusan data?* → data tersimpan lokal; pengguna menghapus sendiri lewat Riwayat.

## 4. Closed testing

1. *Testing → Closed testing* → buat track (mis. "Alpha") → **Create release** → upload `app-release.aab`.
2. Nama rilis: `0.1.0 (1)`. Catatan rilis (id-ID):
   > Versi uji pertama: scan live 1 potong daging, detail hasil (rentang persen & lama tahan, perkiraan kasar),
   > tema Deuteranopia/Protanopia, riwayat offline.
3. *Testers* → buat daftar email (Google Group atau daftar email) **minimal 12 tester** → simpan → salin
   **opt-in link** dan bagikan. Tester harus menekan "Jadi penguji" lalu memasang dari Play Store.
4. Kirim rilis untuk ditinjau (*Send for review*). Peninjauan rilis pertama akun baru bisa beberapa jam sampai
   beberapa hari.
5. Akun pribadi baru: **≥ 12 tester opt-in selama 14 hari berturut-turut** sebelum boleh mengajukan akses produksi.
   Minta tester benar-benar membuka aplikasi beberapa kali selama 14 hari.

## 5. Checklist teknis build ini

- applicationId `com.crosschick.freshness` (permanen), versionCode 1, versionName 0.1.0;
- compileSdk/targetSdk 36, minSdk 24, ABI arm64-v8a;
- tanpa izin INTERNET; izin CAMERA; `allowBackup=false`;
- ikon adaptif + PNG fallback;
- native library selaras 16 KB.
