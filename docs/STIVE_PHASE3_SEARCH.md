# Fase 3.3 — Hybrid Web Search untuk ANDY (`ddgs`)

Modul [`src/openjarvis/stive/search.py`](../src/openjarvis/stive/search.py) menambahkan pencarian web & berita real-time tanpa API key menggunakan paket `ddgs` yang sudah terpasang di `.venv`.

## Fitur Utama
- **Gratis & Zero-Key:** langsung memakai `ddgs` (DuckDuckGo Search) tanpa perlu mendaftar API key tambahan.
- **Deteksi Intent Otomatis (ID / EN / JA / JV):**
  - **Eksplisit:** prefix `@web`, `@search`, `@cari`, atau frasa seperti *"cari di internet ..."*, *"berita terbaru ..."*, *"latest news ..."*, *"ウェブ検索 ..."*.
  - **Otomatis (data real-time):** *cuaca*, *kurs dollar/yen*, *harga bitcoin/emas/saham*, *skor/hasil pertandingan*, *rilis/versi terbaru*, *berita hari ini*.
- **Perlindungan Privasi:** prompt yang mengandung `@local`/`@lokal`, `pribadi`, `rahasia`, `offline`, `lokal saja`, `private`, atau `confidential` **tidak pernah dikirim** ke pencarian web.
- **Tier 0 Tetap Instan:** perintah deterministik lokal (*jam berapa*, *buka apple music*, *ingat bahwa ...*) tetap dijalankan lokal (0 token) kecuali dipaksa dengan `--web` atau `@web`.
- **Bersih di Layar & Suara:** footer `Sumber:` ditampilkan di terminal setelah jawaban LLM, sementara `clean_text_for_tts` menghapus URL mentah agar TTS tidak membacakan `https://...`.

## Penggunaan CLI

```bash
# Cari & rangkum dengan LLM hybrid (default otomatis)
./scripts/stive_hybrid.sh search "rilis Python 3.13 terbaru"
./scripts/stive_hybrid.sh search --news "teknologi AI Indonesia"

# Tampilkan hasil mentah saja (0 token LLM)
./scripts/stive_hybrid.sh search --raw --max 3 "OpenJarvis Stanford"

# Via ask (otomatis mendeteksi kebutuhan web search)
./scripts/stive_hybrid.sh ask "cuaca di Jakarta hari ini"
./scripts/stive_hybrid.sh ask --speak "kurs dollar ke rupiah hari ini"

# Paksa aktif atau nonaktifkan web search per perintah
./scripts/stive_hybrid.sh ask --web "OpenJarvis github"
./scripts/stive_hybrid.sh ask --no-web "cuaca hari ini"

# Simulasi routing + deteksi web search (tanpa memanggil LLM)
./scripts/stive_hybrid.sh route "cuaca di Jakarta hari ini"
```

## Slash Command di `chat` & `voice`
- `/search <kata kunci>` — langsung cari di web dan rangkum (bisa juga `/web <kata kunci>`).
- `/web auto` (atau `/web on`) — aktifkan deteksi web search otomatis.
- `/web off` (atau `/web mati`) — matikan deteksi web search otomatis untuk sesi ini.

## Parameter Environment (`configs/stive/.env.local`)
| Variabel | Default | Fungsi |
| :--- | :--- | :--- |
| `ANDY_WEB_SEARCH` | `auto` | `auto` (deteksi otomatis) atau `off` |
| `ANDY_WEB_MAX_RESULTS` | `5` | Jumlah hasil pencarian (`1–10`) |
| `ANDY_WEB_REGION` | `auto` | Region DDGS (`auto` mengikuti bahasa: `id-id`, `jp-jp`, `wt-wt`) |
