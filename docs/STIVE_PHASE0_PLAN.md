# OpenJarvis Hybrid Bahasa Indonesia — Fase 0 Plan & Audit (branch `stive`)

Dokumen ini mencatat hasil audit teknis repositori **OpenJarvis**, baseline spesifikasi MacBook M1, estimasi resource RAM/SSD, arsitektur integrasi **ClassAI Router** (OpenAI-compatible), serta alur kerja Git untuk memantau update dari repo utama (`upstream`).

---

## 1. Baseline Hardware MacBook & Estimasi Resource

Diukur langsung pada 24 Desember 2026:

| Komponen | Spesifikasi Aktual | Catatan Operasional |
| :--- | :--- | :--- |
| **Chip / CPU** | Apple M1 (`arm64`), 8-core (4 Performance + 4 Efficiency) | Mendukung akselerasi Metal & NEON |
| **OS** | macOS 27.3 (Build 26C62) | — |
| **Unified Memory (RAM)** | **16 GB** | Saat aplikasi harian aktif: ~3.7 GB active, ~2.5 GB wired, ~5.3 GB compressed, ~3.7 GB inactive (reclaimable) → **headroom nyaman model lokal ~2–4 GB** |
| **SSD** | 926 GiB total, 809 GiB terpakai (90%), **91 GiB tersedia** | Hindari install ekstra besar/GPU-only atau model lokal >5 GB |
| **Toolchain** | `git 2.47.1`, `gh`, `uv 0.13.12`, `ollama` (belum running & belum ada model), `node v26.13.0`, `npm 11.20.0`, `brew 7.0.15` | Python sistem `3.15.2`; proyek menggunakan **Python `3.12` via `uv`**. `cargo`/`rustc` dan `pnpm` belum terpasang (tidak dibutuhkan untuk core CLI/backend) |

### Estimasi Penggunaan SSD & RAM (Mode Hybrid)

| Komponen | Estimasi SSD | Estimasi RAM saat Aktif | Status |
| :--- | :--- | :--- | :--- |
| Repo `OpenJarvis` + `.venv` (Python 3.12, core) | ~0.5 – 0.8 GB | ~150 – 300 MB | Fase 0 (aktif) |
| **ClassAI Router** (`router.classai.id/v1`, e.g. `claude-sonnet-5.5`) | 0 GB (cloud) | ~0 MB | Fase 0 (aktif) |
| **Model Lokal Ringan** `qwen2.5:3b` (Ollama) *(rekomendasi)* | ~1.9 GB | ~2.3 – 2.8 GB | Opsional / Fase 1 |
| *Alternatif lokal:* `qwen3.5:4b` (lebih pintar, lebih berat) | ~2.6 – 3.0 GB | ~3.0 – 3.8 GB | Opsional bila RAM longgar |
| *Alternatif lokal:* `qwen2.5:7b` (tidak disarankan multitasking berat) | ~4.7 GB | ~5.0 – 6.0 GB | Perlu tutup aplikasi berat |
| STT lokal `faster-whisper` (`base` / `small`) | ~0.15 – 0.5 GB | ~0.3 – 0.8 GB | Fase 2 (`--extra speech`) |
| TTS `edge-tts` (`id-ID-ArdiNeural` / `id-ID-GadisNeural`) | < 50 MB | < 100 MB | Fase 2 (custom adapter) |
| SQLite Memory / Traces (`~/.openjarvis/*.db`) | < 50 MB awal | Ringan | Fase 0–3 |
| **Total Estimasi Ideal (Core + `qwen2.5:3b` + STT + `edge-tts`)** | **~2.7 – 3.5 GB** *(sangat aman dari 91 GB free)* | **~2.9 – 4.0 GB** *(aman di M1 16 GB)* | — |

---

## 2. Hasil Audit Aktual Repositori `OpenJarvis`

1. **Kompatibilitas Python & Rust**
   - `pyproject.toml` mensyaratkan `requires-python = ">=3.11,<3.14"`.
   - Ekstensi Rust (`openjarvis-rust`) hanya berada di optional dependency group `desktop-native` — **core Python backend & CLI berjalan penuh tanpa Rust/cargo**.
   - `uv sync --python 3.12` membuat lingkungan terisolasi tanpa mengganggu Python `3.15.2` sistem.

2. **Temuan Engine Cloud & Solusi `ClassAI Router`**
   - `CloudEngine` (`src/openjarvis/engine/cloud.py`) **tidak** mendukung `OPENAI_BASE_URL` custom dan merutekan nama model berawalan `claude-*` langsung ke Anthropic SDK.
   - `LiteLLMEngine` mendukung `api_base`, tetapi `_make_engine("litellm", config)` di `_discovery.py` tidak meneruskannya dari `config.toml`.
   - `OpenAICompatEngine` tidak didaftarkan di `EngineRegistry`.
   - **Solusi di branch `stive` (minim konflik upstream):**
     - Ditambahkan engine mandiri `src/openjarvis/engine/classai.py` turunan `_OpenAICompatibleEngine` (`engine_id = "classai"`, `is_cloud = True`).
     - Hanya **1 baris** di `src/openjarvis/engine/__init__.py` dan **1 baris** di `src/openjarvis/engine/_discovery.py`. File `cloud.py` upstream **tidak disentuh sama sekali**.
     - URL otomatis dinormalisasi (`https://router.classai.id/v1` tidak menjadi `/v1/v1`).
     - Tag model Ollama (`*:*`, misalnya `qwen2.5:3b`) tidak pernah diambil alih oleh `classai`.
     - `api_key`, `base_url`, dan daftar `model` sepenuhnya **berbasis parameter** (`CLASSAI_API_KEY`, `CLASSAI_BASE_URL`, `CLASSAI_MODEL`, `CLASSAI_MODELS`).

3. **Dukungan Bahasa Indonesia (STT & TTS)**
   - **LLM:** `qwen2.5:3b` / `qwen3.5:4b` (lokal) dan `claude-sonnet-5.5` (ClassAI Router) baik dalam Bahasa Indonesia; persona didefinisikan di `configs/openjarvis/prompts/personas/jarvis-id.md`.
   - **STT:** `faster-whisper` mendukung `language = "id"` di `[speech]`.
   - **TTS:** Backend lokal default **Kokoro-82M belum mendukung Bahasa Indonesia secara native**. Untuk Fase 0–1 gunakan `openai_tts`/`elevenlabs` bila perlu suara, dan di Fase 2 kita tambahkan adapter `edge-tts` (`id-ID-ArdiNeural` / `id-ID-GadisNeural`) sebagai modul terpisah agar tetap minim konflik upstream.

4. **Keamanan & Secrets**
   - `.gitignore` bawaan sudah mengabaikan `.env` dan `.env.*` (dengan pengecualian `!.env.example` dan `!**/.env.example`).
   - API key **tidak pernah** ditulis ke `config.toml` maupun di-commit ke Git.

---

## 3. Cara Pakai Parameter (`configs/stive/.env.local`)

```bash
# 1. Salin template parameter (file .env.local otomatis di-ignore Git)
cp configs/stive/.env.example configs/stive/.env.local

# 2. Edit configs/stive/.env.local dan isi CLASSAI_API_KEY serta model pilihanmu
#    Contoh:
#      CLASSAI_BASE_URL=https://router.classai.id/v1
#      CLASSAI_API_KEY=sk_live_...
#      CLASSAI_MODEL=claude-sonnet-5.5
#      CLASSAI_MODELS=claude-sonnet-5.5,gpt-5-mini

# 3. Render konfigurasi OpenJarvis ke ~/.openjarvis/config.toml (tanpa API key)
./scripts/stive_hybrid.sh init

# 4. Coba mode Cloud (ClassAI Router)
./scripts/stive_hybrid.sh ask --engine classai --model claude-sonnet-5.5 "Halo Jarvis, cek status dan perkenalkan dirimu"
./scripts/stive_hybrid.sh chat --engine classai --model claude-sonnet-5.5

# 5. Coba mode Lokal (Ollama) — setelah ollama serve & pull model ringan
ollama pull qwen2.5:3b
./scripts/stive_hybrid.sh chat --engine ollama --model qwen2.5:3b
```

---

## 4. Strategi Git & Monitoring Upstream

```text
origin   → https://github.com/kakanda007/OpenJarvis.git   (fork, target push)
upstream → https://github.com/open-jarvis/OpenJarvis.git  (repo resmi, read-only)
main     → dijaga tetap bersih = mirror upstream/main
stive    → semua kustomisasi Bahasa Indonesia & Hybrid ClassAI
```

Perintah rutin untuk memantau & menarik update dari repo utama:

```bash
# Cek apakah ada commit baru di repo resmi OpenJarvis
git fetch upstream
git log HEAD..upstream/main --oneline

# Sinkronkan branch main agar selalu mirror upstream/main
git checkout main
git merge --ff-only upstream/main
git push origin main

# Gabungkan update terbaru ke branch stive
git checkout stive
git merge upstream/main
```

---

## 5. Checklist Roadmap Berikutnya

- **Fase 0 (Selesai):** Clone fork, setup `upstream`, buat branch `stive`, audit codebase & hardware M1, install `uv` Python 3.12, tambah engine `classai` + unit test, siapkan persona Bahasa Indonesia & template parameter `.env.example`.
- **Fase 1 (Core Hybrid & Command Router):**
  - Uji koneksi langsung ke `router.classai.id/v1` dengan API key asli dari `.env.local` dan uji switching model via parameter.
  - Nyalakan Ollama lokal + `qwen2.5:3b`, uji routing hybrid (lokal untuk chat singkat/cepat vs ClassAI untuk coding/reasoning berat).
  - Tambahkan router deterministik Bahasa Indonesia (buka aplikasi macOS, cek jam/cuaca/status baterai/RAM tanpa membakar token LLM).
- **Fase 2 (Voice Pipeline Bahasa Indonesia):**
  - Install `--extra speech` (`faster-whisper` dengan `language = "id"`, model `base`/`small`).
  - Tambahkan adapter TTS `src/openjarvis/speech/edge_tts_backend.py` (`id-ID-ArdiNeural` / `id-ID-GadisNeural`) dan daftarkan secara minimal.
  - Tambahkan *push-to-talk* / wake word & uji latensi end-to-end di MacBook M1.
- **Fase 3 (Memory, MCP & Mode Proaktif "Ultron Layer"):**
  - Aktifkan MCP tools (filesystem, kalender, email, web search) dengan *human-in-the-loop* approval untuk aksi sensitif.
  - Jadwalkan *morning briefing* Bahasa Indonesia dan watchdog kontekstual ringan.
