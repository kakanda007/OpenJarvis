# ANDY — *Assistant Neural Digital Yourself* (Fork OpenJarvis · Branch `stive`)

Kustomisasi **OpenJarvis** menjadi asisten pribadi bergaya **Jarvis** (tenang, loyal, sigap, sedikit *dry wit*) yang berjalan **hybrid (deterministik lokal + LLM lokal + LLM cloud)**, berfokus pada **Bahasa Indonesia** serta mendukung **English, 日本語, dan Basa Jawa**, diuji pada **MacBook Pro Apple M1 (16 GB RAM)**.

> **Branch aktif:** [`stive`](https://github.com/kakanda007/OpenJarvis/tree/stive)  
> Branch `main` dijaga bersih mengikuti `upstream/main` (`open-jarvis/OpenJarvis`) agar pembaruan upstream mudah dipantau dan digabungkan.

---

## Fitur Aktif (Fase 0 – 6)

### 1. 3-Tier Hybrid Routing (`auto` / `ollama` / `classai`)
- **Tier 0 — Deterministik Lokal (0 token, ~1–170 ms):** waktu & tanggal, jam dunia 20+ kota (Sydney, Tokyo, London, dll.), sapaan ringan (*"apa kabar"*, *"gimana kabarnya"*), status baterai/RAM/disk MacBook, IP lokal, kontrol volume, buka aplikasi macOS (`apple music`, Finder, dll.), status Git, serta perintah memori & profil. Pertanyaan cuaca natural lintas kota Indonesia (*"di Manado cuacanya gimana"*, *"di Medan gimana kondisinya"*) juga ditangani akurat.
- **Tier 1 — LLM Lokal (Ollama `qwen2.5:3b`):** percakapan ringan, privasi penuh, tanpa biaya API.
- **Tier 2 — LLM Cloud (ClassAI Router `https://router.classai.id/v1`):** tugas berat/reasoning lewat endpoint OpenAI-compatible dengan parameter `CLASSAI_API_KEY` dan `CLASSAI_MODEL` (default: `claude-sonnet-5.5`).

### 2. Suara Pria 4 Bahasa (`id` default, `en`, `ja`, `jv` / Basa Jawa)
- **Default terkunci ke Bahasa Indonesia (`id`)** agar STT **`mlx-whisper/large-v3-turbo`** (GPU Metal Apple Silicon, fallback `faster-whisper`) tidak salah menangkap ucapan pendek sebagai bahasa lain. Bisa diganti kapan saja ke bahasa lain atau mode **multi-bahasa (`auto`/`multi`)** lewat `./scripts/stive_hybrid.sh lang` atau `/lang default <bahasa>`.
- **Opsi 1 TTS Gratis (`edge-tts`):** suara pria `id-ID-ArdiNeural` (ID), `en-GB-RyanNeural` (EN), `ja-JP-KeitaNeural` (JA), `jv-ID-DimasNeural` (Jawa).
- **Opsi 2 TTS (`classai`):** via `POST /v1/audio/speech` — mendukung `elevenlabs-v4-turbo` (termasuk **Basa Jawa**) dan `openai-tts-mini` (`onyx`, hemat kredit). Cek katalog suara gratis lewat `./scripts/stive_hybrid.sh voices`.
- **Male-Only Voice Lock & Telemetry:** memblokir fallback suara perempuan (macOS `Damayanti`/`Kyoko` dan Piper ID perempuan) serta menampilkan waktu `loading TTS`, `ketik→speak`, dan durasi audio. Pelafalan kustom TTS (`ANDY_TTS_PRONUNCIATIONS="Stive=Steve,Ka=Kak"`) menjaga tampilan teks tetap `"Stive"`/`"Ka"` sementara suara membacanya natural `"Steve"`/`"Kak"`.

### 3. Memori Jangka Panjang Lokal (Fase 3.1)
- Disimpan **100% lokal di luar Git** (`~/.openjarvis/`): `USER.md` (profil pengguna), `MEMORY.md` (fakta jangka panjang), dan `andy_memory.db` (indeks **SQLite FTS5**).
- Otomatis di-inject ke konteks chat lintas sesi dengan perintah alami (`ingat bahwa ...`, `remember ...`, dll.) maupun slash command (`/remember`, `/memory`, `/forget`, `/profile`).

### 4. Face Recognition Lokal Offline (Fase 3.2)
- Menggunakan **OpenCV `YuNet` + `SFace`** (~370–426 ms per verifikasi di Apple M1).
- Hanya menyimpan vektor embedding 128-D di `~/.openjarvis/faces/embeddings.json` (bukan foto mentah).
- Mendukung multi-sampel `--append` (misalnya wajah tanpa kacamata + pakai kacamata) dan flag `--face-auth` saat memulai `chat` atau `voice`.

### 5. Hybrid Web Search Real-Time (Fase 3.3)
- Menggunakan **`ddgs`** (DuckDuckGo Search) yang sudah terpasang di `.venv` — **gratis & tanpa API key**, ditambah **Open-Meteo** gratis untuk cuaca real-time.
- Otomatis aktif untuk pertanyaan real-time (*cuaca*, *kurs*, *harga*, *berita hari ini*, *rilis terbaru*) atau paksa lewat `@web`, `search`, `--web`, dan `/search`.
- Dilengkapi perlindungan privasi (`@local`, `pribadi`, `rahasia`, `offline` tidak pernah dikirim ke internet) serta pembersihan URL mentah pada TTS.

### 6. Wake Word (*"Hey Andy"*) + Streaming TTS (Fase 4)
- **Hands-free tanpa `[Enter]`:** standby ringan berbasis energi (RMS); `faster-whisper` hanya dipanggil saat ada suara.
- **Kontrol penuh start/stop/pause/resume/off:** lewat CLI (`listen start|pause|resume|stop|off|status`), slash command (`/stop`, `/pause`, `/start`, `/exit`), maupun suara (*"stop listening"*, *"berhenti dengar"*, *"hey andy exit"*). Mikrofon macOS benar-benar dilepas saat *paused*.
- **Streaming TTS per kalimat:** mulai berbicara sejak kalimat pertama selesai di-stream LLM (`SentenceChunker` aman untuk angka `26.4°C`, `Rp18.420`, versi `3.15.3`).

### 7. *Ultron Layer* + Telegram Bot Bridge (Fase 5)
- **Briefing & Watchdog Proaktif (`ultron`):** merangkum cuaca lokal (Open-Meteo), berita utama, memori aktif, baterai/RAM/SSD, Ollama, dan update `upstream/main` — terjadwal via cron (`ULTRON_BRIEFING_CRON`) dengan notifikasi macOS & push Telegram.
- **Telegram Bot Bridge (`telegram`):** chat teks maupun **voice note** ke ANDY dari HP (`python-telegram-bot` + `faster-whisper`), terkunci *fail-closed* ke `TELEGRAM_ALLOWED_USER_IDS`.

### 8. Visual Console `v1.6.0` — Jarvis Core · 3D Avatar · 2D HUD (Fase 6)
- **3 Mode Visual (tab switcher):**
  - **`Jarvis Core` (default):** tampilan layar penuh ala Jarvis/Ultron dengan *orb* plasma 3D + partikel + reticle/dial 360° reaktif audio, toggle tema **`🔥 Ultron`** ↔ **`⚡ Jarvis`**, panel `TRANSCRIPT` yang bisa dilipat, serta telemetri live `SYSTEM` (CPU sparkline, RAM bar, MODEL, SPEED, EARS, VOICE, UPTIME via `/api/telemetry`) dan panel `NOW`.
  - **`3D Avatar`:** avatar pria Indonesia berkemeja Batik 3D (`~/.openjarvis/avatars/andy.glb`) berbasis Three.js dengan *lip-sync* 15 Oculus viseme + 19 ARKit morph targets, lengkap dengan skrip generator otomatis Blender 5.3 + MPFB2 ([`src/openjarvis/stive/blender_avatar.py`](src/openjarvis/stive/blender_avatar.py)).
  - **`2D HUD`:** ilustrasi/foto 2D lokal dengan *lip-sync* landmark wajah YuNet.
- **Pemilih AI & Mode `Compare`:** pilih `Auto (Hybrid)`, `Qwen (Lokal)`, `Claude (Cloud)`, atau **`Compare (Qwen vs Claude)`** untuk membandingkan jawaban keduanya berdampingan (*side-by-side*).
- **Mic Selector, Auto-Stop VAD & Info Suara Transparan:**
  - Dropdown `Mic` otomatis melewati mikrofon virtual (`BlackHole`, `Microsoft Teams Audio`, dll.) dan memprioritaskan `MacBook Pro Microphone`, dilengkapi meter level RMS real-time dan auto-stop saat hening.
  - Setiap balasan menampilkan badge asal suara & nama voice (mis. `Edge TTS (online gratis) · id-ID-ArdiNeural`, `ClassAI (cloud) · elevenlabs-v4-turbo · Ersa`, `Offline (Piper)`), tombol **`🔊 Putar`** ulang, **`⏹ Stop Suara`**, serta guard otomatis jika `Piper (Offline · khusus EN)` dipilih saat bahasa bukan Inggris.
- **Versi, Jam Live & Log Diagnostik:** menampilkan versi UI (`v1.6.0`), tanggal + jam live sampai detik (WIB), dan file log rotasi `~/.openjarvis/logs/andy_ui.log` yang bisa diunduh lewat tombol **`📋 Log`** (`GET /api/logs`).

---

## Arsitektur Singkat

```text
Input (Ketik / Push-to-Talk / Wake Word / Visual Console UI · STT mlx-whisper)
   │
   ├── [opsional] --face-auth (YuNet + SFace lokal)
   │
   ▼
ANDY Hybrid Router (src/openjarvis/stive/router.py)
   ├── Tier 0: Perintah deterministik macOS / jam dunia / memori (0 token)
   ├── Tier 1: Ollama lokal (qwen2.5:3b) — privat & cepat
   └── Tier 2: ClassAI Router (claude-sonnet-5.5) — reasoning kompleks
   │        └─ Konteks otomatis: persona ANDY + USER.md + MEMORY.md/FTS5
   ▼
Output (Teks + Visual Jarvis Core/3D/2D + TTS pria: edge-tts gratis / ClassAI ElevenLabs v4 / OpenAI onyx)
```

---

## Quick Start (MacBook Apple Silicon)

```bash
# 1. Pasang environment Python 3.12 (core)
uv sync --python 3.12 --no-default-groups

# 2. Pasang modul suara & pengenalan wajah (opsional sesuai kebutuhan)
./scripts/stive_hybrid.sh install-voice
./scripts/stive_hybrid.sh install-face

# 3. Siapkan konfigurasi lokal (TIDAK di-commit ke Git)
cp configs/stive/.env.example configs/stive/.env.local
# Isi CLASSAI_API_KEY & pilih CLASSAI_MODEL di configs/stive/.env.local
./scripts/stive_hybrid.sh init

# 4. Unduh model lokal (Ollama + Whisper + YuNet/SFace)
ollama pull qwen2.5:3b
./scripts/stive_hybrid.sh warmup-stt
./scripts/stive_hybrid.sh face warmup
```

### Perintah Harian

```bash
# Cek status sistem, model, TTS, dan estimasi latency
./scripts/stive_hybrid.sh status

# Lihat atau ubah bahasa default permanen (default: id; pilihan: id | multi/auto | en | ja | jv)
./scripts/stive_hybrid.sh lang
./scripts/stive_hybrid.sh lang multi
./scripts/stive_hybrid.sh lang id

# Tanya sekali / chat interaktif (dengan atau tanpa suara & verifikasi wajah)
./scripts/stive_hybrid.sh ask "buka apple music"
./scripts/stive_hybrid.sh ask --speak "kalo di sydney jam berapa ya"
./scripts/stive_hybrid.sh chat --speak --face-auth

# Mode suara Push-to-Talk & Wake Word hands-free ("Hey Andy")
./scripts/stive_hybrid.sh voice --face-auth
./scripts/stive_hybrid.sh listen start
./scripts/stive_hybrid.sh listen pause    # Tutup mikrofon (OFF sementara)
./scripts/stive_hybrid.sh listen resume   # Buka mikrofon lagi (ON)
./scripts/stive_hybrid.sh listen stop     # Matikan listener (alias: listen off)
./scripts/stive_hybrid.sh listen status

# Tes TTS & lihat daftar suara ClassAI Router (gratis)
./scripts/stive_hybrid.sh speak --tts-backend edge --lang id "Halo Ka, ANDY siap membantu."
./scripts/stive_hybrid.sh speak --tts-backend edge --lang jv "Sugeng enjang Ka, kula ANDY."
./scripts/stive_hybrid.sh speak --tts-backend classai --tts-model elevenlabs-v4-turbo --lang id "Halo Ka."
./scripts/stive_hybrid.sh voices --model elevenlabs-v4 --gender pria

# Kelola profil & memori lokal
./scripts/stive_hybrid.sh profile set Nama "Stive"
./scripts/stive_hybrid.sh profile show
./scripts/stive_hybrid.sh memory list
./scripts/stive_hybrid.sh memory search ANDY

# Daftar & verifikasi wajah (tambahkan --append saat memakai kacamata)
./scripts/stive_hybrid.sh face enroll "Stive"
./scripts/stive_hybrid.sh face enroll "Stive" --append
./scripts/stive_hybrid.sh face verify --speak

# Ultron Layer (briefing, watchdog, daemon) & Telegram Bot
./scripts/stive_hybrid.sh ultron check
./scripts/stive_hybrid.sh ultron briefing --speak --notify
./scripts/stive_hybrid.sh ultron start --notify --telegram
./scripts/stive_hybrid.sh telegram status
./scripts/stive_hybrid.sh telegram start

# Visual Console (Jarvis Core default, 3D Avatar, 2D HUD)
./scripts/stive_hybrid.sh ui                 # Buka UI (default: Jarvis Core)
./scripts/stive_hybrid.sh ui --view 3d       # Buka langsung mode 3D Avatar
./scripts/stive_hybrid.sh ui --view 2d       # Buka langsung mode 2D HUD
./scripts/stive_hybrid.sh ui status          # Cek versi, waktu build, view default, & lokasi log

# (Opsional) Generate ulang avatar 3D Batik di Blender 5.3 + MPFB2
/Applications/Blender.app/Contents/MacOS/Blender --background --python src/openjarvis/stive/blender_avatar.py
```

> **Catatan singkat:** Di dalam `chat`/`voice`/`listen`, tersedia slash command: `/status`, `/mode auto|ollama|classai`, `/model <nama-model|reset>`, `/lang id|auto|en|ja|jv`, `/lang default <bahasa>`, `/speak on|off`, `/stream on|off`, `/tts auto|edge|classai|piper`, `/search <kata>`, `/web auto|off`, `/remember <fakta>`, `/memory [kata]`, `/forget <id>`, `/profile [Field: Nilai]`, `/stop`, `/start`, `/exit`.

---

## Dokumentasi Detail (Branch `stive`)

- [Fase 0 — Rencana & Setup Hybrid ClassAI](docs/STIVE_PHASE0_PLAN.md)
- [Fase 1 — Persona ANDY & 3-Tier Router](docs/STIVE_PHASE1_ANDY.md)
- [Fase 2 — Voice (STT/TTS) Multi-Bahasa](docs/STIVE_PHASE2_VOICE.md)
- [Fase 3.1 — Memori Jangka Panjang Lokal](docs/STIVE_PHASE3_MEMORY.md)
- [Fase 3.2 — Face Recognition Lokal Offline](docs/STIVE_PHASE3_FACE.md)
- [Fase 3.3 — Hybrid Web Search (`ddgs`)](docs/STIVE_PHASE3_SEARCH.md)
- [Fase 4 — Wake Word ("Hey Andy") & Streaming TTS](docs/STIVE_PHASE4_WAKE_STREAM.md)
- [Fase 5 — Ultron Layer & Telegram Bot Bridge](docs/STIVE_PHASE5_ULTRON_TELEGRAM.md)
- [Katalog ClassAI Router Images API (54 Model Gambar)](docs/CLASSAI_IMAGE_API.md)

### Roadmap Berikutnya (Terinspirasi OpenAI Skydive & Ekosistem macOS)
- **Tahap A — Vision Mode (`👁 Lihat Layar`) + Hands-Free & Barge-In:**
  - Tangkap layar macOS (`screencapture` / ScreenCaptureKit) → analisa dengan model Vision via ClassAI Router agar ANDY bisa membaca error terminal, kode, dokumen, atau grafik yang sedang terbuka.
  - Mode *hands-free* langsung di Visual Console (`Jarvis Core`) termasuk *barge-in* (memotong suara ANDY saat Ka mulai bicara).
- **Tahap B — Pilot Mode (Kontrol Desktop macOS Aman):**
  - Aksi kontrol layar lintas aplikasi (klik, ketik, scroll, navigasi) yang terinspirasi *Pilot Mode* Skydive.
  - *Guardrail* ketat: konfirmasi eksplisit sebelum aksi sensitif (hapus file, kirim email/pesan, ubah konfigurasi), gerak mouse atau tekan `Esc` langsung menghentikan pilot seketika, serta audit log lengkap ke `andy_ui.log`.
- **Tahap C — Floating Pill, Screen Annotation Overlay & Aksi Native macOS:**
  - Jendela *floating pill* tipis + global hotkey (`⌥ + Space`) dan overlay anotasi transparan di layar untuk menyorot/menunjuk bagian UI secara real-time.
  - Integrasi aksi produktivitas macOS native (clipboard, Apple Notes, Reminders, Calendar, Mail) + konektor MCP.
- **Integrasi ClassAI Images API (`/imagine`):** generate & edit gambar langsung dari CLI, Visual Console, dan Telegram menggunakan referensi [`docs/CLASSAI_IMAGE_API.md`](docs/CLASSAI_IMAGE_API.md).

---

## Sinkronisasi dengan Upstream `open-jarvis/OpenJarvis`

```bash
git fetch upstream
git log HEAD..upstream/main --oneline
git checkout stive && git merge upstream/main
```

---

## README Asli OpenJarvis (Upstream)

<div align="center">
  <img alt="OpenJarvis" src="assets/OpenJarvis_Horizontal_Logo.png" width="400">

  <p><i>Personal AI, On Personal Devices.</i></p>

  <p>
    <a href="https://arxiv.org/abs/2605.17172"><img src="https://img.shields.io/badge/arXiv-2605.17172-b31b1b.svg" alt="arXiv"></a>
    <a href="https://openjarvis.stanford.edu/"><img src="https://img.shields.io/badge/project-OpenJarvis-blue" alt="Project"></a>
    <a href="https://open-jarvis.github.io/OpenJarvis/"><img src="https://img.shields.io/badge/docs-mkdocs-blue" alt="Docs"></a>
    <img src="https://img.shields.io/badge/python-%3E%3D3.11-blue" alt="Python">
    <img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="License">
    <a href="https://discord.gg/CMVBmDQ5Fj"><img src="https://img.shields.io/badge/discord-join-7289da?logo=discord&logoColor=white" alt="Discord"></a>
    <a href="https://x.com/OpenJarvisAI"><img src="https://img.shields.io/badge/X-@OpenJarvisAI-black?logo=x&logoColor=white" alt="X / Twitter"></a>
  </p>
</div>

---

<div align="center">
  <img alt="OpenJarvis demo reel" src="assets/openjarvis_demo_reel.webp" width="75%">
</div>

---

> **[Documentation](https://open-jarvis.github.io/OpenJarvis/)**
>
> **[Project Site](https://openjarvis.stanford.edu/)**
>
> **[Paper](https://arxiv.org/abs/2605.17172)**
>
> **[Leaderboard](https://open-jarvis.github.io/OpenJarvis/leaderboard/)**
>
> **[Roadmap](https://open-jarvis.github.io/OpenJarvis/development/roadmap/)**

## Why OpenJarvis?

Personal AI agents are exploding in popularity, but nearly all of them still route intelligence through cloud APIs. Your "personal" AI continues to depend on someone else's server. At the same time, our [Intelligence Per Watt](https://www.intelligence-per-watt.ai/) research showed that local language models already handle 88.7% of single-turn chat and reasoning queries, with intelligence efficiency improving 5.3× from 2023 to 2025. The models and hardware are increasingly ready. What has been missing is the software stack to make local-first personal AI practical.

OpenJarvis is that stack. It is a framework for local-first personal AI, built around three core ideas: shared primitives for building on-device agents; evaluations that treat energy, FLOPs, latency, and dollar cost as first-class constraints alongside accuracy; and a learning loop that improves models using local trace data. The goal is simple: make it possible to build personal AI agents that run locally by default, calling the cloud only when truly necessary. OpenJarvis aims to be both a research platform and a production foundation for local AI, in the spirit of PyTorch.

## Installation

Pick your platform and run one command. Each installer handles [uv](https://docs.astral.sh/uv/), the Python venv, Ollama, and a starter model — about 3 minutes on broadband.

| Platform | One-liner |
|---|---|
| **macOS · Linux · WSL2** | `curl -fsSL https://open-jarvis.github.io/OpenJarvis/install.sh \| bash` |
| **Native Windows** | `irm https://open-jarvis.github.io/OpenJarvis/install.ps1 \| iex` |
| **Desktop GUI** | Download `.exe` / `.dmg` / `.deb` / `.rpm` / `.AppImage` from the [latest release](https://github.com/open-jarvis/OpenJarvis/releases/latest) |

See our [Code signing policy](docs/code-signing.md) for Windows signing status,
release approval, and privacy information.

Then `jarvis` to start. The Rust extension and larger models continue downloading in the background; `jarvis doctor` shows status.

Prefer to read the installer before it runs? See [Review before you run](https://open-jarvis.github.io/OpenJarvis/getting-started/install/#review-before-you-run).

Platform-specific notes (WSL2 setup, native-Windows scheduled-task service, desktop prerequisites, manual / contributor install): see the [installation docs](https://open-jarvis.github.io/OpenJarvis/getting-started/install/).

## Quick Start

```bash
jarvis                          # start chatting (default: chat-simple)
jarvis gui                      # start the graphical browser interface
jarvis init --preset <name> --force  # replace config with a starter preset
```

`jarvis gui` starts the local API server and frontend, then opens the graphical
chat interface in your default browser. It requires Node.js 22+ and is
available from a source checkout; packaged desktop installers are available
from the [latest release](https://github.com/open-jarvis/OpenJarvis/releases/latest).

> Prefix `jarvis ...` with `uv run`, or `source .venv/bin/activate` first.

| Preset | What it does |
|---|---|
| `morning-digest-mac` / `morning-digest-linux` / `morning-digest-minimal` | Spoken daily briefing from email, calendar, health, news |
| `deep-research` | Multi-hop research across indexed docs with citations |
| `code-assistant` | Agent with code execution, file I/O, and shell access |
| `scheduled-monitor` | Stateful agent on a schedule with memory |
| `chat-simple` | Lightweight conversation, no tools |

Example:

```bash
jarvis init --preset morning-digest-mac --force
jarvis connect gdrive          # one OAuth covers Gmail / Calendar / Tasks
jarvis digest --fresh          # generate and play your first briefing
```

Per-preset deep dives: [morning digest](https://open-jarvis.github.io/OpenJarvis/user-guide/morning-digest/) · [deep research](https://open-jarvis.github.io/OpenJarvis/user-guide/deep-research/) · [code assistant](https://open-jarvis.github.io/OpenJarvis/user-guide/code-assistant/) · [scheduled monitor](https://open-jarvis.github.io/OpenJarvis/user-guide/scheduled-monitor/) · [chat simple](https://open-jarvis.github.io/OpenJarvis/user-guide/chat-simple/) · or the full [quickstart guide](https://open-jarvis.github.io/OpenJarvis/getting-started/quickstart/).

### Skills

Skills teach agents how to better use tools and improve their reasoning. Every skill is a tool — agents discover them from a catalog and invoke them on demand.

```bash
# Install skills from public sources
jarvis skill install hermes:arxiv
jarvis skill sync hermes --category research

# Use skills with any agent
jarvis ask "Use the code-explainer skill to explain this Python code: for i in range(5): print(i*2)"

# Optimize skills from your trace history
jarvis optimize skills --policy dspy

# Benchmark the impact
jarvis bench skills --max-samples 5 --seeds 42
```

Import from [Hermes Agent](https://github.com/NousResearch/hermes-agent) (~150 skills), [OpenClaw](https://github.com/openclaw/skills) (~13,700 community skills), or any GitHub repo. Skills follow the [agentskills.io](https://agentskills.io/specification) open standard.

See the [Skills User Guide](https://open-jarvis.github.io/OpenJarvis/user-guide/skills/) and [Skills Tutorial](https://open-jarvis.github.io/OpenJarvis/tutorials/skills-workflow/) for details.

### Built-in Agents

OpenJarvis ships with eight built-in agents across three execution modes (on-demand, scheduled, continuous):

| Agent | Type | What it does |
|-------|------|-------------|
| `morning_digest` | Scheduled | Daily briefing from email, calendar, health, news — with TTS audio |
| `deep_research` | On-demand | Multi-hop research with citations across web and local docs |
| `monitor_operative` | Continuous | Long-horizon monitoring with memory, compression, and retrieval |
| `orchestrator` | On-demand | Multi-turn reasoning with automatic tool selection |
| `native_react` | On-demand | ReAct (Thought-Action-Observation) loop agent |
| `operative` | Continuous | Persistent autonomous agent with state management |
| `native_openhands` | On-demand | CodeAct — generates and executes Python code |
| `simple` | On-demand | Single-turn chat, no tools |

See the [User Guide](https://open-jarvis.github.io/OpenJarvis/user-guide/morning-digest/) and [Tutorials](https://open-jarvis.github.io/OpenJarvis/tutorials/) for detailed setup instructions.

Full documentation — including Docker deployment, cloud engines, development setup, and tutorials — at **[open-jarvis.github.io/OpenJarvis](https://open-jarvis.github.io/OpenJarvis/)**.

## Community

- **GitHub:** [github.com/open-jarvis/OpenJarvis](https://github.com/open-jarvis/OpenJarvis)
- **Discord:** [discord.gg/CMVBmDQ5Fj](https://discord.gg/CMVBmDQ5Fj)
- **X / Twitter:** [@OpenJarvisAI](https://x.com/OpenJarvisAI)
- **Docs:** [open-jarvis.github.io/OpenJarvis](https://open-jarvis.github.io/OpenJarvis/)

## Contributing

We welcome contributions! See the [Contributing Guide](CONTRIBUTING.md) for incentives, contribution types, and the PR process.

Quick start for contributors:

```bash
git clone https://github.com/open-jarvis/OpenJarvis.git
cd OpenJarvis
uv sync --extra dev
uv run pre-commit install
uv run pytest tests/ -v
```

Browse the [Roadmap](https://open-jarvis.github.io/OpenJarvis/development/roadmap/) for areas where help is needed. Comment **"take"** on any issue to get auto-assigned.

## About

OpenJarvis is part of [Intelligence Per Watt](https://www.intelligence-per-watt.ai/), a research initiative studying the intelligence efficiency of AI systems. The project is developed at [Hazy Research](https://hazyresearch.stanford.edu/) and the [Scaling Intelligence Lab](https://scalingintelligence.stanford.edu/) at [Stanford SAIL](https://ai.stanford.edu/).

## Sponsors

<p>
  <a href="https://www.laude.org/">Laude Institute</a> &bull;
  <a href="https://datascience.stanford.edu/marlowe">Stanford Marlowe</a> &bull;
  <a href="https://cloud.google.com/">Google Cloud Platform</a> &bull;
  <a href="https://lambda.ai/">Lambda Labs</a> &bull;
  <a href="https://ollama.com/">Ollama</a> &bull;
  <a href="https://research.ibm.com/">IBM Research</a> &bull;
  <a href="https://hai.stanford.edu/">Stanford HAI</a>
</p>

## Citation
```bibtex
@misc{saadfalcon2026openjarvispersonalaipersonal,
      title={OpenJarvis: Personal AI, On Personal Devices}, 
      author={Jon Saad-Falcon and Avanika Narayan and Robby Manihani and Tanvir Bhathal and Herumb Shandilya and Hakki Orhun Akengin and Gabriel Bo and Andrew Park and Matthew Hart and Caia Costello and Chuan Li and Christopher Ré and Azalia Mirhoseini},
      year={2026},
      eprint={2605.17172},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.17172}, 
}
```

## License

[Apache 2.0](LICENSE)
