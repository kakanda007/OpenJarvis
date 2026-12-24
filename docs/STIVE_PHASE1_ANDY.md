# ANDY (*Assistant Neural Digital Yourself*) — Fase 1 Hybrid Guide

ANDY adalah lapisan personalisasi Bahasa Indonesia dan arsitektur **3-Tier Hybrid** di atas OpenJarvis (branch `stive`) tanpa memodifikasi modul inti upstream (`cli/ask.py`, `cli/chat_cmd.py`, `engine/cloud.py`, maupun `learning/routing/`).

---

## Arsitektur 3-Tier Hybrid

```text
Input Pengguna (Bahasa Indonesia / Inggris)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Tier 0 — Deterministic Command Router (0 token, <100 ms) │
│   Waktu/tanggal WIB, status CPU/RAM/SSD/baterai, IP,     │
│   kontrol volume macOS, buka app allowlist, status git   │
└───────────────┬──────────────────────────────────────────┘
                │ (jika bukan perintah cepat)
                ▼
┌──────────────────────────────────────────────────────────┐
│ Hybrid Router (src/openjarvis/stive/router.py)           │
│   - Hormati prefix @local / @cloud dan flag --engine     │
│   - Hormati kata kunci privat (rahasia/pribadi/offline)  │
│   - Hitung skor kompleksitas (OpenJarvis + pola ID)      │
└───────┬──────────────────────────────────┬───────────────┘
        │ ringan / privat                  │ kompleks / fallback
        ▼                                  ▼
  Tier 1 — Lokal (Ollama)            Tier 2 — Cloud (ClassAI)
  qwen2.5:3b (~1.9 GB SSD)           router.classai.id/v1
  Gratis & privat di MacBook M1      claude-sonnet-5.5 / parameter
```

---

## File Penting Fase 1

- **Persona ANDY:** `configs/openjarvis/prompts/personas/andy-id.md` (dimuat lewat `[memory_files].soul_path` dan `[agent].default_system_prompt`).
- **Router Deterministik:** `src/openjarvis/stive/commands.py` (`shell=False`, allowlist aplikasi macOS).
- **Smart Hybrid Router:** `src/openjarvis/stive/router.py`.
- **CLI Terpadu:** `src/openjarvis/stive/cli.py` + wrapper `scripts/stive_hybrid.sh`.
- **Unit Test:** `tests/test_andy_hybrid.py`.

---

## Perintah Cepat

```bash
# Cek status Ollama lokal, model terpasang, ClassAI Router, dan persona ANDY
./scripts/stive_hybrid.sh status

# Simulasi keputusan routing (tanpa memanggil LLM)
./scripts/stive_hybrid.sh route "halo andy apa kabar"
./scripts/stive_hybrid.sh route "buatkan arsitektur microservice Python FastAPI dan analisis trade-off performanya"

# Perintah cepat deterministik (0 token)
./scripts/stive_hybrid.sh ask "jam berapa sekarang"
./scripts/stive_hybrid.sh ask "cek status mac"
./scripts/stive_hybrid.sh ask "buka chrome"
./scripts/stive_hybrid.sh ask "volume 40"
./scripts/stive_hybrid.sh ask "cek update openjarvis"

# Chat multi-turn hybrid otomatis
./scripts/stive_hybrid.sh chat

# Override manual per perintah atau inline prefix
./scripts/stive_hybrid.sh ask --engine ollama "Halo ANDY, jelaskan singkat apa itu RAM"
./scripts/stive_hybrid.sh ask --engine classai --model claude-sonnet-5.5 "Review arsitektur FastAPI"
./scripts/stive_hybrid.sh ask "@local Catatan pribadi saya..."
./scripts/stive_hybrid.sh ask "@cloud Ringkas strategi produk SaaS B2B"
```

### Slash Command di dalam `chat`
- `/status` — tampilkan status Ollama & ClassAI
- `/mode auto|ollama|classai` — ubah mode routing aktif
- `/model <nama>` — override model untuk sesi berjalan
- `/clear` — bersihkan riwayat percakapan
- `/exit` — keluar dari sesi obrolan
