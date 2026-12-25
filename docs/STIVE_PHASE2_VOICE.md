# ANDY Fase 2 — Voice Pipeline 4 Bahasa (ID · EN · JA · JV / Basa Jawa)

Mendukung **2 pilihan TTS utama (100% suara pria)** tanpa menyentuh file inti upstream OpenJarvis:

- **Opsi 1 — `edge` (Gratis):**
  - `id`: `id-ID-ArdiNeural` (pria)
  - `en`: `en-GB-RyanNeural` (pria British)
  - `ja`: `ja-JP-KeitaNeural` (pria)
  - `jv` (Jawa): `jv-ID-DimasNeural` (pria)
  - Menggunakan `connect_timeout=15` agar tidak mudah timeout.
- **Opsi 2 — `classai` (Kredit `router.classai.id/v1/audio/speech`):**
  - Mendukung `elevenlabs-v4`, `elevenlabs-v4-turbo` *(dukungan **Bahasa Jawa** native!)*, `elevenlabs-flash`, `elevenlabs-v2`, `openai-tts`, `openai-tts-hd`, `openai-tts-mini`.
  - Default pria: ID `Ersa`, EN `George`, JA `Roger`, JV `Bowo` (otomatis `onyx` saat memakai `openai-tts*`).
  - Cek seluruh suara tersedia secara gratis via `./scripts/stive_hybrid.sh voices`.
- **Fallback Offline Pria:**
  - `en`: Piper `en_GB-alan-medium` → macOS `Daniel` (pria British).
  - `id` / `jv` / `ja`: **suara wanita bawaan (`Damayanti`, `Kyoko`, `id_ID-news_tts-medium`) dinonaktifkan default** (`ANDY_TTS_ALLOW_FEMALE_SAY=false`) agar suara ANDY tidak pernah mendadak berubah jadi wanita.

---

## Perintah Penting

```bash
# Cek status semua backend (Ollama, ClassAI, STT, TTS Opsi 1 & Opsi 2)
./scripts/stive_hybrid.sh status

# Lihat katalog engine & daftar suara pria ElevenLabs v4 di ClassAI (GRATIS, read-only)
./scripts/stive_hybrid.sh voices
./scripts/stive_hybrid.sh voices --model elevenlabs-v4 --gender pria
./scripts/stive_hybrid.sh voices --model elevenlabs-v4 --gender pria --search bowo

# Opsi 1 (Gratis — edge-tts pria, termasuk Basa Jawa)
./scripts/stive_hybrid.sh speak --tts-backend edge --lang id "Halo Bos, ANDY siap membantu."
./scripts/stive_hybrid.sh speak --tts-backend edge --lang jv "Sugeng enjang Bos, kula ANDY."
./scripts/stive_hybrid.sh voice --tts-backend edge

# Opsi 2 (ClassAI Router — ElevenLabs v4 Turbo / OpenAI TTS)
./scripts/stive_hybrid.sh speak --tts-backend classai --lang id "Halo Bos, ini suara ElevenLabs v4."
./scripts/stive_hybrid.sh speak --tts-backend classai --tts-model elevenlabs-v4-turbo --lang jv "Sugeng enjang Bos."
./scripts/stive_hybrid.sh speak --tts-backend classai --tts-model openai-tts-mini --tts-voice onyx --lang id "Halo Bos."
./scripts/stive_hybrid.sh voice --tts-backend classai
```

### Slash Command di dalam `chat` / `voice`
- `/tts auto|edge|classai|piper|say` — pindah Opsi 1 / Opsi 2 langsung saat ngobrol
- `/tts-model elevenlabs-v4-turbo` (atau `openai-tts-mini`)
- `/tts-voice <voice_id>`
- `/lang auto|id|en|ja|jv`
