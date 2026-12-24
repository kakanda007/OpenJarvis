# ANDY Fase 2 — Trilingual Voice Pipeline (ID · EN · JA)

Fase 2 menambahkan dukungan **suara & teks 3 bahasa** ke ANDY tanpa memodifikasi file inti upstream OpenJarvis (`pyproject.toml`, `uv.lock`, dan `src/openjarvis/speech/` tetap bersih).

---

## Komponen Voice Stack

| Layer | Paket / Tool | Default | Catatan |
| :--- | :--- | :--- | :--- |
| **STT (Offline)** | `faster-whisper` (`ctranslate2` + `int8`) | `small` (~480 MB) | Multilingual `id`, `en`, `ja` (auto-detect) |
| **TTS (Utama)** | `edge-tts` (neural voice gratis) | `id-ID-ArdiNeural` · `en-GB-RyanNeural` · `ja-JP-KeitaNeural` | Gaya pria Jarvis, ganti suara otomatis per bahasa |
| **TTS (Fallback Offline Cowok)** | `piper-tts` (ONNX lokal) | `id_ID-news_tts-medium` · `en_GB-alan-medium` | 100% offline, sangat cepat (~0.15–0.45 dtk), tanpa fallback suara cewek |
| **TTS (Cadangan macOS `say`)** | macOS `say` | `Daniel` (`en_GB`) | Suara cewek (`Damayanti`/`Kyoko`) diblokir default (`ANDY_TTS_ALLOW_FEMALE_SAY=false`) |
| **Audio Playback** | macOS `afplay` | Built-in | Putar MP3 native |
| **Mic Capture** | `sounddevice` + `soundfile` | 16 kHz mono WAV | Push-to-Talk dengan VAD hening otomatis |

---

## Parameter di `configs/stive/.env.local`

```env
ANDY_LANGUAGE=auto                   # auto | id | en | ja
ANDY_STT_MODEL=small                 # base | small | medium
ANDY_STT_COMPUTE_TYPE=int8
ANDY_TTS_BACKEND=auto                # auto | edge | say
ANDY_TTS_VOICE_ID=id-ID-ArdiNeural
ANDY_TTS_VOICE_EN=en-GB-RyanNeural
ANDY_TTS_VOICE_JA=ja-JP-KeitaNeural
ANDY_TTS_RATE=+0%
ANDY_VAD_THRESHOLD=0.015
```

---

## Perintah Voice & Trilingual

```bash
# Cek status Ollama, ClassAI, STT/TTS, dan suara 3 bahasa
./scripts/stive_hybrid.sh status

# Tes TTS 3 bahasa langsung keluar di speaker MacBook
./scripts/stive_hybrid.sh speak --lang id "Halo Bos, ANDY siap membantu."
./scripts/stive_hybrid.sh speak --lang en "Good evening, Sir. All systems are online."
./scripts/stive_hybrid.sh speak --lang ja "こんばんは。アンディです。いつでも準備できています。"

# Perintah cepat deterministik (0 token) di 3 bahasa
./scripts/stive_hybrid.sh ask "jam berapa sekarang"
./scripts/stive_hybrid.sh ask "what time is it"
./scripts/stive_hybrid.sh ask "今何時"
./scripts/stive_hybrid.sh ask "ステータス確認"

# Chat teks dengan balasan bersuara
./scripts/stive_hybrid.sh chat --speak

# Sesi suara Push-to-Talk penuh (tekan Enter untuk bicara)
./scripts/stive_hybrid.sh voice
```

### Catatan Izin Mikrofon macOS
Saat pertama kali menjalankan `./scripts/stive_hybrid.sh voice`, macOS akan meminta izin akses **Microphone** untuk aplikasi Terminal / IDE. Aktifkan di **System Settings → Privacy & Security → Microphone** jika sebelumnya ditolak.
