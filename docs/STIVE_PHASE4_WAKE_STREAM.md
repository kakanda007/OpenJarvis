# Fase 4 — Wake Word (*"Hey Andy"*) + Streaming TTS

Fase 4 menambahkan interaksi suara **hands-free** tanpa menekan `[Enter]` serta **Streaming TTS per kalimat** agar ANDY mulai berbicara sejak kalimat pertama selesai dihasilkan LLM — **tanpa paket baru**.

## Fitur Utama
1. **Wake Word (*"Hey Andy"*):**
   - Standby ringan berbasis RMS (*energy-gated*): `faster-whisper` tidak dipanggil saat ruangan hening.
   - Mendukung kalimat **langsung** (*"Hey Andy, cuaca di Jakarta hari ini"*) maupun **dua langkah** (*"Hey Andy"* → bunyi *chime* → ucapkan perintah).
   - Mendukung variasi alami Indonesia/Inggris: `hey andy`, `hei andy`, `hai andy`, `halo andy`, `hello andy`, `ok andy`, `oke andy`, `hey andi`, `halo andi`, atau sapaan langsung *"Andy, ..."*.
2. **Kontrol Start / Stop / Pause / Resume / Off Listening:**
   - **Dari terminal lain:** `listen stop` / `listen off` (mematikan listener), `listen pause` (tutup mikrofon, lampu mic macOS mati), `listen resume` / `listen on` / `listen start` (aktifkan kembali), `listen status`.
   - **Di dalam jendela `listen`:** ketik `/stop`, `/off`, `/pause` (tutup mic), `/start`, `/on`, `/resume` (buka mic lagi), atau `/exit`.
   - **Lewat suara:** ucapkan *"andy stop"*, *"stop listening"*, *"stop mendengarkan"*, *"oke stop"*, *"berhenti dengar"*, *"andy off"*, *"istirahat dulu"*, *"matikan mikrofon"*, atau *"hey andy, stop"* untuk pause; *"exit"*, *"keluar"*, *"andy exit"*, *"hey andy, exit"*, atau *"matikan andy"* untuk keluar penuh.
3. **Streaming TTS per Kalimat (`SentenceChunker` + `StreamingTTSPlayer`):**
   - Token LLM di-stream langsung ke layar dan dipotong per kalimat tanpa memotong angka desimal (`26.4°C`), kurs (`Rp18.420`), versi (`3.15.3`), atau singkatan (`Dr.`, `Jl.`, `No.`).
   - Dua *worker thread* paralel mensintesis kalimat berikutnya sambil memutar kalimat sebelumnya (`pertama bunyi` jauh lebih cepat).
   - Bisa dimatikan per perintah dengan `--no-stream-tts` atau di chat/voice dengan `/stream off` / `/stream on`.

## Penggunaan

```bash
# Mulai mode hands-free (opsional tambah --face-auth)
./scripts/stive_hybrid.sh listen start
./scripts/stive_hybrid.sh listen start --face-auth

# Kontrol dari terminal lain kapan saja
./scripts/stive_hybrid.sh listen status
./scripts/stive_hybrid.sh listen pause    # Tutup mikrofon (listening OFF sementara)
./scripts/stive_hybrid.sh listen resume   # Buka mikrofon kembali (listening ON)
./scripts/stive_hybrid.sh listen stop     # Matikan listener sepenuhnya (alias: listen off)

# Tes Streaming TTS di perintah ask
./scripts/stive_hybrid.sh ask --speak "Jelaskan singkat apa itu DNS dalam 2 kalimat"
```

## Parameter Environment (`configs/stive/.env.local`)
| Variabel | Default | Fungsi |
| :--- | :--- | :--- |
| `ANDY_STT_BACKEND` | `auto` | `auto` (`mlx-whisper` GPU Metal di Apple Silicon) / `mlx` / `faster-whisper` |
| `ANDY_STT_MODEL` | `large-v3-turbo` | Model STT lokal (`large-v3-turbo` akurat, `small` ringan) |
| `ANDY_STT_HOTWORDS` | *(bawaan)* | Kosakata prioritas untuk `faster-whisper` |
| `ANDY_STREAM_TTS` | `true` | Streaming TTS per kalimat (`true` / `false`) |
| `ANDY_WAKE_CHIME` | `true` | Bunyi *chime* macOS saat wake/start/pause |
| `ANDY_WAKE_WORDS` | *(bawaan)* | Daftar wake word dipisahkan koma (opsional) |
