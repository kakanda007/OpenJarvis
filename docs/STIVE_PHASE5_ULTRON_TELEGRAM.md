# Fase 5 — Ultron Layer & Telegram Bot Bridge

Fase 5 mengubah ANDY menjadi asisten **proaktif** (*Ultron Layer*) yang bisa memantau kondisi MacBook, menyusun *morning briefing* terjadwal, serta diakses jarak jauh dari HP melalui **Telegram Bot** (teks maupun *voice note*). Seluruh fitur memakai paket yang sudah ada di `.venv` (`python-telegram-bot`, `croniter`, `psutil`, `httpx`, `faster-whisper`, `av`) — **tanpa dependency baru**.

## 1. Ultron Layer (Proaktif & Watchdog)
- **`ultron briefing`**: merangkum cuaca lokal (Open-Meteo), 3 berita teknologi AI Indonesia terbaru (`ddgs`), catatan/memori aktif, serta kesehatan MacBook (baterai, RAM, SSD, Ollama, dan status commit `upstream/main`).
- **`ultron check`**: mengecek kondisi MacBook & Ollama dan memberi peringatan bila baterai rendah (tidak di-charge), RAM tinggi, SSD menipis, Ollama offline, atau ada pembaruan `upstream/main`.
- **`ultron start` / `stop` / `status`**: daemon ringan di background yang menjalankan watchdog berkala dan *morning briefing* sesuai jadwal cron (`ULTRON_BRIEFING_CRON`, default `0 8 * * *`), mengirim notifikasi macOS dan/atau push ke Telegram.

```bash
# Cek kondisi sistem & briefing langsung
./scripts/stive_hybrid.sh ultron check
./scripts/stive_hybrid.sh ultron briefing
./scripts/stive_hybrid.sh ultron briefing --speak --notify

# Jalankan daemon proaktif (mis. notifikasi macOS + push Telegram)
./scripts/stive_hybrid.sh ultron start --notify --telegram
./scripts/stive_hybrid.sh ultron status
./scripts/stive_hybrid.sh ultron stop
```

## 2. Setup Telegram Bot (Sekali Saja)
1. Buka Telegram → cari **`@BotFather`** → kirim `/newbot` → ikuti petunjuk sampai mendapatkan token (`123456:ABC...`).
2. Tambahkan ke `configs/stive/.env.local` (file ini di-ignore Git, **jangan di-commit**):
   ```env
   TELEGRAM_BOT_TOKEN=123456:ABC...
   TELEGRAM_VOICE_REPLY=auto
   ```
3. Jalankan bot di terminal:
   ```bash
   ./scripts/stive_hybrid.sh telegram start
   ```
4. Buka bot Anda di Telegram → kirim **`/myid`**. Bot akan membalas `User ID` dan `Chat ID` Anda.
5. Masukkan ID tersebut ke `configs/stive/.env.local` agar **hanya akun Anda** yang bisa mengakses ANDY (*fail-closed*):
   ```env
   TELEGRAM_ALLOWED_USER_IDS=123456789
   TELEGRAM_CHAT_ID=123456789
   ```
6. Restart `./scripts/stive_hybrid.sh telegram start`, lalu tes push dengan:
   ```bash
   ./scripts/stive_hybrid.sh telegram test-send "Halo dari MacBook!"
   ```

## Perintah di Telegram
- Teks atau **Voice Note** langsung (ditranskripsi lokal dengan `faster-whisper/large-v3-turbo` dan bisa dibalas suara MP3!).
- `/briefing`, `/status`, `/search <kata>`, `/mode auto|ollama|classai`, `/model <nama|reset>`, `/lang id|auto|en|ja|jv`, `/web auto|off`, `/voice auto|always|off`, `/remember <fakta>`, `/memory [kata]`, `/forget <id>`, `/profile [Field: Nilai]`, `/clear`, `/myid`.

## Keamanan
- **Fail-closed:** bila `TELEGRAM_ALLOWED_USER_IDS` kosong, semua perintah selain `/myid` ditolak otomatis.
- Notifikasi macOS memakai `osascript` dengan `argv` (aman dari karakter khusus / injeksi AppleScript).
- Token Telegram tidak pernah disimpan di Git.
