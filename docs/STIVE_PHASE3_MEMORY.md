# ANDY Fase 3.1 — Memori Jangka Panjang & Profil Pribadi (`USER.md` + `MEMORY.md` + SQLite FTS5)

Semua data pribadi disimpan **100% lokal** di `~/.openjarvis/` (di luar repositori Git) dan otomatis disuntikkan ke `SystemPromptBuilder` OpenJarvis setiap sesi — tanpa menyentuh file inti upstream.

---

## Struktur File Lokal (`~/.openjarvis/`)

| File | Fungsi |
| :--- | :--- |
| `USER.md` | Profil pengguna (Nama, Panggilan, Bahasa, Proyek, Preferensi) |
| `MEMORY.md` | Ringkasan otomatis memori terbaru (disesuaikan agar pas budget prompt ~2200 karakter) |
| `andy_memory.db` | Basis data SQLite + **FTS5** untuk pencarian memori cepat & presisi |

---

## Cara Pakai

### 1. Lewat Bahasa Alami (Text maupun Voice — 0 Token LLM!)
- **Menyimpan fakta:**
  - `"ingat bahwa saya sedang membangun proyek SaaS dengan FastAPI"`
  - `"remember that I prefer concise answers"`
  - `"覚えて：来週東京へ出張します"`
  - `"elinga yen aku seneng kopi ireng"`
- **Melihat daftar memori:** `"daftar memori"` / `"cek memori"` / `"list memory"`
- **Mencari memori:** `"cari memori fastapi"` / `"apa yang kamu ingat tentang kopi"`
- **Menghapus memori:** `"lupakan memori 1"` / `"hapus memori 1"`
- **Profil pengguna:** `"cek profil"` / `"set profil Nama: Stive"`

### 2. Lewat Perintah Wrapper
```bash
./scripts/stive_hybrid.sh profile show
./scripts/stive_hybrid.sh profile set Nama "Stive"
./scripts/stive_hybrid.sh profile set "Proyek Aktif" "ANDY AI Assistant"

./scripts/stive_hybrid.sh memory init
./scripts/stive_hybrid.sh memory add "Saya suka kopi hitam tanpa gula"
./scripts/stive_hybrid.sh memory list
./scripts/stive_hybrid.sh memory search kopi
./scripts/stive_hybrid.sh memory forget 1
```

### 3. Lewat Slash Command di Dalam `chat` / `voice`
- `/remember <fakta>` — simpan ke memori
- `/memory [kata]` — lihat daftar atau cari memori
- `/forget <id>` — hapus memori berdasarkan ID
- `/profile` atau `/profile Nama: Stive` — lihat / ubah profil
