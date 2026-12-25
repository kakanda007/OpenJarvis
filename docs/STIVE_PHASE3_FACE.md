# ANDY Fase 3.2 — Face Recognition Lokal Offline (`YuNet` + `SFace`)

Pengenalan wajah **100% lokal & offline** di Apple Silicon M1 tanpa `dlib` atau PyTorch, menggunakan model ONNX resmi OpenCV Zoo (`YuNet` ~230 KB + `SFace` ~37 MB).

---

## Privasi & Keamanan
- Hanya menyimpan **vektor embedding float 128-dimensi** di `~/.openjarvis/faces/embeddings.json` (bukan foto mentah).
- Semua file model & embedding berada di luar repositori Git.
- Kamera webcam 2D ditujukan untuk **personalisasi, sapaan otomatis ala Jarvis, dan *soft-lock*** (`--face-auth`), bukan pengganti Touch ID / password sistem.

---

## Dukungan Kacamata (Multi-Sample Enrollment)
Kacamata harian (minus/baca/bening) tetap dikenali dengan akurat menggunakan mode **`--append`**:
1. Daftarkan 5 sampel **tanpa kacamata** (hadap depan, sedikit kiri/kanan).
2. Tambahkan 5 sampel **pakai kacamata** dengan `--append`.
*(Kacamata hitam gelap / sunglasses dapat menurunkan skor kemiripan.)*

```bash
cd /Users/stive/Antigravity/Jarvis_Ultron/OpenJarvis

# 1. Unduh & siapkan model (sudah dijalankan saat setup)
./scripts/stive_hybrid.sh face warmup

# 2. Enroll wajah tanpa kacamata
./scripts/stive_hybrid.sh face enroll "Stive"

# 3. Tambah sampel pakai kacamata ke profil yang sama
./scripts/stive_hybrid.sh face enroll "Stive" --append

# 4. Lihat profil terdaftar
./scripts/stive_hybrid.sh face list

# 5. Tes verifikasi + sapaan suara ANDY
./scripts/stive_hybrid.sh face verify --speak

# 6. Kunci pintu masuk chat / voice dengan verifikasi wajah
./scripts/stive_hybrid.sh voice --face-auth
./scripts/stive_hybrid.sh chat --face-auth

# Hapus profil wajah jika perlu
./scripts/stive_hybrid.sh face delete "Stive"
```

### Izin Kamera macOS
Saat pertama kali mengakses webcam, macOS akan meminta izin **Camera** untuk Terminal. Jika sebelumnya ditolak, aktifkan di **System Settings → Privacy & Security → Camera**.
