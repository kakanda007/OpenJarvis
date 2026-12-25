# ClassAI Router — Images API Reference

Referensi resmi endpoint pembuatan dan pengeditan gambar melalui **ClassAI Router** (`https://router.classai.id/v1`), memakai `CLASSAI_API_KEY` dan kredit yang sama dengan chat & TTS.

## 1. Status Verifikasi Live (2026-12-25)

| Pemeriksaan | Hasil | Keterangan |
| :--- | :--- | :--- |
| `GET /v1/models` | `200 OK` | API key aktif. Endpoint ini hanya mendaftar 166 model chat/LLM (model gambar tidak tercantum di sini). |
| `GET /v1/images/models` | `404 Not Found` | Endpoint GET katalog gambar tidak disediakan. |
| `POST /v1/images/generations` | **LIVE & terautentikasi** | Uji validasi prompt kosong mengembalikan `400 {"error":{"message":"Write a prompt first."}}` (**0 kredit terpakai**). |

## 2. Endpoints & Billing

- **Generate gambar**: `POST https://router.classai.id/v1/images/generations`
- **Edit gambar (referensi)**: `POST https://router.classai.id/v1/images/edits`
- Kompatibel langsung dengan **OpenAI SDK**.
- **Skema tagihan**: ditagih per gambar yang berhasil keluar (*failed images aren't charged*). Model bertanda `≈` ditagih berdasarkan token aktual (angka di tabel adalah kisaran tipikal).

## 3. Parameter Request

| Field | Wajib | Deskripsi |
| :--- | :---: | :--- |
| `model` | Ya | Model ID dari tabel katalog di bawah. |
| `prompt` | Ya | Deskripsi gambar yang ingin dibuat/diedit (maks **4.000 karakter**). |
| `aspect_ratio` | Tidak | `1:1`, `4:5`, `3:4`, `2:3`, `9:16`, `4:3`, `3:2`, `16:9`, `21:9` (atau kirim `size` mis. `1024x1536`). Khusus **GPT Image 1.x**: `1:1`, `3:2`, `2:3` saja. |
| `resolution` | Tidak | `1K` · `2K` · `3K` · `4K` tergantung model (default: ukuran terkecil). Pada model `≈`, ukuran lebih besar lebih mahal. |
| `quality` | Tidak | Khusus model resmi OpenAI (`gpt-image-*`, `chatgpt-image`): `low` · `medium` · `high` (default: `medium`). |
| `n` | Tidak | Jumlah gambar per request, `1–4` (tiap gambar ditagih). |
| `image` | Tidak | Array URL `https://` atau data URI gambar referensi (maks **10 MB** per gambar). `flux-kontext-pro`, `flux-kontext-max`, dan `firered-image-edit` **wajib 1 gambar** (*edit-only*). `flux-1-dev` **text-only**. |
| `response_format` | Tidak | `b64_json` (default, sekaligus menyertakan `url`) atau `url` (link aktif **24 jam**). |

## 4. Katalog Lengkap 54 Model

### Google (7)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `nano-banana-pro` | Nano Banana Pro | ≈ 26,7–46,3 jt kredit | 1K · 2K · 4K | 15–40 s |
| `nano-banana-2.1` | Nano Banana 2.1 | ≈ 8–15,7 jt kredit | 1K · 2K · 4K | 10–25 s |
| `nano-banana-2` | Nano Banana 2 | ≈ 13–27,7 jt kredit | 1K · 2K · 4K | 10–25 s |
| `nano-banana-2-lite` | Nano Banana 2 Lite | ≈ 6,3 jt kredit | 1K | 5–10 s |
| `nano-banana` | Nano Banana | ≈ 7 jt kredit | 1K | 8–15 s |
| `imagen-4` | Imagen 4 | 7 jt kredit | 1K | 10–25 s |
| `nano-banana-3` | Nano Banana 3 | 6,3 jt kredit | 1K | 10–30 s |

### OpenAI (7)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `gpt-image-2.5-flare` | GPT Image 2.5 Flare | ≈ 3,3–30 jt kredit | 1K · 2K · low/medium/high | 10–45 s |
| `gpt-image-2.5-sunburst` | GPT Image 2.5 Sunburst | ≈ 3,3–30 jt kredit | 1K · 2K · low/medium/high | 15–150 s |
| `gpt-image-2` | GPT Image 2 | ≈ 3,3–119 jt kredit | 1K · 2K · low/medium/high | 20–240 s |
| `gpt-image-2.5` | GPT Image 2.5 Lite | 6,3 jt kredit | 1K · 2K · 4K | 30–150 s |
| `gpt-image-2.6-flare` | GPT Image 2.6 Flare | 3,3 jt kredit | 1K · 2K · 4K | 20–60 s |
| `gpt-image-2.6-sunburst` | GPT Image 2.6 Sunburst | 3,3 jt kredit | 1K · 2K · 4K | 20–60 s |
| `dall-e-3` | DALL·E 3 | 5,3 jt kredit | 1K | 10–30 s |

### Microsoft (4)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `mai-image-2.6` | MAI-Image 2.6 | 24,3 jt kredit | 1K | 20–40 s |
| `mai-image-2.6-flash` | MAI-Image 2.6 Flash | 12,3 jt kredit | 1K | 12–20 s |
| `mai-image-2.7` | MAI-Image 2.7 | 4,7 jt kredit | 1K · 2K | 10–30 s |
| `mai-image-2.7-flash` | MAI-Image 2.7 Flash | 3,3 jt kredit | 1K · 2K | 5–15 s |

### ByteDance — Seedream (6)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `seedream-5-pro` | Seedream 5.0 Pro | 17 jt kredit | 1K · 2K | 110–140 s |
| `seedream-5` | Seedream 5.0 | 7,3 jt kredit | 2K · 3K | 30–40 s |
| `seedream-5-flash` | Seedream 5.0 Flash | 3,7 jt kredit | 1K · 2K | 15–20 s |
| `seedream-4.5` | Seedream 4.5 | 8,3 jt kredit | 2K · 4K | 8–20 s |
| `seedream-4` | Seedream 4.0 | 7,3 jt kredit | 1K · 2K · 4K | 7–15 s |
| `seedream-5.5` | Seedream 5.5 | 3,3 jt kredit | 1K · 2K | 10–30 s |

### Kuaishou (1)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `kling-v4-image` | Kling Image 4 | 9,7 jt kredit | 2K · 4K | 15–40 s |

### Black Forest Labs — FLUX (10)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `flux-2-max` | FLUX.2 Max | 14,3 jt kredit | 1K · 2K | 8–15 s |
| `flux-2-pro` | FLUX.2 Pro | 6,3 jt kredit | 1K · 2K | 5–10 s |
| `flux-2-flex` | FLUX.2 Flex | 12,3 jt kredit | 1K · 2K | 15–40 s |
| `flux-2-klein` | FLUX.2 Klein | 3,3 jt kredit | 1K · 2K | 2–6 s |
| `flux-1-dev` | FLUX.1 Dev | 4,3 jt kredit | 1K · text-only | 5–8 s |
| `flux-kontext-max` | FLUX Kontext Max | 14,3 jt kredit | 1K · needs 1 image | 8–15 s |
| `flux-kontext-pro` | FLUX Kontext Pro | 7,3 jt kredit | 1K · needs 1 image | 6–12 s |
| `flux-3` | FLUX 3 | 6,7 jt kredit | 1K · 2K | 10–30 s |
| `flux-3-klein` | FLUX 3 Klein | 3,3 jt kredit | 1K · 2K · 4K | 5–15 s |
| `flux-3.1` | FLUX 3.1 | 5,7 jt kredit | 1K · 2K · 4K | 10–40 s |

### Alibaba (6)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `qwen-image-3.0` | Qwen Image 3.0 | 3,7 jt kredit | 1K · 2K | 10–30 s |
| `qwen-image-3.0-pro` | Qwen Image 3.0 Pro | 5 jt kredit | 1K · 2K | 15–40 s |
| `qwen-image-2.0` | Qwen Image 2.0 | 3,7 jt kredit | 1K · 2K | 10–30 s |
| `wan-2.7-image` | Wan 2.7 Image | 3,7 jt kredit | 2K | 10–30 s |
| `wan-2.7-image-pro` | Wan 2.7 Image Pro | 9,3 jt kredit | 2K | 15–40 s |
| `z-image-turbo` | Z-Image Turbo | 3,3 jt kredit | 1K | 3–10 s |

### MiniMax (2)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `minimax-h3-image` | MiniMax H3 Image | 4 jt kredit | 1K · 2K · 4K | 15–40 s |
| `minimax-h3-image-fast` | MiniMax H3 Image Fast | 7 jt kredit | 1K · 2K · 4K | 8–25 s |

### xAI (3)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `grok-imagine-image` | Grok Imagine | 3,3 jt kredit | 1K · 2K | 5–20 s |
| `grok-imagine-image-quality` | Grok Imagine Quality | 7 jt kredit | 1K · 2K | 10–30 s |
| `grok-imagine-image-2` | Grok Imagine 2.0 | 8 jt kredit | 1K · 2K | 10–30 s |

### Meta, Z.ai, Tencent, RedNote & Lainnya (8)
| Model ID | Nama | Kredit / Gambar | Opsi | Estimasi Waktu |
| :--- | :--- | :--- | :--- | :--- |
| `muse-image-2` | Muse Image 2 · Meta | 3,3 jt kredit | 1K | 5–20 s |
| `muse-image-1` | Muse Image 1.0 · Meta | 3,3 jt kredit | 1K | 5–20 s |
| `glm-image` | GLM-Image · Z.ai | 3,3 jt kredit | 1K | 10–40 s |
| `cogview-4` | CogView-4 · Z.ai | 3,3 jt kredit | 1K | 5–20 s |
| `hunyuan-image-3.5` | Hunyuan Image 3.5 · Tencent | 3,3 jt kredit | 1K · 2K · 4K | 15–40 s |
| `firered-image-edit` | FireRed Image Edit · rednote | 7,7 jt kredit | 1K · needs 1 image | 5–20 s |
| `chroma-1-hd` | Chroma1-HD · Lodestones | 3,3 jt kredit | 1K | 5–20 s |
| `krea-2-turbo` | Krea 2 Turbo · Krea | 7,7 jt kredit | 1K | 5–15 s |

## 5. Rekomendasi Pilihan untuk ANDY

- **Paling cepat & hemat (harian / uji cepat)**: `flux-2-klein` (3,3 jt kredit, 2–6 s) atau `z-image-turbo` (3,3 jt kredit, 3–10 s).
- **Hemat tapi bisa 4K**: `flux-3-klein` (3,3 jt kredit, 1K/2K/4K, 5–15 s), `gpt-image-2.6-flare` (3,3 jt kredit, 1K/2K/4K), atau `hunyuan-image-3.5` (3,3 jt kredit, 1K/2K/4K).
- **Kualitas tinggi / detail teks & poster**: `nano-banana-2.1` (≈ 8–15,7 jt, 1K/2K/4K) atau `flux-3.1` (5,7 jt, 1K/2K/4K).
- **Edit gambar / jaga konsistensi karakter**: `flux-kontext-pro` (7,3 jt, wajib 1 gambar, 6–12 s) atau `firered-image-edit` (7,7 jt, wajib 1 gambar, 5–20 s).

## 6. Contoh Pemakaian

### `curl`
```bash
curl https://router.classai.id/v1/images/generations \
  -H "Authorization: Bearer $CLASSAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flux-2-klein",
    "prompt": "Portrait pria Indonesia memakai batik modern navy-emas, studio lighting",
    "aspect_ratio": "1:1",
    "resolution": "1K",
    "response_format": "url"
  }'
```

### Python (OpenAI SDK)
```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://router.classai.id/v1",
    api_key=os.environ["CLASSAI_API_KEY"],
)

resp = client.images.generate(
    model="flux-2-klein",
    prompt="A minimalist poster for palm-sugar iced coffee",
    size="1024x1024",
    response_format="url",
)
print(resp.data[0].url)
```
