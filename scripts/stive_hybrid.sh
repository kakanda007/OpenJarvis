#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${REPO_DIR}/configs/stive/.env.local"
TEMPLATE_FILE="${REPO_DIR}/configs/stive/hybrid-id.example.toml"
PERSONA_PATH="${REPO_DIR}/configs/openjarvis/prompts/personas/andy-id.md"
CONFIG_OUT="${OPENJARVIS_HOME:-${HOME}/.openjarvis}/config.toml"

if [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
  PY_BIN="${REPO_DIR}/.venv/bin/python"
else
  PY_BIN="uv run --project ${REPO_DIR} python"
fi

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${ENV_FILE}"
  set +a
fi

ANDY_NAME="${ANDY_NAME:-ANDY}"
ANDY_ROUTING_MODE="${ANDY_ROUTING_MODE:-auto}"
ANDY_LANGUAGE="${ANDY_LANGUAGE:-id}"
ANDY_STT_BACKEND="${ANDY_STT_BACKEND:-auto}"
ANDY_STT_MODEL="${ANDY_STT_MODEL:-large-v3-turbo}"
ANDY_STT_COMPUTE_TYPE="${ANDY_STT_COMPUTE_TYPE:-int8}"
ANDY_STT_HOTWORDS="${ANDY_STT_HOTWORDS:-}"
ANDY_TTS_BACKEND="${ANDY_TTS_BACKEND:-auto}"
ANDY_TTS_VOICE_ID="${ANDY_TTS_VOICE_ID:-id-ID-ArdiNeural}"
ANDY_TTS_VOICE_EN="${ANDY_TTS_VOICE_EN:-en-GB-RyanNeural}"
ANDY_TTS_VOICE_JA="${ANDY_TTS_VOICE_JA:-ja-JP-KeitaNeural}"
ANDY_TTS_VOICE_JV="${ANDY_TTS_VOICE_JV:-jv-ID-DimasNeural}"
ANDY_TTS_RATE="${ANDY_TTS_RATE:-+0%}"
CLASSAI_TTS_MODEL="${CLASSAI_TTS_MODEL:-elevenlabs-v4-turbo}"
CLASSAI_TTS_VOICE_ID="${CLASSAI_TTS_VOICE_ID:-ilJnJWu5wu8Z5r0eYbLD}"
CLASSAI_TTS_VOICE_EN="${CLASSAI_TTS_VOICE_EN:-JBFqnCBsd6RMkjVDRZzb}"
CLASSAI_TTS_VOICE_JA="${CLASSAI_TTS_VOICE_JA:-CwhRBWXzGAHq8TQ4Fs17}"
CLASSAI_TTS_VOICE_JV="${CLASSAI_TTS_VOICE_JV:-lib:0a79ff07e9d778fd7f09b60e101b8132cc7d6835316ea59365f82c37c044e2d2:LxiqOV1uxBCgYTeitAHf}"
CLASSAI_TTS_STYLE="${CLASSAI_TTS_STYLE:-natural}"
CLASSAI_TTS_SPEED="${CLASSAI_TTS_SPEED:-1.0}"
ANDY_PIPER_DIR="${ANDY_PIPER_DIR:-${HOME}/.openjarvis/piper-voices}"
ANDY_PIPER_VOICE_ID="${ANDY_PIPER_VOICE_ID:-}"
ANDY_PIPER_VOICE_EN="${ANDY_PIPER_VOICE_EN:-en_GB-alan-medium}"
ANDY_PIPER_VOICE_JA="${ANDY_PIPER_VOICE_JA:-}"
ANDY_PIPER_VOICE_JV="${ANDY_PIPER_VOICE_JV:-}"
ANDY_TTS_ALLOW_FEMALE_SAY="${ANDY_TTS_ALLOW_FEMALE_SAY:-false}"
ANDY_TTS_PRONUNCIATIONS="${ANDY_TTS_PRONUNCIATIONS:-Stive=Steve}"
ANDY_VAD_THRESHOLD="${ANDY_VAD_THRESHOLD:-0.015}"
ANDY_FACE_THRESHOLD="${ANDY_FACE_THRESHOLD:-0.38}"
ANDY_FACE_CAMERA_INDEX="${ANDY_FACE_CAMERA_INDEX:-0}"
ANDY_WEB_SEARCH="${ANDY_WEB_SEARCH:-auto}"
ANDY_WEB_MAX_RESULTS="${ANDY_WEB_MAX_RESULTS:-5}"
ANDY_WEB_REGION="${ANDY_WEB_REGION:-auto}"
ANDY_STREAM_TTS="${ANDY_STREAM_TTS:-true}"
ANDY_WAKE_CHIME="${ANDY_WAKE_CHIME:-true}"
ANDY_WAKE_WORDS="${ANDY_WAKE_WORDS:-}"
ANDY_DEFAULT_CITY="${ANDY_DEFAULT_CITY:-Jakarta}"
ULTRON_BRIEFING_CRON="${ULTRON_BRIEFING_CRON:-0 8 * * *}"
ULTRON_CHECK_INTERVAL_MIN="${ULTRON_CHECK_INTERVAL_MIN:-15}"
ULTRON_BATTERY_ALERT="${ULTRON_BATTERY_ALERT:-20}"
ULTRON_RAM_ALERT="${ULTRON_RAM_ALERT:-85}"
ULTRON_DISK_ALERT_GB="${ULTRON_DISK_ALERT_GB:-20}"
TELEGRAM_BOT_TOKEN="${TELEGRAM_BOT_TOKEN:-}"
TELEGRAM_ALLOWED_USER_IDS="${TELEGRAM_ALLOWED_USER_IDS:-}"
TELEGRAM_CHAT_ID="${TELEGRAM_CHAT_ID:-}"
TELEGRAM_VOICE_REPLY="${TELEGRAM_VOICE_REPLY:-auto}"
ANDY_UI_PORT="${ANDY_UI_PORT:-8765}"
ANDY_UI_VIEW="${ANDY_UI_VIEW:-jarvis}"
ANDY_AVATAR_GLB="${ANDY_AVATAR_GLB:-}"
ANDY_AVATAR_PORTRAIT="${ANDY_AVATAR_PORTRAIT:-}"
CLASSAI_BASE_URL="${CLASSAI_BASE_URL:-https://router.classai.id/v1}"
CLASSAI_API_KEY="${CLASSAI_API_KEY:-}"
CLASSAI_MODEL="${CLASSAI_MODEL:-claude-sonnet-5.5}"
CLASSAI_MODELS="${CLASSAI_MODELS:-${CLASSAI_MODEL}}"
LOCAL_OLLAMA_HOST="${LOCAL_OLLAMA_HOST:-http://localhost:11434}"
LOCAL_OLLAMA_MODEL="${LOCAL_OLLAMA_MODEL:-qwen2.5:3b}"
OPENJARVIS_DEFAULT_ENGINE="${OPENJARVIS_DEFAULT_ENGINE:-ollama}"
JARVIS_TIMEZONE="${JARVIS_TIMEZONE:-Asia/Jakarta}"

usage() {
  cat <<'EOF'
Helper script ANDY — Hybrid OpenJarvis Trilingual (ID / EN / JA, branch: stive)

Penggunaan:
  ./scripts/stive_hybrid.sh init [opsi]
      Render configs/stive/hybrid-id.example.toml ke ~/.openjarvis/config.toml.

  ./scripts/stive_hybrid.sh install-voice
      Pasang paket voice (faster-whisper, sounddevice, soundfile, edge-tts) ke .venv.

  ./scripts/stive_hybrid.sh status
      Cek status Ollama, model, ClassAI Router, Voice stack, dan persona ANDY.

  ./scripts/stive_hybrid.sh lang [show|id|en|ja|jv|auto|multi]
      Lihat atau ubah bahasa default permanen (default: id; auto/multi = multi-bahasa).

  ./scripts/stive_hybrid.sh route [opsi] "pertanyaan"
      Simulasi keputusan routing dan deteksi bahasa (tanpa memanggil LLM).

  ./scripts/stive_hybrid.sh ask [opsi] "pertanyaan"
      Kirim satu pertanyaan/perintah melalui ANDY Hybrid Router.

  ./scripts/stive_hybrid.sh search [--news] [--raw] [--max N] [--region R] [--timelimit d|w|m|y] "kata kunci"
      Cari info web/berita terkini (ddgs, tanpa API key) lalu rangkum atau tampilkan mentah.

  ./scripts/stive_hybrid.sh chat [opsi]
      Mulai sesi obrolan multi-turn interaktif dengan ANDY.

  ./scripts/stive_hybrid.sh voice [opsi]
      Mulai sesi suara Push-to-Talk (ID / EN / JA / JV).

  ./scripts/stive_hybrid.sh listen [start|stop|off|pause|resume|on|status] [opsi]
      Mode Wake Word hands-free ("Hey Andy") + Streaming TTS dengan kontrol start/stop/pause.

  ./scripts/stive_hybrid.sh ultron [briefing|check|start|stop|status] [opsi]
      Ultron Layer: morning briefing, watchdog baterai/RAM/disk/upstream, & daemon terjadwal.

  ./scripts/stive_hybrid.sh telegram [status|start|test-send] [opsi]
      Telegram Bot Bridge untuk chat & voice note ANDY dari HP (wajib allowlist User ID).

  ./scripts/stive_hybrid.sh ui [start|warmup|status] [--view 3d|2d] [--port 8765] [--avatar file.glb] [--portrait foto.png]
      ANDY Visual Console — Opsi 1 (3D GLB Avatar) & Opsi 2 (2D Portrait HUD Jarvis) + lip-sync.

  ./scripts/stive_hybrid.sh speak [--lang auto|id|en|ja] [--out file.mp3] "teks"
      Tes TTS langsung (edge-tts + fallback offline macOS say).

  ./scripts/stive_hybrid.sh face warmup|enroll|verify|list|delete [...]
      Pengenalan wajah 100% lokal (YuNet + SFace, dukung --append untuk kacamata).

  ./scripts/stive_hybrid.sh install-face
      Pasang opencv-python-headless ke .venv.

  ./scripts/stive_hybrid.sh memory init|list|add|search|forget [...]
      Kelola memori jangka panjang lokal (USER.md, MEMORY.md, SQLite FTS5).

  ./scripts/stive_hybrid.sh profile show | set <Field> <Nilai>
      Lihat atau perbarui profil pengguna lokal (~/.openjarvis/USER.md).

  ./scripts/stive_hybrid.sh voices [--model elevenlabs-v4] [--gender pria|wanita|all] [--search kata]
      Lihat daftar engine & suara TTS yang tersedia di ClassAI Router.

  ./scripts/stive_hybrid.sh warmup-tts
      Unduh model Piper offline (suara cowok ID & EN) ke ~/.openjarvis/piper-voices.

  ./scripts/stive_hybrid.sh warmup-stt [--model small]
      Unduh dan cache model faster-whisper lebih dulu agar mode voice langsung siap.

  ./scripts/stive_hybrid.sh transcribe [--lang auto|id|en|ja] <file.wav>
      Transkripsi file audio dengan faster-whisper lokal.

  ./scripts/stive_hybrid.sh raw-ask [opsi] "pertanyaan"
  ./scripts/stive_hybrid.sh raw-chat [opsi]
      Jalankan `jarvis ask` / `jarvis chat` bawaan OpenJarvis.

Opsi parameter:
  --api-key <key>         Override CLASSAI_API_KEY (hanya untuk sesi ini)
  --base-url <url>        Override CLASSAI_BASE_URL
  --model <model>         Pilih model cloud / target
  --local-model <model>   Override LOCAL_OLLAMA_MODEL
  --engine <engine>       auto | ollama | classai
  --lang <lang>           id (default) | auto/multi | en | ja | jv
  --tts-backend <name>    auto | edge | classai | piper | say
  --tts-model <model>     Model TTS ClassAI (elevenlabs-v4-turbo, openai-tts-mini, dll.)
  --tts-voice <id>        Voice ID TTS override
  --gender <g>            Filter gender untuk subcommand voices (all|pria|wanita)
  --search <q>            Filter nama/ID untuk subcommand voices
  --speak                 Bacakan jawaban dengan TTS
  --no-stream-tts         Matikan Streaming TTS per kalimat
  --no-chime              Matikan bunyi chime macOS (khusus listen)
  --wake-words <csv>      Daftar wake word kustom dipisahkan koma (khusus listen)
  --city <kota>           Kota cuaca default untuk ultron briefing
  --interval <menit>      Interval cek watchdog ultron start (default: 15)
  --no-news               Lewati berita pada ultron briefing
  --fetch                 Jalankan git fetch upstream pada ultron check/briefing
  --ai                    Rangkum briefing dengan LLM gaya Jarvis
  --once-daily            Jalankan briefing hanya sekali per hari
  --notify                Kirim notifikasi macOS pada ultron
  --telegram              Kirim briefing/alert ke Telegram
  --voice-reply <mode>    auto | always | off (khusus telegram start)
  --web                   Paksa aktifkan pencarian web untuk perintah ini
  --no-web                Nonaktifkan pencarian web untuk perintah ini
  --news                  Mode berita khusus subcommand search
  --raw                   Tampilkan hasil pencarian mentah tanpa LLM (0 token)
  --max <n>               Jumlah maksimal hasil pencarian (1-10)
  --region <r>            Kode region DDGS (misal: id-id, wt-wt, jp-jp)
  --timelimit <t>         Filter waktu pencarian: d | w | m | y
  --face-auth             Verifikasi wajah dulu sebelum masuk chat / voice
  --append                Tambahkan sampel wajah ke profil yang ada (kacamata)
  --samples <n>           Jumlah sampel kamera saat face enroll (default: 5)
  --image <path>          Gunakan file gambar untuk face enroll / verify
  --out <path>            Simpan audio MP3 (khusus perintah speak)
  --no-deterministic      Lewati router perintah cepat
  --quiet-badge           Sembunyikan badge tier/model
  --config-out <path>     Lokasi output config.toml (khusus init)
  --env-file <path>       Lokasi file .env alternatif
  -h, --help              Tampilkan bantuan ini
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

SUBCMD="$1"
shift

if [[ "${SUBCMD}" == "-h" || "${SUBCMD}" == "--help" ]]; then
  usage
  exit 0
fi

MODEL_OVERRIDE=""
ENGINE_OVERRIDE=""
LANG_OVERRIDE=""
TTS_BACKEND_OVERRIDE=""
TTS_MODEL_OVERRIDE=""
TTS_VOICE_OVERRIDE=""
GENDER_FILTER=""
SEARCH_FILTER=""
OUT_PATH=""
SPEAK_FLAG=0
NO_STREAM_TTS_FLAG=0
NO_CHIME_FLAG=0
WAKE_WORDS_OVERRIDE=""
CITY_OVERRIDE=""
INTERVAL_OVERRIDE=""
NO_NEWS_FLAG=0
FETCH_FLAG=0
AI_FLAG=0
ONCE_DAILY_FLAG=0
NOTIFY_FLAG=0
TELEGRAM_FLAG=0
VOICE_REPLY_OVERRIDE=""
UI_HOST_OVERRIDE=""
UI_PORT_OVERRIDE=""
UI_VIEW_OVERRIDE=""
UI_AVATAR_OVERRIDE=""
UI_PORTRAIT_OVERRIDE=""
NO_OPEN_FLAG=0
NO_DOWNLOAD_FLAG=0
FORCE_FLAG=0
WEB_FLAG=0
NO_WEB_FLAG=0
NEWS_FLAG=0
RAW_FLAG=0
WEB_MAX_OVERRIDE=""
WEB_REGION_OVERRIDE=""
WEB_TIMELIMIT_OVERRIDE=""
FACE_AUTH_FLAG=0
APPEND_FLAG=0
SAMPLES_OVERRIDE=""
IMAGE_PATH=""
NO_DETERMINISTIC=0
QUIET_BADGE=0
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --api-key)
      CLASSAI_API_KEY="$2"
      shift 2
      ;;
    --base-url)
      CLASSAI_BASE_URL="$2"
      shift 2
      ;;
    --model)
      MODEL_OVERRIDE="$2"
      CLASSAI_MODEL="$2"
      shift 2
      ;;
    --local-model)
      LOCAL_OLLAMA_MODEL="$2"
      shift 2
      ;;
    --engine)
      ENGINE_OVERRIDE="$2"
      shift 2
      ;;
    --lang)
      LANG_OVERRIDE="$2"
      shift 2
      ;;
    --tts-backend)
      TTS_BACKEND_OVERRIDE="$2"
      shift 2
      ;;
    --tts-model)
      TTS_MODEL_OVERRIDE="$2"
      shift 2
      ;;
    --tts-voice)
      TTS_VOICE_OVERRIDE="$2"
      shift 2
      ;;
    --gender)
      GENDER_FILTER="$2"
      shift 2
      ;;
    --search)
      SEARCH_FILTER="$2"
      shift 2
      ;;
    --out)
      OUT_PATH="$2"
      shift 2
      ;;
    --speak)
      SPEAK_FLAG=1
      shift
      ;;
    --no-stream-tts)
      NO_STREAM_TTS_FLAG=1
      shift
      ;;
    --no-chime)
      NO_CHIME_FLAG=1
      shift
      ;;
    --wake-words)
      WAKE_WORDS_OVERRIDE="$2"
      shift 2
      ;;
    --city)
      CITY_OVERRIDE="$2"
      shift 2
      ;;
    --interval)
      INTERVAL_OVERRIDE="$2"
      shift 2
      ;;
    --no-news)
      NO_NEWS_FLAG=1
      shift
      ;;
    --fetch)
      FETCH_FLAG=1
      shift
      ;;
    --ai)
      AI_FLAG=1
      shift
      ;;
    --once-daily)
      ONCE_DAILY_FLAG=1
      shift
      ;;
    --notify)
      NOTIFY_FLAG=1
      shift
      ;;
    --telegram)
      TELEGRAM_FLAG=1
      shift
      ;;
    --voice-reply)
      VOICE_REPLY_OVERRIDE="$2"
      shift 2
      ;;
    --host)
      UI_HOST_OVERRIDE="$2"
      shift 2
      ;;
    --port)
      UI_PORT_OVERRIDE="$2"
      shift 2
      ;;
    --view)
      UI_VIEW_OVERRIDE="$2"
      shift 2
      ;;
    --avatar)
      UI_AVATAR_OVERRIDE="$2"
      shift 2
      ;;
    --portrait)
      UI_PORTRAIT_OVERRIDE="$2"
      shift 2
      ;;
    --no-open)
      NO_OPEN_FLAG=1
      shift
      ;;
    --no-download)
      NO_DOWNLOAD_FLAG=1
      shift
      ;;
    --force)
      FORCE_FLAG=1
      shift
      ;;
    --web)
      WEB_FLAG=1
      shift
      ;;
    --no-web)
      NO_WEB_FLAG=1
      shift
      ;;
    --news)
      NEWS_FLAG=1
      shift
      ;;
    --raw)
      RAW_FLAG=1
      shift
      ;;
    --max)
      WEB_MAX_OVERRIDE="$2"
      shift 2
      ;;
    --region)
      WEB_REGION_OVERRIDE="$2"
      shift 2
      ;;
    --timelimit)
      WEB_TIMELIMIT_OVERRIDE="$2"
      shift 2
      ;;
    --face-auth)
      FACE_AUTH_FLAG=1
      shift
      ;;
    --append)
      APPEND_FLAG=1
      shift
      ;;
    --samples)
      SAMPLES_OVERRIDE="$2"
      shift 2
      ;;
    --image)
      IMAGE_PATH="$2"
      shift 2
      ;;
    --no-deterministic)
      NO_DETERMINISTIC=1
      shift
      ;;
    --quiet-badge)
      QUIET_BADGE=1
      shift
      ;;
    --config-out)
      CONFIG_OUT="$2"
      shift 2
      ;;
    --env-file)
      ENV_FILE="$2"
      if [[ ! -f "${ENV_FILE}" ]]; then
        echo "Error: env file tidak ditemukan: ${ENV_FILE}" >&2
        exit 1
      fi
      set -a
      # shellcheck source=/dev/null
      source "${ENV_FILE}"
      set +a
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      POSITIONAL+=("$@")
      break
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

export ANDY_NAME
export ANDY_ENV_FILE="${ENV_FILE}"
export ANDY_ROUTING_MODE
export ANDY_LANGUAGE
export ANDY_STT_BACKEND
export ANDY_STT_MODEL
export ANDY_STT_COMPUTE_TYPE
export ANDY_STT_HOTWORDS
export ANDY_TTS_BACKEND
export ANDY_TTS_VOICE_ID
export ANDY_TTS_VOICE_EN
export ANDY_TTS_VOICE_JA
export ANDY_TTS_VOICE_JV
export ANDY_TTS_RATE
export CLASSAI_TTS_MODEL
export CLASSAI_TTS_VOICE_ID
export CLASSAI_TTS_VOICE_EN
export CLASSAI_TTS_VOICE_JA
export CLASSAI_TTS_VOICE_JV
export CLASSAI_TTS_STYLE
export CLASSAI_TTS_SPEED
export ANDY_PIPER_DIR
export ANDY_PIPER_VOICE_ID
export ANDY_UI_PORT
export ANDY_UI_VIEW
export ANDY_AVATAR_GLB
export ANDY_AVATAR_PORTRAIT
export ANDY_PIPER_VOICE_EN
export ANDY_PIPER_VOICE_JA
export ANDY_PIPER_VOICE_JV
export ANDY_TTS_ALLOW_FEMALE_SAY
export ANDY_TTS_PRONUNCIATIONS
export ANDY_VAD_THRESHOLD
export ANDY_FACE_THRESHOLD
export ANDY_FACE_CAMERA_INDEX
export ANDY_WEB_SEARCH
export ANDY_WEB_MAX_RESULTS
export ANDY_WEB_REGION
export ANDY_STREAM_TTS
export ANDY_WAKE_CHIME
export ANDY_WAKE_WORDS
export ANDY_DEFAULT_CITY
export ULTRON_BRIEFING_CRON
export ULTRON_CHECK_INTERVAL_MIN
export ULTRON_BATTERY_ALERT
export ULTRON_RAM_ALERT
export ULTRON_DISK_ALERT_GB
export TELEGRAM_BOT_TOKEN
export TELEGRAM_ALLOWED_USER_IDS
export TELEGRAM_CHAT_ID
export TELEGRAM_VOICE_REPLY
export CLASSAI_BASE_URL
export CLASSAI_API_KEY
export CLASSAI_MODEL
export CLASSAI_MODELS
export LOCAL_OLLAMA_HOST
export LOCAL_OLLAMA_MODEL
export OPENJARVIS_DEFAULT_ENGINE
export JARVIS_TIMEZONE

ANDY_FLAGS=()
if [[ -n "${ENGINE_OVERRIDE}" ]]; then
  ANDY_FLAGS+=("--engine" "${ENGINE_OVERRIDE}")
fi
if [[ -n "${MODEL_OVERRIDE}" ]]; then
  ANDY_FLAGS+=("--model" "${MODEL_OVERRIDE}")
fi
if [[ -n "${LANG_OVERRIDE}" ]]; then
  ANDY_FLAGS+=("--lang" "${LANG_OVERRIDE}")
fi
if [[ -n "${TTS_BACKEND_OVERRIDE}" ]]; then
  ANDY_FLAGS+=("--tts-backend" "${TTS_BACKEND_OVERRIDE}")
fi
if [[ -n "${TTS_MODEL_OVERRIDE}" ]]; then
  ANDY_FLAGS+=("--tts-model" "${TTS_MODEL_OVERRIDE}")
fi
if [[ -n "${TTS_VOICE_OVERRIDE}" ]]; then
  ANDY_FLAGS+=("--tts-voice" "${TTS_VOICE_OVERRIDE}")
fi
if [[ "${SPEAK_FLAG}" -eq 1 ]]; then
  ANDY_FLAGS+=("--speak")
fi
if [[ "${NO_STREAM_TTS_FLAG}" -eq 1 ]]; then
  ANDY_FLAGS+=("--no-stream-tts")
fi
if [[ "${WEB_FLAG}" -eq 1 ]]; then
  ANDY_FLAGS+=("--web")
fi
if [[ "${NO_WEB_FLAG}" -eq 1 ]]; then
  ANDY_FLAGS+=("--no-web")
fi
if [[ "${FACE_AUTH_FLAG}" -eq 1 ]]; then
  ANDY_FLAGS+=("--face-auth")
fi
if [[ "${NO_DETERMINISTIC}" -eq 1 ]]; then
  ANDY_FLAGS+=("--no-deterministic")
fi
if [[ "${QUIET_BADGE}" -eq 1 ]]; then
  ANDY_FLAGS+=("--quiet-badge")
fi

case "${SUBCMD}" in
  init)
    TARGET_ENGINE="${ENGINE_OVERRIDE:-${OPENJARVIS_DEFAULT_ENGINE}}"
    if [[ "${TARGET_ENGINE}" == "classai" ]]; then
      DEFAULT_MODEL="${CLASSAI_MODEL}"
    else
      DEFAULT_MODEL="${LOCAL_OLLAMA_MODEL}"
    fi
    if [[ "${ANDY_LANGUAGE}" == "auto" || "${ANDY_LANGUAGE}" == "multi" ]]; then
      ANDY_SPEECH_LANG=""
    elif [[ "${ANDY_LANGUAGE}" == "jv" ]]; then
      ANDY_SPEECH_LANG="jw"
    else
      ANDY_SPEECH_LANG="${ANDY_LANGUAGE}"
    fi
    export TEMPLATE_FILE CONFIG_OUT PERSONA_PATH DEFAULT_MODEL TARGET_ENGINE ANDY_SPEECH_LANG

    mkdir -p "$(dirname "${CONFIG_OUT}")"
    ${PY_BIN} - <<'PY'
import os
from pathlib import Path

template = Path(os.environ["TEMPLATE_FILE"]).read_text(encoding="utf-8")
replacements = {
    "__DEFAULT_ENGINE__": os.environ["TARGET_ENGINE"],
    "__LOCAL_OLLAMA_HOST__": os.environ["LOCAL_OLLAMA_HOST"],
    "__DEFAULT_MODEL__": os.environ["DEFAULT_MODEL"],
    "__CLASSAI_MODEL__": os.environ["CLASSAI_MODEL"],
    "__LOCAL_OLLAMA_MODEL__": os.environ["LOCAL_OLLAMA_MODEL"],
    "__PERSONA_PATH__": os.environ["PERSONA_PATH"],
    "__JARVIS_TIMEZONE__": os.environ["JARVIS_TIMEZONE"],
    "__ANDY_SPEECH_LANG__": os.environ["ANDY_SPEECH_LANG"],
    "__ANDY_STT_MODEL__": os.environ["ANDY_STT_MODEL"],
}
for key, val in replacements.items():
    template = template.replace(key, val)

out_path = Path(os.environ["CONFIG_OUT"])
out_path.write_text(template, encoding="utf-8")
print(f"Config ANDY rendered ke: {out_path}")
PY
    ${PY_BIN} -m openjarvis.stive.cli memory init
    ;;
  install-face)
    exec uv pip install --python "${REPO_DIR}/.venv/bin/python" opencv-python-headless
    ;;
  face)
    F_ARGS=()
    if [[ "${APPEND_FLAG}" -eq 1 ]]; then
      F_ARGS+=("--append")
    fi
    if [[ -n "${SAMPLES_OVERRIDE}" ]]; then
      F_ARGS+=("--samples" "${SAMPLES_OVERRIDE}")
    fi
    if [[ -n "${IMAGE_PATH}" ]]; then
      F_ARGS+=("--image" "${IMAGE_PATH}")
    fi
    if [[ "${SPEAK_FLAG}" -eq 1 ]]; then
      F_ARGS+=("--speak")
    fi
    if [[ -n "${LANG_OVERRIDE}" ]]; then
      F_ARGS+=("--lang" "${LANG_OVERRIDE}")
    fi
    if [[ -n "${TTS_BACKEND_OVERRIDE}" ]]; then
      F_ARGS+=("--tts-backend" "${TTS_BACKEND_OVERRIDE}")
    fi
    if [[ -n "${TTS_MODEL_OVERRIDE}" ]]; then
      F_ARGS+=("--tts-model" "${TTS_MODEL_OVERRIDE}")
    fi
    if [[ -n "${TTS_VOICE_OVERRIDE}" ]]; then
      F_ARGS+=("--tts-voice" "${TTS_VOICE_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli face ${POSITIONAL[@]+"${POSITIONAL[@]}"} ${F_ARGS[@]+"${F_ARGS[@]}"}
    ;;
  memory)
    exec ${PY_BIN} -m openjarvis.stive.cli memory ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  profile)
    exec ${PY_BIN} -m openjarvis.stive.cli profile ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  install-voice)
    if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
      exec uv pip install --python "${REPO_DIR}/.venv/bin/python" \
        "mlx-whisper" "faster-whisper>=1.0" "av>=11,<19" "sounddevice>=0.5" "soundfile>=0.12" "edge-tts>=7.0" "piper-tts"
    fi
    exec uv pip install --python "${REPO_DIR}/.venv/bin/python" \
      "faster-whisper>=1.0" "av>=11,<19" "sounddevice>=0.5" "soundfile>=0.12" "edge-tts>=7.0" "piper-tts"
    ;;
  voices)
    V_ARGS=()
    if [[ -n "${MODEL_OVERRIDE}" ]]; then
      V_ARGS+=("--model" "${MODEL_OVERRIDE}")
    fi
    if [[ -n "${GENDER_FILTER}" ]]; then
      V_ARGS+=("--gender" "${GENDER_FILTER}")
    fi
    if [[ -n "${SEARCH_FILTER}" ]]; then
      V_ARGS+=("--search" "${SEARCH_FILTER}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli voices ${V_ARGS[@]+"${V_ARGS[@]}"}
    ;;
  warmup-tts)
    exec ${PY_BIN} -m openjarvis.stive.cli warmup-tts
    ;;
  status)
    exec ${PY_BIN} -m openjarvis.stive.cli status
    ;;
  lang)
    exec ${PY_BIN} -m openjarvis.stive.cli lang ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  route)
    exec ${PY_BIN} -m openjarvis.stive.cli route ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  ask)
    exec ${PY_BIN} -m openjarvis.stive.cli ask ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  search)
    S_ARGS=()
    if [[ "${NEWS_FLAG}" -eq 1 ]]; then
      S_ARGS+=("--news")
    fi
    if [[ "${RAW_FLAG}" -eq 1 ]]; then
      S_ARGS+=("--raw")
    fi
    if [[ -n "${WEB_MAX_OVERRIDE}" ]]; then
      S_ARGS+=("--max" "${WEB_MAX_OVERRIDE}")
    fi
    if [[ -n "${WEB_REGION_OVERRIDE}" ]]; then
      S_ARGS+=("--region" "${WEB_REGION_OVERRIDE}")
    fi
    if [[ -n "${WEB_TIMELIMIT_OVERRIDE}" ]]; then
      S_ARGS+=("--timelimit" "${WEB_TIMELIMIT_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli search ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"} ${S_ARGS[@]+"${S_ARGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  chat)
    exec ${PY_BIN} -m openjarvis.stive.cli chat ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"}
    ;;
  voice)
    exec ${PY_BIN} -m openjarvis.stive.cli voice ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"}
    ;;
  listen)
    L_ARGS=()
    if [[ "${NO_CHIME_FLAG}" -eq 1 ]]; then
      L_ARGS+=("--no-chime")
    fi
    if [[ -n "${WAKE_WORDS_OVERRIDE}" ]]; then
      L_ARGS+=("--wake-words" "${WAKE_WORDS_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli listen ${POSITIONAL[@]+"${POSITIONAL[@]}"} ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"} ${L_ARGS[@]+"${L_ARGS[@]}"}
    ;;
  ultron)
    U_ARGS=()
    if [[ -n "${CITY_OVERRIDE}" ]]; then
      U_ARGS+=("--city" "${CITY_OVERRIDE}")
    fi
    if [[ -n "${INTERVAL_OVERRIDE}" ]]; then
      U_ARGS+=("--interval" "${INTERVAL_OVERRIDE}")
    fi
    if [[ "${NO_NEWS_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--no-news")
    fi
    if [[ "${FETCH_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--fetch")
    fi
    if [[ "${AI_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--ai")
    fi
    if [[ "${ONCE_DAILY_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--once-daily")
    fi
    if [[ "${NOTIFY_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--notify")
    fi
    if [[ "${TELEGRAM_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--telegram")
    fi
    if [[ "${SPEAK_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--speak")
    fi
    if [[ "${FACE_AUTH_FLAG}" -eq 1 ]]; then
      U_ARGS+=("--face-auth")
    fi
    if [[ -n "${TTS_BACKEND_OVERRIDE}" ]]; then
      U_ARGS+=("--tts-backend" "${TTS_BACKEND_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli ultron ${POSITIONAL[@]+"${POSITIONAL[@]}"} ${U_ARGS[@]+"${U_ARGS[@]}"}
    ;;
  telegram)
    TG_ARGS=()
    if [[ -n "${VOICE_REPLY_OVERRIDE}" ]]; then
      TG_ARGS+=("--voice-reply" "${VOICE_REPLY_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli telegram ${POSITIONAL[@]+"${POSITIONAL[@]}"} ${TG_ARGS[@]+"${TG_ARGS[@]}"}
    ;;
  ui)
    UI_ARGS=()
    if [[ -n "${UI_HOST_OVERRIDE}" ]]; then
      UI_ARGS+=("--host" "${UI_HOST_OVERRIDE}")
    fi
    if [[ -n "${UI_PORT_OVERRIDE}" ]]; then
      UI_ARGS+=("--port" "${UI_PORT_OVERRIDE}")
    fi
    if [[ -n "${UI_VIEW_OVERRIDE}" ]]; then
      UI_ARGS+=("--view" "${UI_VIEW_OVERRIDE}")
    fi
    if [[ -n "${UI_AVATAR_OVERRIDE}" ]]; then
      UI_ARGS+=("--avatar" "${UI_AVATAR_OVERRIDE}")
    fi
    if [[ -n "${UI_PORTRAIT_OVERRIDE}" ]]; then
      UI_ARGS+=("--portrait" "${UI_PORTRAIT_OVERRIDE}")
    fi
    if [[ -n "${ENGINE_OVERRIDE}" ]]; then
      UI_ARGS+=("--engine" "${ENGINE_OVERRIDE}")
    fi
    if [[ -n "${LANG_OVERRIDE}" ]]; then
      UI_ARGS+=("--lang" "${LANG_OVERRIDE}")
    fi
    if [[ -n "${TTS_BACKEND_OVERRIDE}" ]]; then
      UI_ARGS+=("--tts-backend" "${TTS_BACKEND_OVERRIDE}")
    fi
    if [[ "${NO_OPEN_FLAG}" -eq 1 ]]; then
      UI_ARGS+=("--no-open")
    fi
    if [[ "${NO_DOWNLOAD_FLAG}" -eq 1 ]]; then
      UI_ARGS+=("--no-download")
    fi
    if [[ "${FORCE_FLAG}" -eq 1 ]]; then
      UI_ARGS+=("--force")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli ui ${POSITIONAL[@]+"${POSITIONAL[@]}"} ${UI_ARGS[@]+"${UI_ARGS[@]}"}
    ;;
  speak)
    SPEAK_ARGS=()
    if [[ -n "${LANG_OVERRIDE}" ]]; then
      SPEAK_ARGS+=("--lang" "${LANG_OVERRIDE}")
    fi
    if [[ -n "${TTS_BACKEND_OVERRIDE}" ]]; then
      SPEAK_ARGS+=("--tts-backend" "${TTS_BACKEND_OVERRIDE}")
    fi
    if [[ -n "${TTS_MODEL_OVERRIDE}" ]]; then
      SPEAK_ARGS+=("--tts-model" "${TTS_MODEL_OVERRIDE}")
    fi
    if [[ -n "${TTS_VOICE_OVERRIDE}" ]]; then
      SPEAK_ARGS+=("--tts-voice" "${TTS_VOICE_OVERRIDE}")
    fi
    if [[ -n "${OUT_PATH}" ]]; then
      SPEAK_ARGS+=("--out" "${OUT_PATH}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli speak ${SPEAK_ARGS[@]+"${SPEAK_ARGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  warmup-stt)
    WARM_ARGS=()
    if [[ -n "${MODEL_OVERRIDE}" ]]; then
      WARM_ARGS+=("--model" "${MODEL_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli warmup-stt ${WARM_ARGS[@]+"${WARM_ARGS[@]}"}
    ;;
  transcribe)
    TR_ARGS=()
    if [[ -n "${LANG_OVERRIDE}" ]]; then
      TR_ARGS+=("--lang" "${LANG_OVERRIDE}")
    fi
    exec ${PY_BIN} -m openjarvis.stive.cli transcribe ${TR_ARGS[@]+"${TR_ARGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  raw-ask|raw-chat)
    SELECTED_ENGINE="${ENGINE_OVERRIDE:-${OPENJARVIS_DEFAULT_ENGINE}}"
    if [[ -n "${MODEL_OVERRIDE}" ]]; then
      SELECTED_MODEL="${MODEL_OVERRIDE}"
    elif [[ "${SELECTED_ENGINE}" == "classai" ]]; then
      SELECTED_MODEL="${CLASSAI_MODEL}"
    else
      SELECTED_MODEL="${LOCAL_OLLAMA_MODEL}"
    fi
    if [[ "${SELECTED_ENGINE}" == "classai" && -z "${CLASSAI_API_KEY}" ]]; then
      echo "Error: CLASSAI_API_KEY belum diisi. Isi di configs/stive/.env.local atau lewat --api-key." >&2
      exit 1
    fi
    RAW_CMD="${SUBCMD#raw-}"
    if [[ -x "${REPO_DIR}/.venv/bin/jarvis" ]]; then
      exec "${REPO_DIR}/.venv/bin/jarvis" "${RAW_CMD}" -e "${SELECTED_ENGINE}" -m "${SELECTED_MODEL}" ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    fi
    exec uv run --project "${REPO_DIR}" jarvis "${RAW_CMD}" -e "${SELECTED_ENGINE}" -m "${SELECTED_MODEL}" ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  *)
    echo "Error: subcommand tidak dikenal: ${SUBCMD}" >&2
    usage
    exit 1
    ;;
esac
