#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${REPO_DIR}/configs/stive/.env.local"
TEMPLATE_FILE="${REPO_DIR}/configs/stive/hybrid-id.example.toml"
PERSONA_PATH="${REPO_DIR}/configs/openjarvis/prompts/personas/andy-id.md"
CONFIG_OUT="${OPENJARVIS_HOME:-${HOME}/.openjarvis}/config.toml"

# Prefer project venv Python directly so commands never trigger unexpected network syncs.
if [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
  PY_BIN="${REPO_DIR}/.venv/bin/python"
else
  PY_BIN="uv run --project ${REPO_DIR} python"
fi

# Load local parameterized env file if it exists (gitignored).
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${ENV_FILE}"
  set +a
fi

ANDY_NAME="${ANDY_NAME:-ANDY}"
ANDY_ROUTING_MODE="${ANDY_ROUTING_MODE:-auto}"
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
Helper script ANDY — Hybrid OpenJarvis Bahasa Indonesia (branch: stive)

Penggunaan:
  ./scripts/stive_hybrid.sh init [opsi]
      Render configs/stive/hybrid-id.example.toml ke ~/.openjarvis/config.toml
      (API key TIDAK ditulis ke config.toml).

  ./scripts/stive_hybrid.sh status
      Cek status Ollama lokal, model terpasang, ClassAI Router, dan persona ANDY.

  ./scripts/stive_hybrid.sh route [opsi] "pertanyaan"
      Simulasi keputusan routing (deterministik / lokal Ollama / cloud ClassAI).

  ./scripts/stive_hybrid.sh ask [opsi] "pertanyaan"
      Kirim satu pertanyaan/perintah melalui ANDY Hybrid Router.

  ./scripts/stive_hybrid.sh chat [opsi]
      Mulai sesi obrolan multi-turn interaktif dengan ANDY.

  ./scripts/stive_hybrid.sh raw-ask [opsi] "pertanyaan"
  ./scripts/stive_hybrid.sh raw-chat [opsi]
      Jalankan `jarvis ask` / `jarvis chat` bawaan OpenJarvis tanpa router ANDY.

Opsi parameter:
  --api-key <key>         Override CLASSAI_API_KEY (hanya untuk sesi ini)
  --base-url <url>        Override CLASSAI_BASE_URL (default: https://router.classai.id/v1)
  --model <model>         Pilih model cloud / target (default: CLASSAI_MODEL)
  --local-model <model>   Override LOCAL_OLLAMA_MODEL (default: qwen2.5:3b)
  --engine <engine>       auto | ollama | classai (default: ANDY_ROUTING_MODE)
  --no-deterministic      Lewati router perintah cepat (paksa ke LLM)
  --quiet-badge           Sembunyikan badge tier/model di output
  --config-out <path>     Lokasi output config.toml (khusus perintah init)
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
export ANDY_ROUTING_MODE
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
    export TEMPLATE_FILE CONFIG_OUT PERSONA_PATH DEFAULT_MODEL TARGET_ENGINE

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
}
for key, val in replacements.items():
    template = template.replace(key, val)

out_path = Path(os.environ["CONFIG_OUT"])
out_path.write_text(template, encoding="utf-8")
print(f"Config ANDY rendered ke: {out_path}")
PY
    ;;
  status)
    exec ${PY_BIN} -m openjarvis.stive.cli status
    ;;
  route)
    exec ${PY_BIN} -m openjarvis.stive.cli route ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  ask)
    exec ${PY_BIN} -m openjarvis.stive.cli ask ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"} ${POSITIONAL[@]+"${POSITIONAL[@]}"}
    ;;
  chat)
    exec ${PY_BIN} -m openjarvis.stive.cli chat ${ANDY_FLAGS[@]+"${ANDY_FLAGS[@]}"}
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
