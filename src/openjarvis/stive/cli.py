"""Unified CLI for ANDY (Assistant Neural Digital Yourself).

Runs on top of OpenJarvis primitives without modifying upstream CLI modules.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import httpx

from openjarvis.core.config import load_config
from openjarvis.core.types import Message, Role
from openjarvis.engine import get_engine
from openjarvis.prompt.builder import SystemPromptBuilder
from openjarvis.stive.commands import match_command
from openjarvis.stive.router import HybridRouter, RouteDecision, strip_route_prefix


def _repo_dir() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_persona_path() -> Path:
    return _repo_dir() / "configs" / "openjarvis" / "prompts" / "personas" / "andy-id.md"


def _build_system_prompt() -> str:
    cfg = load_config()
    persona = _default_persona_path()
    # Ensure ANDY's persona file is loaded even if user config predates Phase 1.
    if persona.is_file() and (
        not cfg.memory_files.soul_path or not Path(cfg.memory_files.soul_path).expanduser().is_file()
    ):
        cfg.memory_files.soul_path = str(persona)
    if not cfg.system_prompt.timezone:
        cfg.system_prompt.timezone = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")
    template = cfg.agent.default_system_prompt or (
        "Kamu adalah ANDY (Assistant Neural Digital Yourself), asisten AI pribadi lokal "
        "dengan karakter seperti Jarvis. Jawab dalam Bahasa Indonesia yang natural dan ringkas."
    )
    builder = SystemPromptBuilder(
        agent_template=template,
        memory_files_config=cfg.memory_files,
        system_prompt_config=cfg.system_prompt,
    )
    return builder.build()


def _list_ollama_models(host: str) -> Optional[List[str]]:
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/tags", timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
    except Exception:
        return None


def _format_badge(decision: RouteDecision, elapsed_ms: float | None = None) -> str:
    timing = f" · {elapsed_ms:.0f} ms" if elapsed_ms is not None else ""
    if decision.tier == "deterministic":
        return f"[ANDY · deterministik · 0 token{timing}]"
    label = "lokal" if decision.tier == "local" else "cloud"
    return f"[ANDY · {label} · {decision.engine}/{decision.model}{timing}]"


def _call_llm(
    decision: RouteDecision,
    messages: Sequence[Message],
    *,
    temperature: float = 0.4,
    max_tokens: int = 2048,
) -> tuple[str, float]:
    cfg = load_config()
    cfg.engine.ollama.host = os.environ.get("LOCAL_OLLAMA_HOST", cfg.engine.ollama.host)
    t0 = time.perf_counter()
    resolved = get_engine(cfg, engine_key=decision.engine, model=decision.model)
    if resolved is None:
        raise RuntimeError(
            f"Engine '{decision.engine}' tidak tersedia untuk model '{decision.model}'. "
            "Cek `./scripts/stive_hybrid.sh status`."
        )
    _, engine = resolved
    try:
        result = engine.generate(
            messages,
            model=decision.model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    finally:
        if hasattr(engine, "close"):
            engine.close()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = str(result.get("content", "")).strip()
    return content, elapsed_ms


def _make_router(*, enable_deterministic: bool = True) -> HybridRouter:
    return HybridRouter(enable_deterministic=enable_deterministic)


def _cmd_status(_args: argparse.Namespace) -> int:
    ollama_host = os.environ.get("LOCAL_OLLAMA_HOST", "http://localhost:11434")
    local_model = os.environ.get("LOCAL_OLLAMA_MODEL", "qwen2.5:3b")
    classai_url = os.environ.get("CLASSAI_BASE_URL", "https://router.classai.id/v1")
    classai_model = os.environ.get("CLASSAI_MODEL", "claude-sonnet-5.5")
    classai_key_set = bool(os.environ.get("CLASSAI_API_KEY", "").strip())
    routing_mode = os.environ.get("ANDY_ROUTING_MODE", "auto")
    persona = _default_persona_path()

    models = _list_ollama_models(ollama_host)
    print("ANDY (Assistant Neural Digital Yourself) — Status")
    print("=" * 52)
    print(f"Mode routing : {routing_mode}")
    print(f"Persona      : {persona} ({'OK' if persona.is_file() else 'MISSING'})")
    if models is None:
        print(f"Ollama lokal : OFFLINE ({ollama_host})")
    else:
        shown = ", ".join(models) if models else "(belum ada model)"
        print(f"Ollama lokal : ONLINE ({ollama_host})")
        print(f"Model lokal  : target={local_model} | terpasang=[{shown}]")
    print(f"ClassAI URL  : {classai_url}")
    print(f"ClassAI Key  : {'TERISI' if classai_key_set else 'KOSONG (isi configs/stive/.env.local)'}")
    print(f"Model cloud  : {classai_model}")
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    query = " ".join(args.prompt).strip()
    router = _make_router(enable_deterministic=not args.no_deterministic)
    decision = router.decide(
        query,
        engine_override=args.engine,
        model_override=args.model,
        allow_deterministic=not args.no_deterministic,
    )
    print(f"Tier   : {decision.tier}")
    print(f"Engine : {decision.engine}")
    print(f"Model  : {decision.model}")
    print(f"Skor   : {decision.complexity_score:.2f}")
    print(f"Alasan : {decision.reason}")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    query = " ".join(args.prompt).strip()
    if not query:
        print("Error: pertanyaan kosong.", file=sys.stderr)
        return 1
    router = _make_router(enable_deterministic=not args.no_deterministic)
    decision = router.decide(
        query,
        engine_override=args.engine,
        model_override=args.model,
        allow_deterministic=not args.no_deterministic,
    )

    if decision.tier == "deterministic":
        t0 = time.perf_counter()
        cmd = match_command(
            query,
            execute=True,
            repo_dir=_repo_dir(),
            timezone=os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta"),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cmd is not None:
            if not args.quiet_badge:
                print(_format_badge(decision, elapsed_ms))
            print(cmd.response)
            return 0

    system_prompt = _build_system_prompt()
    clean_query = strip_route_prefix(query)
    messages = [
        Message(role=Role.SYSTEM, content=system_prompt),
        Message(role=Role.USER, content=clean_query),
    ]
    try:
        answer, elapsed_ms = _call_llm(decision, messages)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not args.quiet_badge:
        print(_format_badge(decision, elapsed_ms))
    print(answer)
    return 0


_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "ollama": "ollama",
    "local": "ollama",
    "lokal": "ollama",
    "classai": "classai",
    "cloud": "classai",
}


def _handle_chat_slash_command(
    user_input: str,
    *,
    mode: str,
    model_override: Optional[str],
    router: HybridRouter,
) -> tuple[bool, str, Optional[str], Optional[str]]:
    """Handle ``/mode`` and ``/model`` chat slash commands.

    Returns ``(handled, new_mode, new_model_override, reply_text)``.
    """
    if user_input == "/mode" or user_input.startswith("/mode "):
        parts = user_input.split(None, 1)
        if len(parts) < 2 or not parts[1].strip():
            active = model_override or (
                router.cloud_model if mode == "classai" else router.local_model
            )
            return (
                True,
                mode,
                model_override,
                f"Mode aktif: '{mode}' (model: {active}). Pilihan: /mode auto | ollama | classai",
            )
        raw_mode = parts[1].strip().lower()
        normalized = _MODE_ALIASES.get(raw_mode)
        if normalized is not None:
            active = router.cloud_model if normalized == "classai" else router.local_model
            return (
                True,
                normalized,
                None,
                f"Mode routing diubah ke '{normalized}' (model aktif: {active}, override di-reset).",
            )
        return (True, mode, model_override, "Mode valid: auto, ollama, classai.")

    if user_input == "/model" or user_input.startswith("/model "):
        parts = user_input.split(None, 1)
        if len(parts) < 2 or parts[1].strip().lower() in ("", "reset", "default"):
            active = router.cloud_model if mode == "classai" else router.local_model
            return (
                True,
                mode,
                None,
                f"Model override di-reset ke default (mode '{mode}', lokal: {router.local_model}, cloud: {router.cloud_model}, aktif: {active}).",
            )
        arg = parts[1].strip()
        mode_alias = _MODE_ALIASES.get(arg.lower())
        if mode_alias is not None:
            return (
                True,
                mode_alias,
                None,
                f"'{arg}' adalah nama engine/mode, bukan nama model. Mode routing diubah ke '{mode_alias}' (model override di-reset). "
                f"Gunakan '/model <nama-model>' misal '/model {router.local_model}' atau '/model {router.cloud_model}'.",
            )
        return (True, mode, arg, f"Model override diset ke '{arg}'.")

    return (False, mode, model_override, None)


def _cmd_chat(args: argparse.Namespace) -> int:
    router = _make_router(enable_deterministic=not args.no_deterministic)
    mode = (args.engine or os.environ.get("ANDY_ROUTING_MODE", "auto")).lower()
    model_override: Optional[str] = args.model
    history: List[Message] = [Message(role=Role.SYSTEM, content=_build_system_prompt())]
    tz = os.environ.get("JARVIS_TIMEZONE", "Asia/Jakarta")

    print("ANDY siap membantu, Bos. Ketik '/exit' keluar, '/status', 'bantuan',")
    print("  '/mode auto|ollama|classai', '/model <nama-model>' (atau '/model reset').")
    print(f"Mode aktif: {mode} | lokal: {router.local_model} | cloud: {router.cloud_model}")
    print("-" * 60)

    while True:
        try:
            user_input = input("Anda > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nANDY > Sampai jumpa, Bos.")
            return 0

        if not user_input:
            continue
        if user_input in ("/exit", "/quit", "keluar"):
            print("ANDY > Sampai jumpa, Bos.")
            return 0
        if user_input == "/clear":
            history = [Message(role=Role.SYSTEM, content=_build_system_prompt())]
            print("ANDY > Riwayat percakapan sudah dibersihkan, Bos.")
            continue
        if user_input == "/status":
            _cmd_status(args)
            continue
        handled, mode, model_override, reply = _handle_chat_slash_command(
            user_input,
            mode=mode,
            model_override=model_override,
            router=router,
        )
        if handled:
            if reply:
                print(f"ANDY > {reply}")
            continue

        decision = router.decide(
            user_input,
            engine_override=mode if mode != "auto" else None,
            model_override=model_override,
            allow_deterministic=not args.no_deterministic,
        )

        if decision.tier == "deterministic":
            t0 = time.perf_counter()
            cmd = match_command(user_input, execute=True, repo_dir=_repo_dir(), timezone=tz)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if cmd is not None:
                if not args.quiet_badge:
                    print(_format_badge(decision, elapsed_ms))
                print(f"ANDY > {cmd.response}")
                continue

        clean_input = strip_route_prefix(user_input)
        history.append(Message(role=Role.USER, content=clean_input))
        try:
            answer, elapsed_ms = _call_llm(decision, history)
        except Exception as exc:
            history.pop()
            print(f"ANDY > Maaf Bos, terjadi kendala: {exc}")
            continue
        history.append(Message(role=Role.ASSISTANT, content=answer))
        if not args.quiet_badge:
            print(_format_badge(decision, elapsed_ms))
        print(f"ANDY > {answer}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="andy",
        description="ANDY (Assistant Neural Digital Yourself) — Hybrid CLI di atas OpenJarvis",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Tampilkan status Ollama, ClassAI, dan persona ANDY")
    p_status.set_defaults(func=_cmd_status)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--engine", default=None, help="auto | ollama | classai")
        p.add_argument("--model", default=None, help="Override nama model")
        p.add_argument("--no-deterministic", action="store_true", help="Lewati router perintah cepat")
        p.add_argument("--quiet-badge", action="store_true", help="Sembunyikan badge tier/model")

    p_route = sub.add_parser("route", help="Simulasi keputusan hybrid routing tanpa memanggil LLM")
    _add_common(p_route)
    p_route.add_argument("prompt", nargs="+", help="Teks perintah atau pertanyaan")
    p_route.set_defaults(func=_cmd_route)

    p_ask = sub.add_parser("ask", help="Kirim satu pertanyaan/perintah ke ANDY")
    _add_common(p_ask)
    p_ask.add_argument("prompt", nargs="+", help="Teks perintah atau pertanyaan")
    p_ask.set_defaults(func=_cmd_ask)

    p_chat = sub.add_parser("chat", help="Mulai sesi obrolan interaktif dengan ANDY")
    _add_common(p_chat)
    p_chat.set_defaults(func=_cmd_chat)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
