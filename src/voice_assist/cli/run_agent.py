"""Unified entry point for the voice booking assistant."""

import argparse
import asyncio
import socket
import sys

from voice_assist.agent.factory import ApplicationFactory
from voice_assist.config.settings import get_settings


def _bind_check_host(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "::") else host


def resolve_listen_port(host: str, preferred: int, *, strict: bool = False) -> int:
    """Return `preferred` if free, else the next free port (unless strict)."""
    check_host = _bind_check_host(host)
    for candidate in range(preferred, preferred + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((check_host, candidate))
                return candidate
            except OSError:
                continue
    if strict:
        raise SystemExit(f"Port {preferred} is in use and no free port found up to {preferred + 99}.")
    raise SystemExit("No free TCP port found for the voice assistant.")


async def _chat_loop(factory: ApplicationFactory) -> None:
    settings = get_settings()
    if not settings.has_llm_credentials():
        print("Set API key for your LLM_PROVIDER in .env (OPENAI_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY)")
        sys.exit(1)
    assistant = factory.build_voice_assistant()
    session_id = "cli"
    print("دستیار رزرو (متن). خروج: quit\n")
    while True:
        user = input("شما: ").strip()
        if user.lower() in {"q", "quit", "exit"}:
            break
        reply = await assistant.handle_text(user, session_id=session_id, channel="cli")
        print(f"دستیار: {reply.assistant_text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice AI booking assistant")
    parser.add_argument(
        "mode",
        choices=["chat", "serve"],
        help="chat = interactive text; serve = FastAPI (see APP_PORT / --port)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="default: APP_PORT from .env (8765); use 0 for first free port from APP_PORT",
    )
    parser.add_argument(
        "--strict-port",
        action="store_true",
        help="fail if --port is busy instead of trying the next free port",
    )
    args = parser.parse_args()
    settings = get_settings()
    requested = settings.app_port if args.port is None else args.port
    if requested == 0:
        requested = settings.app_port
    port = resolve_listen_port(args.host, requested, strict=args.strict_port)
    if port != requested:
        print(f"Note: port {requested} is in use (e.g. another uvicorn/Docker). Using {port}.")

    factory = ApplicationFactory()

    if args.mode == "chat":
        asyncio.run(_chat_loop(factory))
        return

    import uvicorn

    print(f"Voice UI: http://{args.host}:{port}/  |  API docs: http://{args.host}:{port}/docs")
    uvicorn.run(
        "voice_assist.api.app:app",
        host=args.host,
        port=port,
        factory=False,
        reload=settings.environment == "development",
    )


if __name__ == "__main__":
    main()