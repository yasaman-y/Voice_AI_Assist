import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from voice_assist.agent.factory import ApplicationFactory
from voice_assist.api.media import router as media_router
from voice_assist.api.routes import router as v1_router
from voice_assist.config.logging_setup import LOG_DIR, setup_logging
from voice_assist.config.logging_utils import log_error_full
from voice_assist.config.settings import ENV_FILE, first_configured_llm_provider, get_settings
from voice_assist.telephony.twilio_webhooks import router as twilio_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    log = logging.getLogger("voice_assist")
    if not ENV_FILE.is_file():
        log.warning("No .env at %s — copy .env.example and add API keys.", ENV_FILE)
    elif not first_configured_llm_provider(settings):
        log.warning("No LLM API keys in .env (OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY).")
    log.info("Log files: %s/voice_assist.log and %s/errors.log", LOG_DIR, LOG_DIR)
    factory = ApplicationFactory(settings)
    app.state.voice_assistant = factory.build_voice_assistant()
    app.state.settings = settings
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Voice Assist API", version="0.2.0", lifespan=lifespan)
    log = logging.getLogger("voice_assist")

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        from starlette.exceptions import HTTPException as StarletteHTTPException

        if isinstance(exc, StarletteHTTPException):
            if exc.status_code >= 500:
                log.error(
                    "HTTP %s %s %s\n%s",
                    exc.status_code,
                    request.method,
                    request.url.path,
                    exc.detail,
                )
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        log_error_full(
            log,
            f"Unhandled {request.method} {request.url.path}",
            exc,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. See logs/errors.log."},
        )
    app.include_router(v1_router)
    app.include_router(media_router)
    app.include_router(twilio_router)

    static_dir = Path(__file__).resolve().parent.parent / "static"

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def web_ui() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/ui", include_in_schema=False)
    async def web_ui_alias() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    return app


app = create_app()