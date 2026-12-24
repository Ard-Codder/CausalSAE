import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse

from app.config import get_settings
from app.ml.runtime import ModelHub
from app.openapi_docs import APP_DESCRIPTION, OPENAPI_TAGS
from app.routers import auth, experiments, info, ml, models
from app.seed import run_seed


def _load_runtime(hub: ModelHub) -> None:
    try:
        hub.load()
    except Exception as exc:
        hub.runtime.ready = False
        hub.runtime.detail = str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    hub = ModelHub(settings)
    app.state.hub = hub
    app.state.runtime = hub.runtime
    try:
        run_seed(settings)
    except Exception:
        # DB may be unavailable during isolated imports; routers still serve /info.
        pass
    thread = threading.Thread(target=_load_runtime, args=(hub,), daemon=True)
    thread.start()
    yield
    hub.unload()


def create_app() -> FastAPI:
    app = FastAPI(
        title="CausalSAE API",
        version="0.2.0",
        description=APP_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
        docs_url=None,
    )
    app.include_router(info.router)
    app.include_router(auth.router)
    app.include_router(models.router)
    app.include_router(ml.router)
    app.include_router(experiments.router)

    @app.get("/docs", include_in_schema=False)
    def swagger_docs() -> HTMLResponse:
        raw = get_swagger_ui_html(
            openapi_url=app.openapi_url or "/openapi.json",
            title=f"{app.title} - Swagger UI",
        ).body
        html = bytes(raw).decode("utf-8")
        html = html.replace(
            "</head>",
            "<style>html,body,.swagger-ui{background:#fff;color:#3b4151;}</style></head>",
        )
        return HTMLResponse(html)

    return app


app = create_app()
