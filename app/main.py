import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.db import init_db
from app.routers import candidates, compliance, jobs

logging.basicConfig(level=logging.INFO)
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Tryfacta Fair Screening", version="1.0.0", lifespan=lifespan,
              description="Blind, explainable, auditable resume ranking for US federal & healthcare hiring.")
app.include_router(jobs.router)
app.include_router(candidates.router)
app.include_router(compliance.router)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    s = get_settings()
    return {"status": "ok", "embedding": s.embedding_model if s.embedding_backend != "hash" else "hash",
            "llm": s.llm_model if s.llm_enabled else "disabled"}
