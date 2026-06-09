from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import agent, experiments, health, images, search
from app.config import settings
from app.database import Base, engine
from app.services.model_service import ModelReadinessError


Base.metadata.create_all(bind=engine)

app = FastAPI(title="VisionVault Agent API", version="1.0.0")

origins = ["*"] if settings.cors_origins == "*" else [item.strip() for item in settings.cors_origins.split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/data", StaticFiles(directory=settings.data_dir), name="data")


@app.exception_handler(ModelReadinessError)
async def model_readiness_handler(_request: Request, exc: ModelReadinessError) -> JSONResponse:
    return JSONResponse(status_code=503, content=exc.to_payload())


@app.get("/")
def root() -> dict:
    return {"message": "VisionVault Agent API is running"}


app.include_router(health.router, prefix="/api/health", tags=["health"])
app.include_router(images.router, prefix="/api/images", tags=["images"])
app.include_router(search.router, prefix="/api/search", tags=["search"])
app.include_router(agent.router, prefix="/api/agent", tags=["agent"])
app.include_router(experiments.router, prefix="/api/experiments", tags=["experiments"])

