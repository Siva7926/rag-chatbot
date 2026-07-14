import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.core.security import RateLimitingMiddleware
from app.api.endpoints import router as api_router

logger = get_logger(__name__)

# Initialize structured logging system
setup_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles application startup and shutdown lifecycle tasks.
    """
    logger.info("Initializing RAG Chatbot FastAPI Service...")
    # Verify/create storage paths
    try:
        settings.upload_path
        settings.vectorstore_path
        logger.info(f"Storage path check complete: upload_dir={settings.UPLOAD_DIR}, vectorstore_dir={settings.VECTORSTORE_DIR}")
    except Exception as e:
        logger.error(f"Failed to create or access configuration directories: {e}")
    yield
    logger.info("Stopping RAG Chatbot FastAPI Service...")

app = FastAPI(
    title=settings.PROJECT_NAME,
    lifespan=lifespan,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url=f"{settings.API_V1_STR}/docs",
    redoc_url=f"{settings.API_V1_STR}/redoc",
)

# Enable CORS for frontend and cross-origin clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust origin lists in production setups
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach rate limit security layer
app.add_middleware(
    RateLimitingMiddleware, 
    limit=settings.RATE_LIMIT_PER_MINUTE
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all middleware exception handler returning structured JSON
    instead of exposing internal traceback data.
    """
    logger.error(f"Unhandled error encountered on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please contact system support."}
    )

# Register API routes
app.include_router(api_router, prefix=settings.API_V1_STR)
