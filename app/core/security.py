import time
import os
from collections import defaultdict
from fastapi import HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader
from fastapi.requests import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from app.core.config import settings

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Security(API_KEY_HEADER)) -> str:
    """
    Validate that request contains correct SECRET_API_KEY in the X-API-Key header.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API Key. Provide X-API-Key header."
        )
    if api_key != settings.SECRET_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API Key."
        )
    return api_key

class RateLimitingMiddleware(BaseHTTPMiddleware):
    """
    In-memory rate limiter client host tracker.
    Checks client requests against sliding window of 60 seconds.
    """
    def __init__(self, app, limit: int = settings.RATE_LIMIT_PER_MINUTE):
        super().__init__(app)
        self.limit = limit
        self.requests = defaultdict(list)

    async def dispatch(self, request: Request, call_next):
        # Exclude endpoints like health checks
        if request.url.path == f"{settings.API_V1_STR}/health":
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        
        # Keep track of window timestamp
        self.requests[client_ip] = [t for t in self.requests[client_ip] if now - t < 60]
        
        if len(self.requests[client_ip]) >= self.limit:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Too many requests. Rate limit exceeded. Try again in a minute."}
            )
        
        self.requests[client_ip].append(now)
        return await call_next(request)

# File validation constraints
MAX_FILE_SIZE = 15 * 1024 * 1024  # 15 MB limit
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}

def validate_uploaded_file(filename: str, file_size: int) -> None:
    """
    Validates file format extension and raw file payload size limits.
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format {ext}. Supported formats are: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE // (1024 * 1024)}MB."
        )
