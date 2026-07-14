import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core.config import settings

client = TestClient(app)
headers = {"X-API-Key": settings.SECRET_API_KEY}

def test_health_endpoint() -> None:
    """Verifies the health check is accessible and returns success status."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_unauthorized_access() -> None:
    """Ensures protected endpoints return 401 when API key is missing."""
    # List documents
    res_list = client.get("/api/v1/documents")
    assert res_list.status_code == 401
    
    # Upload
    res_upload = client.post("/api/v1/documents/upload")
    assert res_upload.status_code == 401
    
    # Delete
    res_delete = client.delete("/api/v1/documents/sample.pdf")
    assert res_delete.status_code == 401

def test_invalid_api_key() -> None:
    """Ensures protected endpoints return 403 forbidden when API key is invalid."""
    bad_headers = {"X-API-Key": "incorrect_key_123"}
    response = client.get("/api/v1/documents", headers=bad_headers)
    assert response.status_code == 403
    assert response.json() == {"detail": "Invalid API Key."}

def test_authorized_list_documents() -> None:
    """Verifies that listing documents works with a valid API key."""
    response = client.get("/api/v1/documents", headers=headers)
    assert response.status_code == 200
    assert isinstance(response.json(), list)
