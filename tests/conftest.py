import os
import pytest
from app.config import get_settings


@pytest.fixture(autouse=True)
def default_test_environment(monkeypatch):
    """Ensure tests run offline by default without making live provider calls."""
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
