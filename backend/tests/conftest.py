"""Shared pytest fixtures for Privacy Gateway tests."""

import os
import tempfile

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest

from detection.gliner_engine import GLiNERDetectionEngine
from detection.presidio_engine import PresidioDetectionEngine

# Provide ephemeral test keys and temp DBs for API test sessions if not supplied
os.environ.setdefault("TOKEN_VAULT_KEY", Fernet.generate_key().decode("utf-8"))
os.environ.setdefault(
    "AUDIT_DB_PATH",
    os.path.join(tempfile.gettempdir(), "privacy_gateway_pytest_audit.db"),
)
os.environ.setdefault(
    "ACCESS_DB_PATH",
    os.path.join(tempfile.gettempdir(), "privacy_gateway_pytest_access.db"),
)


@pytest.fixture(scope="session")
def engine() -> PresidioDetectionEngine:
    """Initialize PresidioDetectionEngine once per test session."""
    return PresidioDetectionEngine()


@pytest.fixture(scope="session")
def gliner_engine() -> GLiNERDetectionEngine:
    """Initialize GLiNERDetectionEngine once per test session using local cached weights."""
    return GLiNERDetectionEngine()


def authenticate_test_client(_client: TestClient, role: str = "ADMIN") -> dict[str, str]:
    """Compatibility no-op: authentication has been removed from the gateway."""
    return {}
