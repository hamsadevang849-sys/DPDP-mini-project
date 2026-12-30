"""FastAPI dependencies and local workspace defaults for access control."""

from typing import Optional

from fastapi import HTTPException, Request, status

from access.access_service import AccessControlService

DEFAULT_ENTERPRISE_ID = "default-enterprise"
DEFAULT_ADMIN_ID = "local-admin"

_access_service: Optional[AccessControlService] = None


def set_access_service(service: Optional[AccessControlService]) -> None:
    """Register the active AccessControlService singleton during FastAPI lifespan."""
    global _access_service
    _access_service = service


def get_access_service(request: Request = None) -> AccessControlService:
    """Return initialized AccessControlService from app.state or fallback singleton."""
    if request is not None:
        state_service = getattr(request.app.state, "access_service", None)
        if state_service is not None:
            return state_service
    if _access_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Access control service is not initialized.",
        )
    return _access_service
