"""FastAPI router for access request approvals and governance management."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from access.access_service import (
    AccessControlService,
    AccessRequestConflictError,
    AccessRequestNotFoundError,
    SelfApprovalForbiddenError,
)
from access.dependencies import (
    DEFAULT_ADMIN_ID,
    DEFAULT_ENTERPRISE_ID,
    get_access_service,
)
from access.enterprise_router import to_access_request_response, to_permission_response
from schemas.access_schema import (
    AccessRequestListResponse,
    AccessRequestResponse,
    AdminEnterpriseListResponse,
    AdminEnterpriseSummary,
    ApprovalDecisionResponse,
    ApproveAccessRequestBody,
    RejectAccessRequestBody,
)

router = APIRouter(prefix="/api/admin", tags=["Access Governance Management"])


@router.get("/enterprises", response_model=AdminEnterpriseListResponse)
async def list_enterprises(
    access_service: AccessControlService = Depends(get_access_service),
) -> AdminEnterpriseListResponse:
    """List workspace summaries and active permission counts (no user accounts)."""
    raw_summaries = access_service.list_workspace_summaries(DEFAULT_ENTERPRISE_ID)
    summaries = [AdminEnterpriseSummary(**item) for item in raw_summaries]
    return AdminEnterpriseListResponse(
        success=True,
        total=len(summaries),
        enterprises=summaries,
    )


@router.get("/access-requests", response_model=AccessRequestListResponse)
async def list_all_access_requests(
    status_filter: Optional[str] = Query(
        default=None,
        alias="status",
        description="Optional filter: PENDING, APPROVED, or REJECTED.",
    ),
    access_service: AccessControlService = Depends(get_access_service),
) -> AccessRequestListResponse:
    """List all access requests across the gateway."""
    normalized_status: Optional[str] = None
    if status_filter is not None:
        normalized_status = status_filter.strip().upper()
        if normalized_status not in ("PENDING", "APPROVED", "REJECTED"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid status filter. Allowed: PENDING, APPROVED, REJECTED.",
            )
    records = access_service.list_all_requests(status_filter=normalized_status)
    return AccessRequestListResponse(
        success=True,
        total=len(records),
        requests=[to_access_request_response(r) for r in records],
    )


@router.get("/access-requests/{request_id}", response_model=AccessRequestResponse)
async def get_access_request_admin(
    request_id: str,
    access_service: AccessControlService = Depends(get_access_service),
) -> AccessRequestResponse:
    """Inspect a single access request."""
    record = access_service.get_request_by_id(request_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Access request not found.",
        )
    return to_access_request_response(record)


@router.post(
    "/access-requests/{request_id}/approve",
    response_model=ApprovalDecisionResponse,
)
async def approve_access_request(
    request_id: str,
    payload: Optional[ApproveAccessRequestBody] = None,
    access_service: AccessControlService = Depends(get_access_service),
) -> ApprovalDecisionResponse:
    """Approve an access request and atomically grant purpose-scoped permissions."""
    approved_actions = (
        {k: v.value for k, v in payload.approved_actions.items()}
        if payload is not None and payload.approved_actions is not None
        else None
    )
    review_notes = payload.review_notes if payload is not None else None
    try:
        updated_req, granted_perms = access_service.approve_request(
            request_id=request_id,
            admin_user_id=DEFAULT_ADMIN_ID,
            approved_actions=approved_actions,
            review_notes=review_notes,
        )
        return ApprovalDecisionResponse(
            success=True,
            access_request=to_access_request_response(updated_req),
            granted_permissions=[to_permission_response(p) for p in granted_perms],
        )
    except AccessRequestNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SelfApprovalForbiddenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except AccessRequestConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/access-requests/{request_id}/reject",
    response_model=ApprovalDecisionResponse,
)
async def reject_access_request(
    request_id: str,
    payload: RejectAccessRequestBody,
    access_service: AccessControlService = Depends(get_access_service),
) -> ApprovalDecisionResponse:
    """Reject an access request with a recorded reason (grants zero permissions)."""
    try:
        updated_req = access_service.reject_request(
            request_id=request_id,
            admin_user_id=DEFAULT_ADMIN_ID,
            reason=payload.reason,
        )
        return ApprovalDecisionResponse(
            success=True,
            access_request=to_access_request_response(updated_req),
            granted_permissions=[],
        )
    except AccessRequestNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SelfApprovalForbiddenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except AccessRequestConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
