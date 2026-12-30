"""Comprehensive tests for Access Request & Policy Permission Approval workflow (no auth)."""

from pathlib import Path
from unittest.mock import MagicMock

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import pytest

from access.access_service import SelfApprovalForbiddenError
from access.dependencies import DEFAULT_ENTERPRISE_ID, get_access_service
from llm.llm_service import LLMService
import main
from main import app
from policy.policy_engine import PolicyEngine
from policy.policy_loader import load_policy_config
from schemas.detection_schema import DetectedEntity
from security.encryption import MappingEncryptor
from security.secure_storage import InMemoryTokenVault
from tokenization.mapping_manager import MappingManager


def _setup_isolated_dbs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ACCESS_DB_PATH", str(tmp_path / "access_control.db"))
    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))


def test_access_request_and_approval_workflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _setup_isolated_dbs(monkeypatch, tmp_path)

    with TestClient(app) as client:
        access_svc = get_access_service()

        # 1. Extra field (forged enterprise_id) rejected with 422
        bad_req = client.post(
            "/api/enterprise/access-requests",
            json={
                "enterprise_id": "forged-id",
                "purpose": "LOAN_PROCESSING",
                "requested_entities": ["PERSON", "PAN"],
                "requested_actions": {"PERSON": "TOKENIZE", "PAN": "TOKENIZE"},
                "justification": "Loan underwriting workflow.",
            },
        )
        assert bad_req.status_code == 422

        # 2. Submit two access requests directly without JWT login
        req1 = client.post(
            "/api/enterprise/access-requests",
            json={
                "purpose": "LOAN_PROCESSING",
                "requested_entities": ["PERSON", "PAN", "LOAN_AMOUNT", "EMAIL"],
                "requested_actions": {
                    "PERSON": "TOKENIZE",
                    "PAN": "TOKENIZE",
                    "LOAN_AMOUNT": "ALLOW",
                    "EMAIL": "MASK",
                },
                "justification": "Automated loan underwriting pipeline.",
            },
        )
        assert req1.status_code == 201
        req1_id = req1.json()["request_id"]
        assert req1.json()["status"] == "PENDING"
        assert req1.json()["enterprise_id"] == DEFAULT_ENTERPRISE_ID

        req2 = client.post(
            "/api/enterprise/access-requests",
            json={
                "purpose": "INSURANCE",
                "requested_entities": ["PERSON"],
                "requested_actions": {"PERSON": "TOKENIZE"},
                "justification": "Insurance policy underwriting.",
            },
        )
        assert req2.status_code == 201
        req2_id = req2.json()["request_id"]

        # 3. List & inspect requests
        list_res = client.get("/api/enterprise/access-requests")
        assert list_res.status_code == 200
        assert list_res.json()["total"] == 2

        single_res = client.get(f"/api/enterprise/access-requests/{req1_id}")
        assert single_res.status_code == 200
        assert single_res.json()["request_id"] == req1_id

        # 4. Admin listing & workspace summary work without auth
        ent_list = client.get("/api/admin/enterprises")
        assert ent_list.status_code == 200
        assert ent_list.json()["total"] >= 1

        pending_list = client.get("/api/admin/access-requests?status=PENDING")
        assert pending_list.status_code == 200
        assert pending_list.json()["total"] == 2

        # 5. Selective approval grants permissions for selected entities
        approve_res = client.post(
            f"/api/admin/access-requests/{req1_id}/approve",
            json={
                "approved_actions": {
                    "PERSON": "TOKENIZE",
                    "PAN": "TOKENIZE",
                    "LOAN_AMOUNT": "ALLOW",
                },
                "review_notes": "Approved for loan underwriting.",
            },
        )
        assert approve_res.status_code == 200
        app_data = approve_res.json()
        assert app_data["access_request"]["status"] == "APPROVED"
        assert len(app_data["granted_permissions"]) == 3

        # Duplicate / already-reviewed approval returns 409
        dup_approve = client.post(f"/api/admin/access-requests/{req1_id}/approve")
        assert dup_approve.status_code == 409

        # 6. Rejection records reason & grants zero permissions
        reject_res = client.post(
            f"/api/admin/access-requests/{req2_id}/reject",
            json={"reason": "Insufficient business justification for insurance."},
        )
        assert reject_res.status_code == 200
        assert reject_res.json()["access_request"]["status"] == "REJECTED"
        assert reject_res.json()["granted_permissions"] == []

        perms = client.get("/api/enterprise/permissions").json()
        assert len(perms) == 3

        # 7. Tokenize works directly without JWT
        tok_res = client.post(
            "/api/tokenize",
            json={
                "text": "My name is Rahul Sharma and PAN is ABCDE1234F.",
                "purpose": "LOAN_PROCESSING",
            },
        )
        assert tok_res.status_code == 200

        # 8. Audit events recorded for submission, approval, permission, rejection
        events = access_svc.list_audit_events(enterprise_id=DEFAULT_ENTERPRISE_ID)
        event_types = {e["event_type"] for e in events}
        assert {
            "ACCESS_REQUEST_SUBMITTED",
            "ACCESS_REQUEST_APPROVED",
            "PERMISSION_GRANTED",
            "ACCESS_REQUEST_REJECTED",
        }.issubset(event_types)


def test_self_approval_blocked_in_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _setup_isolated_dbs(monkeypatch, tmp_path)
    with TestClient(app):
        ent_id = "workspace-self"
        access_svc = get_access_service()
        req = access_svc.create_access_request(
            enterprise_id=ent_id,
            purpose="GENERAL",
            requested_entities=["PERSON"],
            requested_actions={"PERSON": "TOKENIZE"},
            justification="Self approval test.",
        )
        with pytest.raises(SelfApprovalForbiddenError):
            access_svc.approve_request(request_id=req.request_id, admin_user_id=ent_id)


def test_policy_integration_global_block_raw_pii_and_business_fields() -> None:
    cfg = load_policy_config()
    entities_cs = [
        DetectedEntity(
            entity_type="AADHAAR",
            text="2345 6789 0123",
            start=0,
            end=14,
            confidence=0.95,
            source="presidio",
        )
    ]

    # Global BLOCK cannot be overridden (CUSTOMER_SUPPORT has AADHAAR=BLOCK)
    engine = PolicyEngine(config=cfg, allow_raw_pii_to_llm=True)
    res_block = engine.evaluate_for_enterprise(
        entities=entities_cs,
        enterprise_permissions={"AADHAAR": "TOKENIZE"},
        purpose="CUSTOMER_SUPPORT",
    )
    assert res_block.blocked is True
    assert "AADHAAR" in res_block.blocked_entity_types

    # Raw PII ALLOW respects ALLOW_RAW_PII_TO_LLM
    entities_loc = [
        DetectedEntity(
            entity_type="LOCATION",
            text="Mumbai",
            start=0,
            end=6,
            confidence=0.9,
            source="gliner",
        ),
        DetectedEntity(
            entity_type="LOAN_AMOUNT",
            text="500000",
            start=10,
            end=16,
            confidence=0.9,
            source="custom",
        ),
    ]
    engine_no_raw = PolicyEngine(config=cfg, allow_raw_pii_to_llm=False)
    res_denied_raw = engine_no_raw.evaluate_for_enterprise(
        entities=entities_loc,
        enterprise_permissions={"LOCATION": "ALLOW", "LOAN_AMOUNT": "ALLOW"},
        purpose="CUSTOMER_SUPPORT",
    )
    assert res_denied_raw.blocked is True
    assert res_denied_raw.policy_actions["LOCATION"] == "BLOCK"
    assert res_denied_raw.policy_actions["LOAN_AMOUNT"] == "ALLOW"

    engine_raw_ok = PolicyEngine(config=cfg, allow_raw_pii_to_llm=True)
    res_raw_ok = engine_raw_ok.evaluate_for_enterprise(
        entities=entities_loc,
        enterprise_permissions={"LOCATION": "ALLOW", "LOAN_AMOUNT": "ALLOW"},
        purpose="CUSTOMER_SUPPORT",
    )
    assert res_raw_ok.blocked is False
    assert res_raw_ok.policy_actions["LOCATION"] == "ALLOW"
    assert res_raw_ok.policy_actions["LOAN_AMOUNT"] == "ALLOW"
    assert res_raw_ok.raw_pii_allowed_entities == ("LOCATION",)


def test_vault_isolation_and_audit_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _setup_isolated_dbs(monkeypatch, tmp_path)
    monkeypatch.delenv("AUDIT_API_KEY", raising=False)

    # Vault cross-tenant isolation
    key = Fernet.generate_key()
    mm = MappingManager(MappingEncryptor(key), InMemoryTokenVault())
    mm.store_mapping("req-1", {"<PERSON_1>": "Rahul"}, enterprise_id="ent-a")
    assert mm.retrieve_mapping("req-1", enterprise_id="ent-a") == {"<PERSON_1>": "Rahul"}
    with pytest.raises(PermissionError):
        mm.retrieve_mapping("req-1", enterprise_id="ent-b")

    with TestClient(app) as client:
        mock_client = MagicMock()
        mock_client.provider_name = "mock"
        mock_client.model_name = "mock-1"
        mock_client.is_configured = True
        mock_client.generate_content = MagicMock(return_value="Hello <PERSON_1>")
        monkeypatch.setattr(
            main,
            "_llm_service",
            LLMService(client=mock_client, audit_store=main._audit_service),
        )

        gen = client.post(
            "/api/generate",
            json={"text": "My name is Rahul Sharma.", "purpose": "GENERAL"},
        )
        assert gen.status_code == 200
        req_id = gen.json()["request_id"]

        audit_list = client.get("/api/audit")
        assert audit_list.status_code == 200
        assert audit_list.json()["total_records"] >= 1

        audit_single = client.get(f"/api/audit/{req_id}")
        assert audit_single.status_code == 200
        assert audit_single.json()["request_id"] == req_id
