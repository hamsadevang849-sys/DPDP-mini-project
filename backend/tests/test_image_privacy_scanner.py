"""Comprehensive test suite for Image Privacy Scanner.

Covers:
1. JPG upload and processing
2. PNG upload and processing
3. OCR extraction and text recognition
4. Sensitive entity detection (Person, Address, Location, Email, Phone, PAN, Aadhaar)
5. Bounding-box localization and Gaussian blur application
6. Redacted image retrieval and download endpoint
7. Original image comparison endpoint
8. Invalid image format and corrupted image rejection
9. Oversized image rejection (> 15MB)
10. Tenant isolation and access controls
11. Ground-truth benchmark evaluation metrics
"""

import io
import os
import shutil
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest
from fastapi.testclient import TestClient

from images.image_processing_service import ImageProcessingService
from images.image_router import set_image_service
import main


def create_test_image(text_lines, format="PNG", size=(700, 300)):
    """Generate in-memory test image with clear text."""
    img = Image.new("RGB", size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 30
    for line in text_lines:
        draw.text((40, y), line, fill=(0, 0, 0))
        y += 45

    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


@pytest.fixture(scope="module")
def image_service_fixture():
    """Create isolated ImageProcessingService using temp directory."""
    temp_dir = tempfile.mkdtemp(prefix="test_images_")
    # Copy models (easyocr, yunet, yolo) into isolated test service directory
    for m in ["easyocr", "yunet", "yolo"]:
        src_models = os.path.abspath(os.path.join("data", "models", m))
        dst_models = os.path.join(temp_dir, "models", m)
        if os.path.exists(src_models):
            os.makedirs(os.path.dirname(dst_models), exist_ok=True)
            try:
                shutil.copytree(src_models, dst_models)
            except Exception:
                pass

    service = ImageProcessingService(data_dir=temp_dir)
    set_image_service(service)
    yield service
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_png_upload_and_ocr_detection(image_service_fixture):
    """Test PNG image scan, OCR extraction, and PII entity detection."""
    lines = [
        "Customer Name: Rajesh Kumar",
        "Residential Address: No. 42 MG Road, Bengaluru, Karnataka",
        "Mobile Phone: +91 9876543210",
        "Official Email: rajesh.kumar@example.com",
        "Income Tax PAN: ABCDE1234F",
    ]
    img_bytes = create_test_image(lines, format="PNG")

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="sample_customer_kyc.png",
        enterprise_id="ent-corp-01",
        blur_strength=25,
    )

    assert resp.image_id is not None
    assert resp.enterprise_id == "ent-corp-01"
    assert resp.file_format == "PNG"
    assert resp.total_detected_entities > 0
    assert resp.category_summary.total_entities == resp.total_detected_entities

    # Verify category counts detected
    categories = [e.entity_type for e in resp.detected_entities]
    assert "PAN" in categories or "PHONE" in categories or "EMAIL" in categories or "ADDRESS" in categories

    # Verify bounding box validity
    for ent in resp.detected_entities:
        bx, by, bw, bh = ent.bbox
        assert bx >= 0 and by >= 0
        assert bw > 0 and bh > 0
        assert bx + bw <= resp.image_width
        assert by + bh <= resp.image_height


def test_jpg_upload_and_blur_application(image_service_fixture):
    """Test JPG image scan and verify OpenCV Gaussian blurring modifies image pixels."""
    lines = [
        "Cardholder: Priya Sharma",
        "PAN: BCDFE5678G",
        "Address: Sector 14, Gurugram, Haryana",
    ]
    img_bytes = create_test_image(lines, format="JPEG")

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="pan_card.jpg",
        enterprise_id="ent-corp-01",
        blur_strength=30,
    )

    assert resp.file_format == "JPG"
    orig_path = image_service_fixture.get_image_filepath(resp.image_id, "ent-corp-01", "original")
    redact_path = image_service_fixture.get_image_filepath(resp.image_id, "ent-corp-01", "redacted")

    assert os.path.exists(orig_path)
    assert os.path.exists(redact_path)

    # Read original and redacted images with OpenCV
    orig_img = cv2.imread(orig_path)
    redact_img = cv2.imread(redact_path)

    assert orig_img.shape == redact_img.shape

    # If sensitive entities were detected, redacted image should differ from original in ROI
    if resp.total_detected_entities > 0:
        ent = resp.detected_entities[0]
        bx, by, bw, bh = ent.bbox
        orig_roi = orig_img[by:by+bh, bx:bx+bw]
        redact_roi = redact_img[by:by+bh, bx:bx+bw]
        # Pixels must not be identical due to Gaussian blur
        assert not np.array_equal(orig_roi, redact_roi)


def test_invalid_image_format_rejection(image_service_fixture):
    """Verify rejection of invalid formats (e.g. .exe, .txt)."""
    with pytest.raises(ValueError, match="Unsupported image format"):
        image_service_fixture.scan_and_redact_image(
            image_bytes=b"fake data",
            original_filename="malicious.exe",
            enterprise_id="ent-corp-01",
        )


def test_corrupted_image_data_rejection(image_service_fixture):
    """Verify rejection of corrupted image bytes."""
    with pytest.raises(ValueError, match="Corrupted or invalid image data"):
        image_service_fixture.scan_and_redact_image(
            image_bytes=b"not an image",
            original_filename="broken.png",
            enterprise_id="ent-corp-01",
        )


def test_oversized_image_rejection(image_service_fixture):
    """Verify rejection of files exceeding 15MB limit."""
    oversized = b"0" * (16 * 1024 * 1024)
    with pytest.raises(ValueError, match="exceeds maximum permitted limit"):
        image_service_fixture.scan_and_redact_image(
            image_bytes=oversized,
            original_filename="huge.jpg",
            enterprise_id="ent-corp-01",
        )


def test_tenant_isolation(image_service_fixture):
    """Verify Enterprise A cannot view or download Enterprise B's images."""
    lines = ["Name: Alice Wonder", "Phone: +91 9999988888"]
    img_bytes = create_test_image(lines, format="PNG")

    resp_a = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="tenant_a.png",
        enterprise_id="ent-corp-01",
    )

    # Tenant B tries to get details for Tenant A's image
    details_for_b = image_service_fixture.get_image_details(resp_a.image_id, "ent-corp-02")
    assert details_for_b is None

    # Tenant B tries to get filepath for Tenant A's image
    path_for_b = image_service_fixture.get_image_filepath(resp_a.image_id, "ent-corp-02", "redacted")
    assert path_for_b is None


def test_benchmark_evaluation(image_service_fixture):
    """Verify ground-truth evaluation metrics computation."""
    eval_resp = image_service_fixture.evaluate_ground_truth(
        dataset_name="Test-Identity-Benchmark",
        samples=[],
    )

    assert eval_resp.dataset_name == "Test-Identity-Benchmark"
    assert eval_resp.total_samples > 0
    assert eval_resp.total_ground_truth_entities > 0
    assert 0.0 <= eval_resp.overall_precision <= 1.0
    assert 0.0 <= eval_resp.overall_recall <= 1.0
    assert 0.0 <= eval_resp.overall_f1 <= 1.0
    assert len(eval_resp.per_category) > 0


def test_api_endpoints_directly(image_service_fixture):
    """Test full Image Privacy Scanner API router endpoints."""
    from fastapi import UploadFile
    from images.image_router import (
        scan_image,
        get_image_details,
        get_original_image,
        get_redacted_image,
        download_redacted_image,
        list_image_scans,
        evaluate_image_model,
    )
    from images.image_schema import ImageEvaluationRequest

    # 1. POST /api/images/scan
    img_bytes = create_test_image(["Name: Dev User", "Email: dev@test.com", "PAN: PQRST9876U"])
    upload = UploadFile(filename="test_kyc.png", file=io.BytesIO(img_bytes))

    scan_res = scan_image(
        file=upload,
        blur_strength=25,
        service=image_service_fixture,
    )
    assert scan_res.image_id is not None
    assert scan_res.file_format == "PNG"
    assert scan_res.total_detected_entities > 0

    # 2. GET /api/images/{image_id}/details
    det_resp = get_image_details(
        image_id=scan_res.image_id,
        service=image_service_fixture,
    )
    assert det_resp.image_id == scan_res.image_id
    assert det_resp.original_filename == "test_kyc.png"

    # 3. GET /api/images/{image_id}/original
    orig_resp = get_original_image(
        image_id=scan_res.image_id,
        service=image_service_fixture,
    )
    assert orig_resp.status_code == 200
    assert orig_resp.media_type.startswith("image/")

    # 4. GET /api/images/{image_id}/redacted
    redact_resp = get_redacted_image(
        image_id=scan_res.image_id,
        service=image_service_fixture,
    )
    assert redact_resp.status_code == 200
    assert redact_resp.media_type.startswith("image/")

    # 5. GET /api/images/{image_id}/download
    dl_resp = download_redacted_image(
        image_id=scan_res.image_id,
        service=image_service_fixture,
    )
    assert dl_resp.status_code == 200
    assert "privacy_protected_" in dl_resp.filename

    # 6. GET /api/images/history
    hist_resp = list_image_scans(
        limit=10,
        service=image_service_fixture,
    )
    assert hist_resp.total_count >= 1

    # 7. POST /api/images/evaluate
    eval_resp = evaluate_image_model(
        request=ImageEvaluationRequest(dataset_name="API-Benchmark"),
        service=image_service_fixture,
    )
    assert eval_resp.dataset_name == "API-Benchmark"
    assert eval_resp.overall_f1 >= 0.0


def test_single_person_face_blur(image_service_fixture):
    """Test single-person photo face detection, confidence, padding, and Face Blur mode."""
    import skimage.data

    astro_rgb = skimage.data.astronaut()
    # Encode as JPEG bytes
    astro_bgr = cv2.cvtColor(astro_rgb, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".jpg", astro_bgr)
    img_bytes = buf.tobytes()

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="portrait_astronaut.jpg",
        enterprise_id="ent-corp-01",
        blur_strength=30,
        privacy_mode="face_blur",
    )

    assert resp.privacy_mode == "face_blur"
    assert resp.faces_count >= 1

    face_ents = [e for e in resp.detected_entities if e.entity_type == "FACE"]
    assert len(face_ents) >= 1

    face = face_ents[0]
    assert face.confidence > 0.0
    bx, by, bw, bh = face.bbox
    assert bw > 10 and bh > 10
    assert bx >= 0 and by >= 0
    assert face.action == "BLUR"

    # Verify pixels are blurred on disk
    orig_path = image_service_fixture.get_image_filepath(resp.image_id, "ent-corp-01", "original")
    redact_path = image_service_fixture.get_image_filepath(resp.image_id, "ent-corp-01", "redacted")
    orig_img = cv2.imread(orig_path)
    redact_img = cv2.imread(redact_path)

    # Face region in redacted image must not equal original
    assert not np.array_equal(orig_img[by:by+bh, bx:bx+bw], redact_img[by:by+bh, bx:bx+bw])


def test_group_photo_and_small_faces_detection(image_service_fixture):
    """Test group photo with multiple people, small faces, and Complete Privacy mode."""
    import ultralytics
    pkg_dir = os.path.dirname(ultralytics.__file__)
    bus_path = os.path.join(pkg_dir, "assets", "bus.jpg")
    assert os.path.exists(bus_path)

    with open(bus_path, "rb") as f:
        img_bytes = f.read()

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="group_street_bus.jpg",
        enterprise_id="ent-corp-01",
        blur_strength=25,
        privacy_mode="complete_privacy",
    )

    assert resp.privacy_mode == "complete_privacy"
    # Bus image contains multiple people and faces
    assert resp.faces_count >= 1
    assert resp.people_count >= 1
    assert resp.total_detected_entities >= 2

    # Verify all detected entities are set to BLUR in complete_privacy
    for ent in resp.detected_entities:
        assert ent.action == "BLUR"


def test_side_facing_and_full_body_person_blur(image_service_fixture):
    """Test side-facing faces, full bodies, and Full Person Blur mode."""
    import ultralytics
    pkg_dir = os.path.dirname(ultralytics.__file__)
    zidane_path = os.path.join(pkg_dir, "assets", "zidane.jpg")
    assert os.path.exists(zidane_path)

    with open(zidane_path, "rb") as f:
        img_bytes = f.read()

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="players_action.jpg",
        enterprise_id="ent-corp-01",
        blur_strength=35,
        privacy_mode="person_blur",
    )

    assert resp.privacy_mode == "person_blur"
    assert resp.people_count >= 1
    assert resp.faces_count >= 1

    person_ents = [e for e in resp.detected_entities if e.entity_type == "PERSON_BODY"]
    assert len(person_ents) >= 1
    for pe in person_ents:
        assert pe.action == "BLUR"
        px, py, pw, ph = pe.bbox
        assert pw > 20 and ph > 20


def test_combined_people_and_sensitive_text(image_service_fixture):
    """Test image containing both human presence and sensitive PII text."""
    import skimage.data

    astro_rgb = skimage.data.astronaut()  # 512x512
    # Create larger canvas: image on left, KYC details on right
    canvas = Image.new("RGB", (1000, 512), color=(255, 255, 255))
    canvas.paste(Image.fromarray(astro_rgb), (0, 0))

    draw = ImageDraw.Draw(canvas)
    text_lines = [
        "Cardholder: Col. Eileen Collins",
        "PAN Number: ABCDE5432F",
        "Phone: +91 9123456789",
        "Email: eileen.collins@example.com",
        "Address: Indiranagar, Bengaluru, Karnataka",
    ]
    y = 50
    for line in text_lines:
        draw.text((540, y), line, fill=(0, 0, 0))
        y += 60

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="astronaut_kyc_card.png",
        enterprise_id="ent-corp-01",
        blur_strength=25,
        privacy_mode="complete_privacy",
    )

    assert resp.faces_count >= 1
    assert resp.sensitive_text_count >= 1
    assert resp.total_detected_entities >= 2
    assert resp.category_summary.face_count >= 1


def test_privacy_mode_isolation_behavior(image_service_fixture):
    """Verify selective blurring actions across the 3 privacy modes."""
    import skimage.data
    astro_rgb = skimage.data.astronaut()
    canvas = Image.new("RGB", (900, 512), color=(255, 255, 255))
    canvas.paste(Image.fromarray(astro_rgb), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((530, 80), "PAN: BCDFE9999K", fill=(0, 0, 0))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    # 1. Face blur mode -> only FACE is BLUR, text is DETECTED
    resp_face = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="mode_test.png",
        enterprise_id="ent-corp-01",
        privacy_mode="face_blur",
    )
    for ent in resp_face.detected_entities:
        if ent.entity_type == "FACE":
            assert ent.action == "BLUR"
        elif ent.entity_type == "PAN":
            assert ent.action == "DETECTED"

    # 2. Person blur mode -> FACE and PERSON_BODY are BLUR, text is DETECTED
    resp_person = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="mode_test.png",
        enterprise_id="ent-corp-01",
        privacy_mode="person_blur",
    )
    for ent in resp_person.detected_entities:
        if ent.entity_type in {"FACE", "PERSON_BODY"}:
            assert ent.action == "BLUR"
        elif ent.entity_type == "PAN":
            assert ent.action == "DETECTED"

    # 3. Complete privacy mode -> everything is BLUR
    resp_complete = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="mode_test.png",
        enterprise_id="ent-corp-01",
        privacy_mode="complete_privacy",
    )
    for ent in resp_complete.detected_entities:
        assert ent.action == "BLUR"


def test_ocr_error_handled_gracefully(image_service_fixture, monkeypatch):
    """Verify OCR runtime failures fall back gracefully with manual review notice."""
    img_bytes = create_test_image(["Name: Test User", "PAN: ABCDE1234F"], format="PNG")
    monkeypatch.setattr(
        image_service_fixture,
        "_get_ocr_reader",
        lambda: (None, "unavailable", "OCR engine unavailable; text PII detection skipped."),
    )

    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="ocr_fallback.png",
        enterprise_id="ent-corp-01",
    )
    assert resp.image_id is not None
    assert resp.requires_manual_review is True
    assert any("OCR" in reason for reason in resp.review_reasons)


def _load_test_font(size: int = 24, hindi: bool = False):
    from PIL import ImageFont
    candidates = (
        [r"C:\Windows\Fonts\Nirmala.ttc", r"C:\Windows\Fonts\arial.ttf"]
        if hindi
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\Nirmala.ttc"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_card_with_portrait(
    lines,
    size=(900, 480),
    portrait_box=(40, 100, 180, 210),
    hindi=False,
    blur_radius=0,
    rotate_deg=0,
):
    import skimage.data
    from PIL import ImageFilter

    canvas = Image.new("RGB", size, color=(250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = _load_test_font(size=24, hindi=hindi)

    if portrait_box is not None:
        px, py, pw, ph = portrait_box
        astro = Image.fromarray(skimage.data.astronaut()).resize((pw, ph))
        canvas.paste(astro, (px, py))
        text_x = px + pw + 35
    else:
        text_x = 45

    y = 50
    for line in lines:
        draw.text((text_x, y), line, fill=(15, 15, 15), font=font)
        y += 52

    if blur_radius > 0:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    if rotate_deg:
        canvas = canvas.rotate(-rotate_deg, expand=True, fillcolor=(250, 250, 252))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _assert_roi_blurred(service, scan_resp, entity_type: str) -> None:
    orig_path = service.get_image_filepath(scan_resp.image_id, scan_resp.enterprise_id, "original")
    redact_path = service.get_image_filepath(scan_resp.image_id, scan_resp.enterprise_id, "redacted")
    orig_img = cv2.imread(orig_path)
    redact_img = cv2.imread(redact_path)
    assert orig_img is not None and redact_img is not None
    assert not np.array_equal(orig_img, redact_img)

    matches = [e for e in scan_resp.detected_entities if e.entity_type == entity_type]
    assert len(matches) >= 1, f"Expected entity {entity_type}, got {[e.entity_type for e in scan_resp.detected_entities]}"
    bx, by, bw, bh = matches[0].bbox
    assert not np.array_equal(orig_img[by : by + bh, bx : bx + bw], redact_img[by : by + bh, bx : bx + bw])


def test_aadhaar_front_card_face_and_split_number_redaction(image_service_fixture):
    """Test synthetic Aadhaar front side: portrait face, un-prefixed name, DOB, and Aadhaar number."""
    img_bytes = _build_card_with_portrait(
        lines=[
            "GOVERNMENT OF INDIA",
            "Rahul Sharma",
            "DOB: 15/08/1992",
            "Mobile: +91 9876543210",
            "2345  6789  0123",
        ],
    )
    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="aadhaar_front.png",
        enterprise_id="ent-corp-01",
        blur_strength=30,
        privacy_mode="complete_privacy",
    )
    assert resp.faces_count >= 1
    assert resp.redaction_applied is True
    assert resp.ocr_confidence > 0.3

    etypes = {e.entity_type for e in resp.detected_entities}
    assert "FACE" in etypes
    assert "AADHAAR" in etypes
    assert "PERSON" in etypes
    assert "DOB" in etypes
    assert "PHONE" in etypes

    _assert_roi_blurred(image_service_fixture, resp, "FACE")
    _assert_roi_blurred(image_service_fixture, resp, "AADHAAR")


def test_aadhaar_back_card_address_and_hindi_support(image_service_fixture):
    """Test synthetic Aadhaar back side with English+Hindi address and PIN code."""
    img_bytes = _build_card_with_portrait(
        lines=[
            "Unique Identification Authority of India",
            "पता: Address: 42 MG Road, Indiranagar",
            "Bengaluru, Karnataka - 560038",
        ],
        portrait_box=None,
        hindi=True,
    )
    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="aadhaar_back.png",
        enterprise_id="ent-corp-01",
        privacy_mode="complete_privacy",
    )
    etypes = {e.entity_type for e in resp.detected_entities}
    assert "ADDRESS" in etypes
    assert "PIN_CODE" in etypes
    assert resp.redaction_applied is True
    _assert_roi_blurred(image_service_fixture, resp, "ADDRESS")


def test_pan_and_passport_cards_face_and_id_redaction(image_service_fixture):
    """Test PAN card and Passport card portrait face + ID redaction."""
    pan_bytes = _build_card_with_portrait(
        lines=[
            "INCOME TAX DEPARTMENT",
            "PRIYA NAIR",
            "DOB: 12/04/1990",
            "ABCDE1234F",
        ],
    )
    pan_resp = image_service_fixture.scan_and_redact_image(
        image_bytes=pan_bytes,
        original_filename="pan_card.png",
        enterprise_id="ent-corp-01",
        privacy_mode="complete_privacy",
    )
    pan_types = {e.entity_type for e in pan_resp.detected_entities}
    assert {"FACE", "PAN", "PERSON", "DOB"}.issubset(pan_types)
    _assert_roi_blurred(image_service_fixture, pan_resp, "FACE")
    _assert_roi_blurred(image_service_fixture, pan_resp, "PAN")

    pass_bytes = _build_card_with_portrait(
        lines=[
            "REPUBLIC OF INDIA PASSPORT",
            "Name: Vikram Malhotra",
            "DOB: 03/11/1988",
            "Passport No: K1234567",
        ],
    )
    pass_resp = image_service_fixture.scan_and_redact_image(
        image_bytes=pass_bytes,
        original_filename="passport_card.png",
        enterprise_id="ent-corp-01",
        privacy_mode="complete_privacy",
    )
    pass_types = {e.entity_type for e in pass_resp.detected_entities}
    assert {"FACE", "PASSPORT", "PERSON"}.issubset(pass_types)
    _assert_roi_blurred(image_service_fixture, pass_resp, "PASSPORT")


def test_invoice_gstin_and_non_aadhaar_12digit_exclusion(image_service_fixture):
    """Verify invoice GSTIN/email/phone are blurred while an ungrouped invoice 12-digit ID is not flagged as Aadhaar."""
    img_bytes = _build_card_with_portrait(
        lines=[
            "TAX INVOICE",
            "Invoice No: 100000000012",
            "GSTIN: 29ABCDE1234F1Z5",
            "Email: billing@acme.in",
            "Phone: +91 9876543210",
            "Address: Sector 14, Gurugram 122001",
        ],
        portrait_box=None,
    )
    resp = image_service_fixture.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="invoice.png",
        enterprise_id="ent-corp-01",
        privacy_mode="complete_privacy",
    )
    etypes = {e.entity_type for e in resp.detected_entities}
    assert "GSTIN" in etypes
    assert "EMAIL" in etypes
    assert "PHONE" in etypes
    assert "ADDRESS" in etypes
    assert "AADHAAR" not in etypes


def test_split_ocr_boxes_merged_into_single_aadhaar_bbox(image_service_fixture):
    """Unit test OCR box grouping and coordinate merging when Aadhaar is split across 3 boxes."""
    from images.image_processing_service import _OcrToken

    tokens = [
        _OcrToken(text="2345", conf=0.95, x1=100, y1=200, x2=160, y2=228),
        _OcrToken(text="6789", conf=0.92, x1=172, y1=201, x2=232, y2=229),
        _OcrToken(text="0123", conf=0.94, x1=244, y1=200, x2=304, y2=228),
    ]
    detected, _, _ = image_service_fixture._detect_pii_from_ocr(tokens, img_w=600, img_h=400)
    aadhaars = [d for d in detected if d.entity_type == "AADHAAR"]
    assert len(aadhaars) == 1
    assert aadhaars[0].bbox == [100, 200, 204, 29]


def test_blurry_and_rotated_card_detection_and_redaction(image_service_fixture):
    """Test blurry and 90-degree rotated identity document images."""
    blurry_bytes = _build_card_with_portrait(
        lines=[
            "GOVERNMENT OF INDIA",
            "Name: Ananya Sen",
            "PAN: ABCDE1234F",
            "2345 6789 0123",
        ],
        blur_radius=1.0,
    )
    blurry_resp = image_service_fixture.scan_and_redact_image(
        image_bytes=blurry_bytes,
        original_filename="blurry_id.png",
        enterprise_id="ent-corp-01",
    )
    assert blurry_resp.redaction_applied is True
    assert blurry_resp.faces_count >= 1
    assert any(e.entity_type in {"PAN", "AADHAAR"} for e in blurry_resp.detected_entities)

    rotated_bytes = _build_card_with_portrait(
        lines=[
            "INCOME TAX DEPARTMENT",
            "Name: Suresh Verma",
            "PAN: ABCDE1234F",
        ],
        rotate_deg=90,
    )
    rot_resp = image_service_fixture.scan_and_redact_image(
        image_bytes=rotated_bytes,
        original_filename="rotated_pan.png",
        enterprise_id="ent-corp-01",
    )
    assert rot_resp.redaction_applied is True
    assert rot_resp.faces_count >= 1
    assert any(e.entity_type == "PAN" for e in rot_resp.detected_entities)
    _assert_roi_blurred(image_service_fixture, rot_resp, "PAN")


def test_missing_face_model_sets_warning_and_manual_review(tmp_path):
    """Ensure missing YuNet model does not silently claim full protection."""
    from images.image_processing_service import ImageProcessingService

    svc = ImageProcessingService(data_dir=str(tmp_path))
    img_bytes = create_test_image(["Name: Test User", "PAN: ABCDE1234F"], format="PNG")
    resp = svc.scan_and_redact_image(
        image_bytes=img_bytes,
        original_filename="no_yunet.png",
        enterprise_id="ent-corp-01",
        privacy_mode="face_blur",
    )
    assert resp.requires_manual_review is True
    assert resp.model_status.get("face_detector") == "unavailable"
    assert resp.protection_status in {"model_warning", "partial_protection"}
    assert any("YuNet" in r for r in resp.review_reasons)
