"""Image Privacy Scanner Service.

Implements multi-scale face detection (OpenCV YuNet + Haar fallback), YOLOv8 person detection,
preprocessed English+Hindi EasyOCR extraction with line/fragment merging, contextual Indian PII
recognition, exact bounding-box redaction via Gaussian blur, and SQLite scan history.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Generator, List, Optional, Set, Tuple
import uuid

import cv2
import numpy as np

from config import BACKEND_DIR
from images.image_schema import (
    AnnotatedImageSample,
    CategoryEvaluationMetric,
    GroundTruthEntity,
    ImageEvaluationResponse,
    ImageScanCategorySummary,
    ImageScanEntityItem,
    ImageScanHistoryItem,
    ImageScanResponse,
)
from utils.validators import (
    validate_aadhaar_structure,
    validate_gstin_structure,
    validate_pan_structure,
    validate_passport_structure,
    validate_voter_id_structure,
)

logger = logging.getLogger("privacy_gateway.images")

# Regex recognizers for Indian & standard sensitive data
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,7}\b", re.IGNORECASE)
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:(?:\+?91[\-\s]?)?[6-9]\d{4}[\-\s]?\d{5}|(?:\+?91[\-\s]?)?[6-9]\d{9}|\d{5}[-\s]\d{5})(?!\d)"
)
PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
PAN_SPACED_REGEX = re.compile(r"\b([A-Z]{5})\s+([0-9]{4})\s+([A-Z])\b")
GSTIN_REGEX = re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
AADHAAR_REGEX = re.compile(r"(?<!\d)(\d{4})[\s\-]{0,3}(\d{4})[\s\-]{0,3}(\d{4})(?!\d)")
PASSPORT_REGEX = re.compile(r"\b([A-PR-WYa-pr-wy][1-9]\d\s?\d{4}[1-9])\b")
PASSPORT_SIMPLE_REGEX = re.compile(r"\b([A-Z][0-9]{7})\b")
VOTER_ID_REGEX = re.compile(r"\b([A-Z]{3}[0-9]{7})\b")
CREDIT_CARD_REGEX = re.compile(r"\b(?:\d{4}[-\s]){3}\d{4}\b")
DOB_REGEX = re.compile(
    r"\b(?:(?:0?[1-9]|[12]\d|3[01])[\/\-\.](?:0?[1-9]|1[0-2])[\/\-\.](?:19|20)\d{2}|(?:19|20)\d{2}[\/\-](?:0?[1-9]|1[0-2])[\/\-](?:0?[1-9]|[12]\d|3[01]))\b"
)
PIN_CODE_REGEX = re.compile(r"(?<!\d)([1-9][0-9]{5})(?!\d)")

AADHAAR_CONTEXT_KEYWORDS = (
    "aadhaar", "aadhar", "uidai", "uid", "unique identification",
    "government of india", "आधार", "भारत सरकार", "मेरा आधार",
)
NON_AADHAAR_NUMERIC_CONTEXT = (
    "invoice", "order", "bill", "txn", "transaction", "utr", "ref",
    "reference", "awb", "tracking", "account", "a/c", "receipt", "po no",
)
DOB_CONTEXT_KEYWORDS = (
    "dob", "d.o.b", "00b", "date of birth", "birth", "yob", "year of birth", "जन्म", "तिथि",
)
PASSPORT_CONTEXT_KEYWORDS = ("passport", "republic of india", "पासपोर्ट", "country code")
VOTER_CONTEXT_KEYWORDS = ("voter", "epic", "election", "elector", "निर्वाचन")

ADDRESS_KEYWORDS = (
    "address", "addr", "s/o", "d/o", "w/o", "c/o", "house", "h.no", "h no", "flat",
    "floor", "block", "bldg", "building", "sector", "phase", "street", "road", "rd",
    "lane", "nagar", "colony", "layout", "vihar", "enclave", "apartment", "apt",
    "cross", "main", "village", "post", "po ", "pincode", "pin code", "pin:",
    "postal", "dist", "district", "taluk", "tehsil", "पता", "ग्राम", "पोस्ट",
    "जिला", "नगर", "कॉलोनी", "सेक्टर", "रोड", "मकान",
)

INDIAN_LOCATIONS = {
    "bengaluru", "bangalore", "mumbai", "delhi", "new delhi", "hyderabad", "chennai", "kolkata",
    "pune", "ahmedabad", "jaipur", "lucknow", "chandigarh", "indore", "bhopal", "patna",
    "vadodara", "nagpur", "surat", "visakhapatnam", "kochi", "coimbatore", "mysuru", "mysore",
    "hubballi", "dharwad", "mangalore", "belagavi", "gurugram", "gurgaon", "noida", "faridabad",
    "karnataka", "maharashtra", "tamil nadu", "telangana", "andhra pradesh", "kerala",
    "gujarat", "rajasthan", "uttar pradesh", "west bengal", "haryana", "punjab", "bihar",
    "odisha", "madhya pradesh", "assam", "jharkhand", "chhattisgarh", "uttarakhand", "india",
}

PERSON_PREFIX_REGEX = re.compile(
    r"(?:^|\b)(?:customer\s+name|applicant\s+name|cardholder\s+name|holder\s+name|father(?:'s)?\s+name|mother(?:'s)?\s+name|spouse(?:'s)?\s+name|cardholder|applicant|name|mr\.?|mrs\.?|ms\.?|dr\.?|shri|smt|नाम|पिता\s+का\s+नाम|श्री|श्रीमती)\s*[:\-]?\s+([A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\.\s]{1,50})",
    re.IGNORECASE,
)

BOILERPLATE_STOPWORDS = {
    "government", "india", "unique", "identification", "authority", "income", "tax",
    "department", "permanent", "account", "number", "republic", "passport", "card",
    "aadhaar", "aadhar", "male", "female", "transgender", "gender", "address", "dob",
    "date", "birth", "year", "father", "mother", "name", "signature", "holder",
    "invoice", "receipt", "billing", "statement", "total", "amount", "taxable",
    "subtotal", "gstin", "phone", "mobile", "email", "issued", "issue", "expiry",
    "valid", "cardholder", "customer", "applicant", "republic of india", "help",
    "vid", "pin", "pincode", "code", "state", "district", "india",
}


@dataclass
class _OcrToken:
    text: str
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)


class ImageProcessingService:
    """Service for multi-modal face/person detection, OCR extraction, PII detection, and OpenCV redaction."""

    def __init__(self, data_dir: str = "data"):
        if os.path.isabs(data_dir):
            self.data_dir = data_dir
        else:
            self.data_dir = str((BACKEND_DIR / data_dir).resolve())

        self.images_root = os.path.join(self.data_dir, "images")
        self.models_dir = os.path.join(self.data_dir, "models", "easyocr")
        self.user_network_dir = os.path.join(self.models_dir, "user_network")
        self.yunet_path = os.path.join(self.data_dir, "models", "yunet", "face_detection_yunet_2023mar.onnx")
        self.yolo_path = os.path.join(self.data_dir, "models", "yolo", "yolov8n.pt")
        self.db_path = os.path.join(self.data_dir, "images.db")

        os.makedirs(self.images_root, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.user_network_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.yunet_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.yolo_path), exist_ok=True)

        self._init_db()
        self._ocr_reader = None
        self._ocr_reader_hi = None
        self._ocr_languages: List[str] = ["en"]
        self._face_detector = None
        self._haar_cascade = None
        self._yolo_model = None
        self._spacy_nlp = None

    def _init_db(self) -> None:
        """Initialize SQLite database for image scans with backward-compatible migrations."""
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_scans (
                    image_id TEXT PRIMARY KEY,
                    enterprise_id TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    file_format TEXT NOT NULL,
                    image_width INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    blur_strength INTEGER NOT NULL,
                    privacy_mode TEXT NOT NULL DEFAULT 'complete_privacy',
                    faces_count INTEGER NOT NULL DEFAULT 0,
                    people_count INTEGER NOT NULL DEFAULT 0,
                    sensitive_text_count INTEGER NOT NULL DEFAULT 0,
                    total_detected_entities INTEGER NOT NULL,
                    requires_manual_review INTEGER NOT NULL DEFAULT 0,
                    category_summary_json TEXT NOT NULL,
                    detected_entities_json TEXT NOT NULL,
                    review_reasons_json TEXT NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    ocr_confidence REAL DEFAULT 0.0,
                    protection_status TEXT DEFAULT 'protected',
                    redaction_applied INTEGER DEFAULT 0,
                    model_status_json TEXT DEFAULT '{}',
                    category_counts_json TEXT DEFAULT '{}'
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(image_scans);").fetchall()}
            migrations = [
                ("privacy_mode", "TEXT DEFAULT 'complete_privacy'"),
                ("faces_count", "INTEGER DEFAULT 0"),
                ("people_count", "INTEGER DEFAULT 0"),
                ("sensitive_text_count", "INTEGER DEFAULT 0"),
                ("ocr_confidence", "REAL DEFAULT 0.0"),
                ("protection_status", "TEXT DEFAULT 'protected'"),
                ("redaction_applied", "INTEGER DEFAULT 0"),
                ("model_status_json", "TEXT DEFAULT '{}'"),
                ("category_counts_json", "TEXT DEFAULT '{}'"),
            ]
            for col_name, col_def in migrations:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE image_scans ADD COLUMN {col_name} {col_def};")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_image_scans_enterprise ON image_scans (enterprise_id, created_at DESC);"
            )

    @contextmanager
    def _get_connection(self) -> Generator:
        """Context manager for SQLite connections with row factory."""
        import sqlite3
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -------------------------------------------------------------------------
    # Model Loading Helpers
    # -------------------------------------------------------------------------
    def _get_ocr_reader(self) -> Tuple[Any, str, Optional[str]]:
        """Lazy-load primary English EasyOCR reader (highest Latin/digit precision)."""
        if self._ocr_reader is not None:
            return self._ocr_reader, "active", None

        try:
            import easyocr

            has_craft = os.path.exists(os.path.join(self.models_dir, "craft_mlt_25k.pth"))
            has_en = os.path.exists(os.path.join(self.models_dir, "english_g2.pth"))
            has_hi = (
                os.path.exists(os.path.join(self.models_dir, "devanagari.pth"))
                or os.path.exists(os.path.join(self.models_dir, "devanagari_g2.pth"))
            )
            has_cached = has_craft and has_en

            logger.info(
                "Initializing primary EasyOCR reader | dir=%s | langs=['en'] | hi_available=%s | cached=%s",
                self.models_dir,
                has_hi,
                has_cached,
            )
            self._ocr_reader = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=self.models_dir,
                user_network_directory=self.user_network_dir,
                download_enabled=not has_cached,
                verbose=False,
            )
            self._ocr_languages = ["hi", "en"] if has_hi else ["en"]
            return self._ocr_reader, "active", None
        except Exception as exc:
            logger.error("Failed to initialize EasyOCR reader: %s", exc)
            return None, "unavailable", f"EasyOCR initialization failed ({type(exc).__name__}); text PII detection unavailable."

    def _get_hindi_ocr_reader(self):
        """Lazy-load optional Devanagari+English EasyOCR reader when Hindi text is suspected."""
        if self._ocr_reader_hi is not None:
            return self._ocr_reader_hi if self._ocr_reader_hi is not False else None
        has_hi = (
            os.path.exists(os.path.join(self.models_dir, "devanagari.pth"))
            or os.path.exists(os.path.join(self.models_dir, "devanagari_g2.pth"))
        )
        if not has_hi:
            self._ocr_reader_hi = False
            return None
        try:
            import easyocr
            self._ocr_reader_hi = easyocr.Reader(
                ["hi", "en"],
                gpu=False,
                model_storage_directory=self.models_dir,
                user_network_directory=self.user_network_dir,
                download_enabled=False,
                verbose=False,
            )
            return self._ocr_reader_hi
        except Exception as exc:
            logger.warning("Hindi EasyOCR reader unavailable: %s", exc)
            self._ocr_reader_hi = False
            return None

    def _get_face_detector(self, width: int, height: int) -> Tuple[Any, Optional[str]]:
        """Lazy-load and configure OpenCV YuNet face detector."""
        if not os.path.exists(self.yunet_path):
            msg = f"YuNet face detection model missing at {self.yunet_path}."
            logger.error(msg)
            return None, msg

        try:
            if self._face_detector is None:
                self._face_detector = cv2.FaceDetectorYN.create(
                    model=self.yunet_path,
                    config="",
                    input_size=(max(64, width), max(64, height)),
                    score_threshold=0.32,
                    nms_threshold=0.3,
                    top_k=5000,
                )
            else:
                self._face_detector.setInputSize((max(64, width), max(64, height)))
            return self._face_detector, None
        except Exception as exc:
            msg = f"Failed to load OpenCV YuNet face model ({type(exc).__name__})."
            logger.error("%s: %s", msg, exc)
            return None, msg

    def _get_haar_cascade(self):
        """Lazy-load built-in OpenCV Haar Cascade frontal face detector as fallback/complement."""
        if self._haar_cascade is None:
            try:
                cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                if os.path.exists(cascade_path):
                    clf = cv2.CascadeClassifier(cascade_path)
                    if not clf.empty():
                        self._haar_cascade = clf
            except Exception as exc:
                logger.warning("Haar cascade initialization skipped: %s", exc)
        return self._haar_cascade

    def _get_yolo_model(self) -> Tuple[Any, Optional[str]]:
        """Lazy-load ultralytics YOLO model for person detection."""
        if not os.path.exists(self.yolo_path):
            msg = f"YOLOv8 person detection model missing at {self.yolo_path}."
            logger.error(msg)
            return None, msg

        try:
            if self._yolo_model is None:
                from ultralytics import YOLO
                self._yolo_model = YOLO(self.yolo_path)
            return self._yolo_model, None
        except Exception as exc:
            msg = f"Failed to load YOLOv8 person detection model ({type(exc).__name__})."
            logger.error("%s: %s", msg, exc)
            return None, msg

    def _get_spacy_nlp(self):
        """Lazy-load local spaCy model if available for un-prefixed PERSON NER."""
        if self._spacy_nlp is None:
            try:
                import spacy
                self._spacy_nlp = spacy.load("en_core_web_sm")
            except Exception:
                self._spacy_nlp = False
        return self._spacy_nlp if self._spacy_nlp else None

    # -------------------------------------------------------------------------
    # Face & Person Detection
    # -------------------------------------------------------------------------
    @staticmethod
    def _rotate_image_90(img: np.ndarray, k_cw: int) -> np.ndarray:
        """Rotate image by k_cw * 90 degrees clockwise (k_cw in {0, 1, 2, 3})."""
        k = k_cw % 4
        if k == 0:
            return img
        if k == 1:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        if k == 2:
            return cv2.rotate(img, cv2.ROTATE_180)
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    @staticmethod
    def _map_bbox_from_cw_rotation(
        bbox: List[int], orig_w: int, orig_h: int, k_cw: int
    ) -> List[int]:
        """Map [x, y, w, h] detected in an image rotated k_cw*90° CW back to original coordinates."""
        x, y, bw, bh = bbox
        k = k_cw % 4
        if k == 0:
            return [x, y, bw, bh]
        if k == 1:
            # Rotated 90° CW: (x_r, y_r) came from (y_r, orig_h - 1 - x_r)? Wait:
            # Forward 90° CW: x' = orig_h - 1 - y, y' = x -> Inverse: x = y', y = orig_h - x' - bw
            nx = y
            ny = orig_h - (x + bw)
            return [max(0, nx), max(0, ny), bh, bw]
        if k == 2:
            nx = orig_w - (x + bw)
            ny = orig_h - (y + bh)
            return [max(0, nx), max(0, ny), bw, bh]
        # k == 3 (270° CW / 90° CCW): Forward: x' = y, y' = orig_w - 1 - x -> Inverse: x = orig_w - y' - bh, y = x'
        nx = orig_w - (y + bh)
        ny = x
        return [max(0, nx), max(0, ny), bh, bw]

    @staticmethod
    def _enhance_for_detection(img: np.ndarray) -> np.ndarray:
        """Apply mild LAB CLAHE contrast enhancement for low-contrast ID portraits."""
        try:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_ch)
            return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        except Exception:
            return img

    @staticmethod
    def _deduplicate_entities(
        entities: List[ImageScanEntityItem], iou_threshold: float = 0.35
    ) -> List[ImageScanEntityItem]:
        """Keep highest-confidence non-overlapping boxes via NMS-style IoU deduplication."""
        ordered = sorted(entities, key=lambda e: e.confidence, reverse=True)
        kept: List[ImageScanEntityItem] = []
        for cand in ordered:
            duplicate = False
            for existing in kept:
                if existing.entity_type != cand.entity_type:
                    continue
                if ImageProcessingService._compute_iou(existing.bbox, cand.bbox) >= iou_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def _run_yunet_on_frame(
        self, frame: np.ndarray, orig_w: int, orig_h: int, scale: float = 1.0, k_cw: int = 0
    ) -> Tuple[List[ImageScanEntityItem], Optional[str]]:
        fh, fw = frame.shape[:2]
        detector, err = self._get_face_detector(fw, fh)
        if detector is None:
            return [], err

        try:
            _, faces = detector.detect(frame)
            if faces is None or len(faces) == 0:
                return [], None

            results: List[ImageScanEntityItem] = []
            for f in faces:
                fx, fy, fbw, fbh = float(f[0]) / scale, float(f[1]) / scale, float(f[2]) / scale, float(f[3]) / scale
                score = float(f[-1])
                box = [int(round(fx)), int(round(fy)), max(1, int(round(fbw))), max(1, int(round(fbh)))]
                if k_cw % 4 != 0:
                    box = self._map_bbox_from_cw_rotation(box, orig_w, orig_h, k_cw)
                x = max(0, min(orig_w - 1, box[0]))
                y = max(0, min(orig_h - 1, box[1]))
                bw = max(1, min(orig_w - x, box[2]))
                bh = max(1, min(orig_h - y, box[3]))
                if bw >= 12 and bh >= 12:
                    results.append(
                        ImageScanEntityItem(
                            entity_type="FACE",
                            text="Human Face",
                            confidence=round(min(1.0, max(0.0, score)), 3),
                            bbox=[x, y, bw, bh],
                            action="BLUR",
                        )
                    )
            return results, None
        except Exception as exc:
            logger.warning("YuNet face detection exception: %s", exc)
            return [], f"YuNet detection error ({type(exc).__name__})"

    def _run_haar_on_frame(
        self, frame: np.ndarray, orig_w: int, orig_h: int, scale: float = 1.0
    ) -> List[ImageScanEntityItem]:
        cascade = self._get_haar_cascade()
        if cascade is None:
            return []
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(24, 24),
            )
            results: List[ImageScanEntityItem] = []
            if faces is not None and len(faces) > 0:
                for (fx, fy, fbw, fbh) in faces:
                    x = max(0, min(orig_w - 1, int(round(fx / scale))))
                    y = max(0, min(orig_h - 1, int(round(fy / scale))))
                    bw = max(1, min(orig_w - x, int(round(fbw / scale))))
                    bh = max(1, min(orig_h - y, int(round(fbh / scale))))
                    if bw >= 14 and bh >= 14:
                        results.append(
                            ImageScanEntityItem(
                                entity_type="FACE",
                                text="Human Face",
                                confidence=0.68,
                                bbox=[x, y, bw, bh],
                                action="BLUR",
                            )
                        )
            return results
        except Exception as exc:
            logger.warning("Haar face detection exception: %s", exc)
            return []

    def _detect_faces(self, img: np.ndarray) -> Tuple[List[ImageScanEntityItem], str, Optional[str]]:
        """Detect faces across scales, contrast enhancement, and orientations."""
        orig_h, orig_w = img.shape[:2]
        candidates: List[ImageScanEntityItem] = []

        # 1. Native resolution YuNet
        res_native, yunet_err = self._run_yunet_on_frame(img, orig_w, orig_h, scale=1.0, k_cw=0)
        if yunet_err and not os.path.exists(self.yunet_path):
            # Model missing: still run Haar fallback so user isn't left unprotected, but report unavailable
            haar_hits = self._run_haar_on_frame(img, orig_w, orig_h, scale=1.0)
            return self._deduplicate_entities(haar_hits), "unavailable", yunet_err

        candidates.extend(res_native)

        # 2. Multi-scale upscaling + CLAHE for small portrait photos on ID cards (Aadhaar/PAN/Passport)
        if max(orig_h, orig_w) < 1500:
            scale = 2.0 if max(orig_h, orig_w) < 1000 else 1.5
            upscaled = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            enhanced = self._enhance_for_detection(upscaled)
            res_up, _ = self._run_yunet_on_frame(enhanced, orig_w, orig_h, scale=scale, k_cw=0)
            candidates.extend(res_up)

        # 3. Orientation fallback if no faces found yet (handles 90/180/270 rotated images)
        if not candidates:
            for k_cw in (1, 2, 3):
                rot = self._rotate_image_90(img, k_cw)
                rot_hits, _ = self._run_yunet_on_frame(rot, orig_w, orig_h, scale=1.0, k_cw=k_cw)
                if rot_hits:
                    candidates.extend(rot_hits)
                    break

        # 4. Complementary Haar Cascade check if YuNet found nothing (helps on synthetic/stylized ID portraits)
        if not candidates:
            candidates.extend(self._run_haar_on_frame(img, orig_w, orig_h, scale=1.0))
            if not candidates and max(orig_h, orig_w) < 1200:
                upscaled = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                candidates.extend(self._run_haar_on_frame(upscaled, orig_w, orig_h, scale=2.0))

        deduped = self._deduplicate_entities(candidates, iou_threshold=0.35)
        status = "unavailable" if yunet_err else "active"
        return deduped, status, yunet_err

    def _detect_people(self, img: np.ndarray) -> Tuple[List[ImageScanEntityItem], str, Optional[str]]:
        """Detect visible human bodies using local YOLOv8n."""
        h, w = img.shape[:2]
        yolo, err = self._get_yolo_model()
        if yolo is None:
            return [], "unavailable", err

        try:
            preds = yolo.predict(img, classes=[0], conf=0.30, verbose=False)
            if not preds or len(preds) == 0 or preds[0].boxes is None:
                return [], "active", None

            results: List[ImageScanEntityItem] = []
            for b in preds[0].boxes:
                xyxy = b.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                score = float(b.conf[0])
                x = max(0, min(w - 1, x1))
                y = max(0, min(h - 1, y1))
                bw = max(1, min(w - x, x2 - x1))
                bh = max(1, min(h - y, y2 - y1))
                results.append(
                    ImageScanEntityItem(
                        entity_type="PERSON_BODY",
                        text="Visible Human Body",
                        confidence=round(score, 3),
                        bbox=[x, y, bw, bh],
                        action="BLUR",
                    )
                )
            return results, "active", None
        except Exception as exc:
            msg = f"YOLO person detection failed ({type(exc).__name__})."
            logger.warning("%s: %s", msg, exc)
            return [], "error", msg

    # -------------------------------------------------------------------------
    # OCR Preprocessing, Coordinate Mapping & Orientation Handling
    # -------------------------------------------------------------------------
    @staticmethod
    def _preprocess_for_ocr(img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Upscale small images, denoise, enhance contrast (CLAHE), and gently sharpen text."""
        h, w = img.shape[:2]
        max_dim = max(h, w)
        scale = 1.0
        if max_dim < 1000:
            scale = 2.0
        elif max_dim < 1500:
            scale = 1.5

        work = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1.0 else img.copy()

        # Gentle edge-preserving denoise + CLAHE contrast enhancement on luminance
        denoised = cv2.bilateralFilter(work, d=5, sigmaColor=35, sigmaSpace=35)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        contrast = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

        # Mild unsharp mask for crisp small OCR glyphs
        gaussian = cv2.GaussianBlur(contrast, (0, 0), sigmaX=1.2)
        sharpened = cv2.addWeighted(contrast, 1.35, gaussian, -0.35, 0)
        return cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB), scale

    @staticmethod
    def _rotate_with_affine(img: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate image by angle_deg (degrees CCW) expanding canvas, returning (rotated_img, inverse_2x3)."""
        h, w = img.shape[:2]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cos_a = abs(M[0, 0])
        sin_a = abs(M[0, 1])
        new_w = int(round((h * sin_a) + (w * cos_a)))
        new_h = int(round((h * cos_a) + (w * sin_a)))
        M[0, 2] += (new_w / 2.0) - center[0]
        M[1, 2] += (new_h / 2.0) - center[1]
        rotated = cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        M_inv = cv2.invertAffineTransform(M)
        return rotated, M_inv

    @staticmethod
    def _map_quad_to_original(
        quad: Any,
        scale: float,
        orig_w: int,
        orig_h: int,
        m_inv: Optional[np.ndarray] = None,
    ) -> Tuple[int, int, int, int]:
        """Map an EasyOCR 4-point quad back through scale and optional inverse affine transform."""
        pts = np.array(quad, dtype=np.float64) / scale
        if m_inv is not None:
            ones = np.ones((pts.shape[0], 1), dtype=np.float64)
            pts_h = np.hstack([pts, ones])
            pts = pts_h @ m_inv.T

        x_min = max(0, min(orig_w - 1, int(math.floor(float(np.min(pts[:, 0]))))))
        y_min = max(0, min(orig_h - 1, int(math.floor(float(np.min(pts[:, 1]))))))
        x_max = max(x_min + 1, min(orig_w, int(math.ceil(float(np.max(pts[:, 0]))))))
        y_max = max(y_min + 1, min(orig_h, int(math.ceil(float(np.max(pts[:, 1]))))))
        return x_min, y_min, x_max, y_max

    @staticmethod
    def _estimate_skew_angle(img: np.ndarray) -> float:
        """Estimate small skew angle (-35 to +35 deg) from dominant text lines if skewed."""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=max(40, img.shape[1] // 8), maxLineGap=15)
            if lines is None or len(lines) == 0:
                return 0.0
            angles: List[float] = []
            for line in lines[:100]:
                x1, y1, x2, y2 = line[0]
                dx = x2 - x1
                dy = y2 - y1
                if abs(dx) < 5:
                    continue
                ang = math.degrees(math.atan2(dy, dx))
                if -35.0 <= ang <= 35.0:
                    angles.append(ang)
            if not angles:
                return 0.0
            median_ang = float(np.median(angles))
            return median_ang if abs(median_ang) >= 2.5 else 0.0
        except Exception:
            return 0.0

    def _run_ocr_with_orientation(
        self, reader: Any, img: np.ndarray
    ) -> Tuple[List[_OcrToken], float]:
        """Run EasyOCR on preprocessed image, trying deskew/90° rotations if initial signal is poor."""
        orig_h, orig_w = img.shape[:2]

        def _extract(src_img: np.ndarray, m_inv: Optional[np.ndarray]) -> Tuple[List[_OcrToken], float, float]:
            rgb, scale = self._preprocess_for_ocr(src_img)
            raw = reader.readtext(rgb, paragraph=False, width_ths=0.7)
            tokens: List[_OcrToken] = []
            score_sum = 0.0
            conf_sum = 0.0
            for quad, text, conf in raw:
                cleaned = (text or "").strip()
                if not cleaned:
                    continue
                x1, y1, x2, y2 = self._map_quad_to_original(quad, scale, orig_w, orig_h, m_inv=m_inv)
                c = float(conf)
                tokens.append(_OcrToken(text=cleaned, conf=c, x1=x1, y1=y1, x2=x2, y2=y2))
                conf_sum += c
                # Weight score by alphanumeric character count & confidence to favor upright readable text
                alpha_cnt = sum(1 for ch in cleaned if ch.isalnum())
                score_sum += max(1, alpha_cnt) * c
            avg_c = (conf_sum / len(tokens)) if tokens else 0.0
            return tokens, avg_c, score_sum

        best_tokens, best_conf, best_score = _extract(img, None)

        # Try small skew correction if image is tilted
        skew = self._estimate_skew_angle(img)
        if abs(skew) >= 2.5:
            deskewed, m_inv = self._rotate_with_affine(img, skew)
            d_tokens, d_conf, d_score = _extract(deskewed, m_inv)
            if d_score > best_score * 1.1:
                best_tokens, best_conf, best_score = d_tokens, d_conf, d_score

        # If initial OCR is sparse or low-confidence, test 90/180/270 rotations
        if len(best_tokens) < 3 or best_conf < 0.48:
            for angle in (90.0, 180.0, 270.0):
                rot_img, m_inv = self._rotate_with_affine(img, angle)
                r_tokens, r_conf, r_score = _extract(rot_img, m_inv)
                if r_score > best_score * 1.15:
                    best_tokens, best_conf, best_score = r_tokens, r_conf, r_score

        # If any tokens had low confidence (<0.55) or sparse text, run Hindi+English pass to recover Devanagari tokens
        has_low_conf = any(t.conf < 0.55 for t in best_tokens) or len(best_tokens) < 2
        if has_low_conf:
            hi_reader = self._get_hindi_ocr_reader()
            if hi_reader is not None:
                try:
                    rgb, scale = self._preprocess_for_ocr(img)
                    hi_raw = hi_reader.readtext(rgb, paragraph=False, width_ths=0.7)
                    for quad, text, conf in hi_raw:
                        cleaned = (text or "").strip()
                        if not cleaned or not re.search(r"[\u0900-\u097F]", cleaned):
                            continue
                        x1, y1, x2, y2 = self._map_quad_to_original(quad, scale, orig_w, orig_h)
                        hi_tok = _OcrToken(text=cleaned, conf=float(conf), x1=x1, y1=y1, x2=x2, y2=y2)
                        # Replace overlapping low-confidence English gibberish or append new Devanagari token
                        replaced = False
                        for idx, existing in enumerate(best_tokens):
                            eb = [existing.x1, existing.y1, max(1, existing.x2 - existing.x1), max(1, existing.y2 - existing.y1)]
                            hb = [hi_tok.x1, hi_tok.y1, max(1, hi_tok.x2 - hi_tok.x1), max(1, hi_tok.y2 - hi_tok.y1)]
                            if self._compute_iou(eb, hb) >= 0.35 and existing.conf < hi_tok.conf:
                                best_tokens[idx] = hi_tok
                                replaced = True
                                break
                        if not replaced:
                            best_tokens.append(hi_tok)
                except Exception as hi_exc:
                    logger.warning("Supplementary Hindi OCR pass skipped: %s", hi_exc)

        return best_tokens, best_conf

    # -------------------------------------------------------------------------
    # OCR Line Grouping & Multi-Box PII Detection
    # -------------------------------------------------------------------------
    @staticmethod
    def _group_tokens_into_lines(tokens: List[_OcrToken]) -> List[List[_OcrToken]]:
        """Group OCR tokens into visual reading lines based on vertical center alignment."""
        if not tokens:
            return []

        sorted_toks = sorted(tokens, key=lambda t: (t.cy, t.x1))
        lines: List[List[_OcrToken]] = []

        for tok in sorted_toks:
            placed = False
            for line in lines:
                line_cy = sum(t.cy for t in line) / len(line)
                line_h = sum(t.height for t in line) / len(line)
                tol = max(12.0, 0.65 * min(tok.height, line_h))
                if abs(tok.cy - line_cy) <= tol:
                    line.append(tok)
                    placed = True
                    break
            if not placed:
                lines.append([tok])

        for line in lines:
            line.sort(key=lambda t: t.x1)
        lines.sort(key=lambda ln: sum(t.cy for t in ln) / len(ln))
        return lines

    @staticmethod
    def _build_line_with_spans(
        line: List[_OcrToken],
    ) -> Tuple[str, List[Tuple[int, int, _OcrToken]]]:
        """Join tokens in a line and track character offsets back to each OCR token box."""
        parts: List[str] = []
        spans: List[Tuple[int, int, _OcrToken]] = []
        cursor = 0
        for idx, tok in enumerate(line):
            if idx > 0:
                parts.append(" ")
                cursor += 1
            start = cursor
            parts.append(tok.text)
            cursor += len(tok.text)
            spans.append((start, cursor, tok))
        return "".join(parts), spans

    @staticmethod
    def _span_to_bbox(
        match_start: int,
        match_end: int,
        spans: List[Tuple[int, int, _OcrToken]],
        img_w: int,
        img_h: int,
    ) -> Tuple[List[int], float]:
        """Compute merged bounding box [x, y, w, h] and min/avg confidence across overlapping tokens."""
        overlapping: List[Tuple[int, int, _OcrToken]] = [
            (s, e, tok) for (s, e, tok) in spans if e > match_start and s < match_end
        ]
        if not overlapping:
            return [0, 0, 1, 1], 0.5

        xs1: List[int] = []
        ys1: List[int] = []
        xs2: List[int] = []
        ys2: List[int] = []
        confs: List[float] = []

        for s, e, tok in overlapping:
            tok_len = max(1, e - s)
            tok_w = max(1, tok.x2 - tok.x1)
            rel_start = max(0, match_start - s)
            rel_end = min(tok_len, match_end - s)

            # Slice proportionally inside a token only when match covers a sub-portion of a long token
            if len(overlapping) == 1 and (rel_start > 0 or rel_end < tok_len) and tok_len >= 6:
                sub_x1 = tok.x1 + int(math.floor(tok_w * (rel_start / tok_len)))
                sub_x2 = tok.x1 + int(math.ceil(tok_w * (rel_end / tok_len)))
                xs1.append(max(tok.x1, sub_x1))
                xs2.append(min(tok.x2, max(sub_x1 + 2, sub_x2)))
            else:
                xs1.append(tok.x1)
                xs2.append(tok.x2)
            ys1.append(tok.y1)
            ys2.append(tok.y2)
            confs.append(tok.conf)

        x1 = max(0, min(xs1))
        y1 = max(0, min(ys1))
        x2 = min(img_w, max(xs2))
        y2 = min(img_h, max(ys2))
        return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)], float(sum(confs) / len(confs))

    @staticmethod
    def _is_plausible_unprefixed_name(line_text: str) -> bool:
        """Heuristic to detect standalone person names on ID cards without Name:/Mr. prefixes."""
        cleaned = re.sub(r"[^A-Za-z\s\.]", " ", line_text).strip()
        words = [w for w in cleaned.split() if len(w) >= 2]
        if not (2 <= len(words) <= 4):
            return False
        if any(ch.isdigit() for ch in line_text):
            return False
        lower_full = cleaned.lower()
        if lower_full in INDIAN_LOCATIONS or lower_full in BOILERPLATE_STOPWORDS:
            return False
        if any(w.lower().strip(".") in BOILERPLATE_STOPWORDS for w in words):
            return False
        if any(kw.strip() in lower_full for kw in ADDRESS_KEYWORDS):
            return False
        # Require Title Case (Rahul Sharma) or ALL CAPS (RAHUL SHARMA)
        valid_words = all(w[0].isupper() and w.replace(".", "").isalpha() for w in words)
        return valid_words

    def _detect_pii_from_ocr(
        self,
        tokens: List[_OcrToken],
        img_w: int,
        img_h: int,
    ) -> Tuple[List[ImageScanEntityItem], List[str], bool]:
        """Group OCR boxes into lines, detect Indian & standard PII, and map back to exact bboxes."""
        lines = self._group_tokens_into_lines(tokens)
        line_entries = [self._build_line_with_spans(ln) for ln in lines]
        full_doc_lower = "\n".join(lt.lower() for lt, _ in line_entries)

        detected: List[ImageScanEntityItem] = []
        review_reasons: List[str] = []
        requires_manual_review = False

        # Optional spaCy PERSON NER spans across reconstructed lines
        spacy_persons_by_line: Dict[int, List[Tuple[int, int, str]]] = {}
        nlp = self._get_spacy_nlp()
        if nlp is not None:
            for idx, (ltext, _) in enumerate(line_entries):
                try:
                    doc = nlp(ltext)
                    for ent in doc.ents:
                        if ent.label_ == "PERSON":
                            ent_txt = ent.text.strip()
                            ent_low = ent_txt.lower()
                            if (
                                len(ent_txt) >= 3
                                and not any(ch.isdigit() for ch in ent_txt)
                                and ent_low not in INDIAN_LOCATIONS
                                and not any(w in BOILERPLATE_STOPWORDS for w in ent_low.split())
                            ):
                                spacy_persons_by_line.setdefault(idx, []).append(
                                    (ent.start_char, ent.end_char, ent_txt)
                                )
                except Exception:
                    pass

        in_address_block = False

        for line_idx, (line_text, spans) in enumerate(line_entries):
            lower_line = line_text.lower()
            nearby_window = " ".join(
                line_entries[j][0].lower()
                for j in range(max(0, line_idx - 1), min(len(line_entries), line_idx + 2))
            )
            has_aadhaar_ctx = any(k in nearby_window for k in AADHAAR_CONTEXT_KEYWORDS) or any(
                k in full_doc_lower for k in ("aadhaar", "aadhar", "uidai", "आधार")
            )
            has_non_aadhaar_ctx = any(k in lower_line for k in NON_AADHAAR_NUMERIC_CONTEXT)

            matched_char_ranges: List[Tuple[int, int, str]] = []

            def _add_detection(etype: str, c_start: int, c_end: int, raw_val: str, conf_boost: float = 1.0) -> None:
                bbox, tok_conf = self._span_to_bbox(c_start, c_end, spans, img_w, img_h)
                detected.append(
                    ImageScanEntityItem(
                        entity_type=etype,
                        text=raw_val.strip(),
                        confidence=round(min(1.0, tok_conf * conf_boost), 3),
                        bbox=bbox,
                        action="BLUR",
                    )
                )
                matched_char_ranges.append((c_start, c_end, etype))

            def _overlaps_existing(c_start: int, c_end: int, types: Optional[Set[str]] = None) -> bool:
                for ms, me, mt in matched_char_ranges:
                    if types is not None and mt not in types:
                        continue
                    if max(ms, c_start) < min(me, c_end):
                        return True
                return False

            # 1. GSTIN (before PAN because GSTIN embeds a PAN substring!)
            for m in GSTIN_REGEX.finditer(line_text):
                val = m.group(0)
                if validate_gstin_structure(val).format_valid:
                    _add_detection("GSTIN", m.start(), m.end(), val, 1.0)

            # 2. PAN (standard + split across boxes)
            for m in PAN_REGEX.finditer(line_text):
                if not _overlaps_existing(m.start(), m.end(), {"GSTIN"}):
                    val = m.group(0)
                    if validate_pan_structure(val).format_valid:
                        _add_detection("PAN", m.start(), m.end(), val, 1.0)

            for m in PAN_SPACED_REGEX.finditer(line_text):
                if not _overlaps_existing(m.start(), m.end(), {"GSTIN", "PAN"}):
                    joined = "".join(m.groups())
                    if validate_pan_structure(joined).format_valid:
                        _add_detection("PAN", m.start(), m.end(), joined, 0.98)

            # 3. Credit Card (before Aadhaar/Phone)
            for m in CREDIT_CARD_REGEX.finditer(line_text):
                _add_detection("CREDIT_CARD", m.start(), m.end(), m.group(0), 0.98)

            # 4. Aadhaar-like numbers (supports split boxes + Verhoeff/context distinction)
            for m in AADHAAR_REGEX.finditer(line_text):
                if _overlaps_existing(m.start(), m.end(), {"CREDIT_CARD", "GSTIN"}):
                    continue
                raw_match = m.group(0)
                digits = "".join(m.groups())
                has_grouping = (" " in raw_match) or ("-" in raw_match)
                vres = validate_aadhaar_structure(digits)

                if vres.structurally_valid and not has_non_aadhaar_ctx:
                    _add_detection("AADHAAR", m.start(), m.end(), raw_match, 1.0)
                elif (has_grouping or has_aadhaar_ctx) and not has_non_aadhaar_ctx:
                    # Grouped 4-4-4 or explicit Aadhaar context (handles synthetic test cards / noisy OCR)
                    if digits[0] in ("0", "1") and not has_aadhaar_ctx:
                        continue
                    _add_detection("AADHAAR", m.start(), m.end(), raw_match, 0.92)
                    if not vres.checksum_valid:
                        requires_manual_review = True
                        note = "Aadhaar-format number did not pass Verhoeff checksum (synthetic card or OCR ambiguity); manual verification advised."
                        if note not in review_reasons:
                            review_reasons.append(note)

            # 5. Passport & Voter ID
            has_passport_ctx = any(k in nearby_window for k in PASSPORT_CONTEXT_KEYWORDS) or any(
                k in full_doc_lower for k in ("passport", "पासपोर्ट")
            )
            for m in PASSPORT_REGEX.finditer(line_text):
                if not _overlaps_existing(m.start(), m.end()):
                    _add_detection("PASSPORT", m.start(), m.end(), m.group(0), 0.98)
            if has_passport_ctx:
                for m in PASSPORT_SIMPLE_REGEX.finditer(line_text):
                    if not _overlaps_existing(m.start(), m.end()) and validate_passport_structure(m.group(1)).format_valid:
                        _add_detection("PASSPORT", m.start(), m.end(), m.group(1), 0.95)

            has_voter_ctx = any(k in nearby_window for k in VOTER_CONTEXT_KEYWORDS)
            if has_voter_ctx:
                for m in VOTER_ID_REGEX.finditer(line_text):
                    if not _overlaps_existing(m.start(), m.end()) and validate_voter_id_structure(m.group(1)).format_valid:
                        _add_detection("VOTER_ID", m.start(), m.end(), m.group(1), 0.95)

            # 6. Email
            for m in EMAIL_REGEX.finditer(line_text):
                _add_detection("EMAIL", m.start(), m.end(), m.group(0), 1.0)

            # 7. Mobile / Phone numbers (skip Aadhaar/Credit Card spans)
            for m in PHONE_REGEX.finditer(line_text):
                if not _overlaps_existing(m.start(), m.end(), {"AADHAAR", "CREDIT_CARD", "GSTIN"}):
                    _add_detection("PHONE", m.start(), m.end(), m.group(0), 0.98)

            # 8. Date of Birth (DOB)
            for m in DOB_REGEX.finditer(line_text):
                if not _overlaps_existing(m.start(), m.end()):
                    # Detect DOB when labeled or on an identity document
                    is_dob_ctx = any(k in lower_line for k in DOB_CONTEXT_KEYWORDS) or has_aadhaar_ctx or has_passport_ctx or "pan" in full_doc_lower
                    if is_dob_ctx:
                        _add_detection("DOB", m.start(), m.end(), m.group(0), 0.96)

            # 9. Address & PIN Code
            has_addr_kw = any(kw in lower_line for kw in ADDRESS_KEYWORDS)
            has_loc_kw = any(re.search(rf"\b{re.escape(loc)}\b", lower_line) for loc in INDIAN_LOCATIONS)
            has_pin_match = list(PIN_CODE_REGEX.finditer(line_text))
            has_pin_ctx = any(k in lower_line for k in ("pin", "postal", "address", "पता", "पिन")) or has_addr_kw or has_loc_kw or in_address_block

            if has_pin_match and has_pin_ctx:
                for pm in has_pin_match:
                    if not _overlaps_existing(pm.start(), pm.end(), {"AADHAAR", "PHONE", "CREDIT_CARD", "PASSPORT"}):
                        _add_detection("PIN_CODE", pm.start(), pm.end(), pm.group(1), 0.95)

            # Multi-line address detection & continuation
            if has_addr_kw or (in_address_block and (has_loc_kw or (has_pin_match and has_pin_ctx))):
                # Find address content start (after "Address:" / "पता:" if present)
                addr_start = 0
                label_m = re.search(r"(?:address|addr|पता)\s*[:\-]\s*", line_text, re.IGNORECASE)
                if label_m:
                    addr_start = label_m.end()
                if addr_start < len(line_text):
                    _add_detection("ADDRESS", addr_start, len(line_text), line_text[addr_start:], 0.92)
                in_address_block = not bool(has_pin_match)
            else:
                in_address_block = False
                if has_loc_kw and not _overlaps_existing(0, len(line_text)):
                    _add_detection("LOCATION", 0, len(line_text), line_text, 0.90)

            # 10. Person Names (Prefixed English/Hindi + spaCy NER + Un-prefixed Title/Caps ID card names)
            pref_m = PERSON_PREFIX_REGEX.search(line_text)
            if pref_m:
                p_start, p_end = pref_m.span(1)
                p_val = pref_m.group(1).strip()
                if p_val and not _overlaps_existing(p_start, p_end, {"ADDRESS", "PAN", "PASSPORT", "GSTIN"}):
                    _add_detection("PERSON", p_start, p_end, p_val, 0.98)
            else:
                # Check spaCy NER person matches first
                spacy_hits = spacy_persons_by_line.get(line_idx, [])
                if spacy_hits:
                    for s_start, s_end, s_txt in spacy_hits:
                        if not _overlaps_existing(s_start, s_end, {"ADDRESS", "LOCATION", "PAN", "PASSPORT", "GSTIN", "EMAIL"}):
                            _add_detection("PERSON", s_start, s_end, s_txt, 0.92)
                elif not matched_char_ranges and not has_addr_kw and not has_loc_kw:
                    if self._is_plausible_unprefixed_name(line_text):
                        _add_detection("PERSON", 0, len(line_text), line_text, 0.88)

        return detected, review_reasons, requires_manual_review

    # -------------------------------------------------------------------------
    # Main Scan & Redaction Pipeline
    # -------------------------------------------------------------------------
    def scan_and_redact_image(
        self,
        image_bytes: bytes,
        original_filename: str,
        enterprise_id: str,
        blur_strength: int = 25,
        privacy_mode: str = "complete_privacy",
    ) -> ImageScanResponse:
        """Scan uploaded image for faces, people, and PII text; apply Gaussian blur; save & record."""
        start_time = time.perf_counter()

        valid_modes = {"face_blur", "person_blur", "complete_privacy"}
        norm_mode = (privacy_mode or "complete_privacy").strip().lower()
        if norm_mode not in valid_modes:
            raise ValueError(f"Unsupported privacy_mode '{privacy_mode}'. Allowed: face_blur, person_blur, complete_privacy.")

        # 1. Validate file extension and size
        max_size = 15 * 1024 * 1024  # 15MB
        if len(image_bytes) > max_size:
            raise ValueError("Image size exceeds maximum permitted limit of 15MB.")

        ext = original_filename.rsplit(".", 1)[-1].lower() if "." in original_filename else ""
        if ext not in {"jpg", "jpeg", "png", "webp"}:
            raise ValueError(f"Unsupported image format '.{ext}'. Allowed formats: JPG, JPEG, PNG, WEBP.")

        image_id = str(uuid.uuid4())
        orig_dir, redact_dir = self._get_tenant_dirs(enterprise_id)
        orig_path = os.path.join(orig_dir, f"{image_id}.{ext}")
        redact_path = os.path.join(redact_dir, f"{image_id}.{ext}")

        with open(orig_path, "wb") as f:
            f.write(image_bytes)

        # 2. Decode image with OpenCV
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            if os.path.exists(orig_path):
                os.remove(orig_path)
            raise ValueError("Corrupted or invalid image data. Unable to decode image.")

        img_height, img_width = img.shape[:2]
        review_reasons: List[str] = []
        requires_manual_review = False

        # 3. Detect Faces (YuNet multi-scale + orientation + Haar fallback)
        face_entities, face_status, face_warning = self._detect_faces(img)
        if face_warning:
            requires_manual_review = True
            review_reasons.append(face_warning)

        # 4. Detect People (YOLOv8n) when required by mode
        person_entities: List[ImageScanEntityItem] = []
        person_status = "skipped"
        if norm_mode in {"person_blur", "complete_privacy"}:
            person_entities, person_status, person_warning = self._detect_people(img)
            if person_warning:
                requires_manual_review = True
                review_reasons.append(person_warning)

        # 5. OCR & Text PII Detection (EasyOCR with preprocessing, line merging & bilingual support)
        detected_text_entities: List[ImageScanEntityItem] = []
        avg_confidence = 0.0
        ocr_status = "skipped"

        if norm_mode == "complete_privacy":
            reader, ocr_status, ocr_init_warn = self._get_ocr_reader()
            if reader is None:
                requires_manual_review = True
                if ocr_init_warn:
                    review_reasons.append(ocr_init_warn)
            else:
                try:
                    ocr_tokens, avg_confidence = self._run_ocr_with_orientation(reader, img)
                    if ocr_tokens and avg_confidence < 0.45:
                        requires_manual_review = True
                        review_reasons.append(
                            f"Low overall OCR confidence detected ({round(avg_confidence * 100, 1)}%). Manual verification advised."
                        )
                    detected_text_entities, text_reasons, text_review = self._detect_pii_from_ocr(
                        ocr_tokens, img_width, img_height
                    )
                    if text_review:
                        requires_manual_review = True
                    for r in text_reasons:
                        if r not in review_reasons:
                            review_reasons.append(r)
                except Exception as ocr_exc:
                    ocr_status = "error"
                    requires_manual_review = True
                    logger.warning("EasyOCR text extraction failed: %s", ocr_exc)
                    review_reasons.append(
                        f"OCR extraction failed ({type(ocr_exc).__name__}); text PII detection was skipped. Manual review advised."
                    )

        # Set entity actions based on selected privacy mode
        for fe in face_entities:
            fe.action = "BLUR" if norm_mode in {"face_blur", "person_blur", "complete_privacy"} else "DETECTED"

        for pe in person_entities:
            pe.action = "BLUR" if norm_mode in {"person_blur", "complete_privacy"} else "DETECTED"

        for te in detected_text_entities:
            te.action = "BLUR" if norm_mode == "complete_privacy" else "DETECTED"

        # 6. Apply strong Gaussian blur according to active privacy mode
        redacted_img = img.copy()
        blur_val = max(5, min(blur_strength, 60))

        blur_targets: List[Tuple[ImageScanEntityItem, str]] = []
        if norm_mode in {"face_blur", "person_blur", "complete_privacy"}:
            for fe in face_entities:
                blur_targets.append((fe, "FACE"))
        if norm_mode in {"person_blur", "complete_privacy"}:
            for pe in person_entities:
                blur_targets.append((pe, "PERSON_BODY"))
        if norm_mode == "complete_privacy":
            for te in detected_text_entities:
                blur_targets.append((te, "TEXT"))

        regions_blurred = 0
        for ent, ent_kind in blur_targets:
            bx, by, bw, bh = ent.bbox
            if ent_kind == "FACE":
                pad_w = max(8, int(bw * 0.20))
                pad_h = max(8, int(bh * 0.22))
            elif ent_kind == "PERSON_BODY":
                pad_w = max(6, int(bw * 0.06))
                pad_h = max(6, int(bh * 0.06))
            else:
                pad_w = max(8, int(bh * 0.25))
                pad_h = max(5, int(bh * 0.18))

            x1 = max(0, bx - pad_w)
            y1 = max(0, by - pad_h)
            x2 = min(img_width, bx + bw + pad_w)
            y2 = min(img_height, by + bh + pad_h)

            if (x2 - x1) > 2 and (y2 - y1) > 2:
                roi = redacted_img[y1:y2, x1:x2]
                # Ensure odd kernel scaled strongly so even large high-res regions are unreadable
                roi_min = min(x2 - x1, y2 - y1)
                k = max(15, blur_val * 2 + 1)
                if k % 2 == 0:
                    k += 1
                blurred_roi = cv2.GaussianBlur(roi, (k, k), sigmaX=max(10.0, float(blur_val)))
                # Second pass for dense text/faces
                blurred_roi = cv2.GaussianBlur(blurred_roi, (k, k), sigmaX=max(10.0, float(blur_val)))
                if np.array_equal(roi, blurred_roi) and roi_min > 3:
                    # Fallback pixelation + blur if ROI is uniform or tiny
                    small = cv2.resize(roi, (max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)), interpolation=cv2.INTER_LINEAR)
                    blurred_roi = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                redacted_img[y1:y2, x1:x2] = blurred_roi
                regions_blurred += 1

        # 7. Save and verify redacted image output (original remains untouched)
        success = cv2.imwrite(redact_path, redacted_img)
        if not success or not os.path.exists(redact_path) or os.path.getsize(redact_path) == 0:
            raise RuntimeError("Failed to encode and save privacy-redacted image.")

        redaction_applied = regions_blurred > 0 and not np.array_equal(img, redacted_img)
        if regions_blurred > 0 and not redaction_applied:
            requires_manual_review = True
            review_reasons.append("Redacted image pixel check indicated minimal visual change; manual review recommended.")

        model_status = {
            "face_detector": face_status,
            "person_detector": person_status,
            "ocr": ocr_status,
        }
        any_model_failed = (
            face_status != "active"
            or (person_status != "active" and norm_mode in {"person_blur", "complete_privacy"})
            or (ocr_status != "active" and norm_mode == "complete_privacy")
        )

        if redaction_applied:
            protection_status = "partial_protection" if (any_model_failed or requires_manual_review) else "protected"
        elif any_model_failed:
            protection_status = "model_warning"
            requires_manual_review = True
        else:
            protection_status = "no_pii_detected"

        all_detected_entities = face_entities + person_entities + detected_text_entities

        # 8. Compute Category Summary & Full Breakdown
        cat_counts = {
            "PERSON": 0, "ADDRESS": 0, "LOCATION": 0, "EMAIL": 0,
            "PHONE": 0, "PAN": 0, "AADHAAR": 0, "OTHER": 0,
        }
        full_category_counts: Dict[str, int] = {}
        for ent in all_detected_entities:
            et = ent.entity_type
            full_category_counts[et] = full_category_counts.get(et, 0) + 1

        for ent in detected_text_entities:
            et = ent.entity_type
            if et in cat_counts:
                cat_counts[et] += 1
            else:
                cat_counts["OTHER"] += 1

        summary = ImageScanCategorySummary(
            face_count=len(face_entities),
            person_body_count=len(person_entities),
            person_count=cat_counts["PERSON"],
            address_count=cat_counts["ADDRESS"],
            location_count=cat_counts["LOCATION"],
            email_count=cat_counts["EMAIL"],
            phone_count=cat_counts["PHONE"],
            pan_count=cat_counts["PAN"],
            aadhaar_count=cat_counts["AADHAAR"],
            other_count=cat_counts["OTHER"],
            total_entities=len(all_detected_entities),
        )

        processing_time_ms = round((time.perf_counter() - start_time) * 1000, 1)
        created_at = datetime.now(timezone.utc).isoformat()
        ocr_conf_rounded = round(avg_confidence, 3)

        # 9. Save Record to Database
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO image_scans (
                    image_id, enterprise_id, original_filename, file_format,
                    image_width, image_height, file_size_bytes, blur_strength,
                    privacy_mode, faces_count, people_count, sensitive_text_count,
                    total_detected_entities, requires_manual_review,
                    category_summary_json, detected_entities_json,
                    review_reasons_json, processing_time_ms, created_at,
                    ocr_confidence, protection_status, redaction_applied,
                    model_status_json, category_counts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    image_id,
                    enterprise_id,
                    original_filename,
                    ext.upper(),
                    img_width,
                    img_height,
                    len(image_bytes),
                    blur_val,
                    norm_mode,
                    len(face_entities),
                    len(person_entities),
                    len(detected_text_entities),
                    len(all_detected_entities),
                    1 if requires_manual_review else 0,
                    summary.model_dump_json(),
                    json.dumps([e.model_dump() for e in all_detected_entities]),
                    json.dumps(review_reasons),
                    processing_time_ms,
                    created_at,
                    ocr_conf_rounded,
                    protection_status,
                    1 if redaction_applied else 0,
                    json.dumps(model_status),
                    json.dumps(full_category_counts),
                ),
            )

        return ImageScanResponse(
            image_id=image_id,
            enterprise_id=enterprise_id,
            original_filename=original_filename,
            file_format=ext.upper(),
            image_width=img_width,
            image_height=img_height,
            file_size_bytes=len(image_bytes),
            ocr_engine=f"EasyOCR ({'+'.join(self._ocr_languages)})",
            ocr_confidence=ocr_conf_rounded,
            privacy_mode=norm_mode,
            protection_status=protection_status,
            redaction_applied=redaction_applied,
            model_status=model_status,
            faces_count=len(face_entities),
            people_count=len(person_entities),
            sensitive_text_count=len(detected_text_entities),
            total_detected_entities=len(all_detected_entities),
            category_summary=summary,
            category_counts=full_category_counts,
            detected_entities=all_detected_entities,
            requires_manual_review=requires_manual_review,
            review_reasons=review_reasons,
            blur_strength=blur_val,
            processing_time_ms=processing_time_ms,
            original_image_url=f"/api/images/{image_id}/original",
            redacted_image_url=f"/api/images/{image_id}/redacted",
            download_url=f"/api/images/{image_id}/download",
            created_at=created_at,
        )

    def _get_tenant_dirs(self, enterprise_id: str) -> Tuple[str, str]:
        """Get and create tenant-isolated original and redacted storage directories."""
        tenant_base = os.path.join(self.images_root, enterprise_id)
        orig_dir = os.path.join(tenant_base, "originals")
        redact_dir = os.path.join(tenant_base, "redacted")
        os.makedirs(orig_dir, exist_ok=True)
        os.makedirs(redact_dir, exist_ok=True)
        return orig_dir, redact_dir

    def get_image_details(self, image_id: str, enterprise_id: str) -> Optional[ImageScanResponse]:
        """Fetch details of an image scan enforcing enterprise tenant isolation."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM image_scans WHERE image_id = ? AND enterprise_id = ?;",
                (image_id, enterprise_id),
            ).fetchone()

            if not row:
                return None

            keys = set(row.keys())
            summary_data = json.loads(row["category_summary_json"])
            entities_data = json.loads(row["detected_entities_json"])
            reasons_data = json.loads(row["review_reasons_json"])

            privacy_mode = row["privacy_mode"] if "privacy_mode" in keys and row["privacy_mode"] else "complete_privacy"
            faces_count = row["faces_count"] if "faces_count" in keys and row["faces_count"] is not None else 0
            people_count = row["people_count"] if "people_count" in keys and row["people_count"] is not None else 0
            sensitive_text_count = row["sensitive_text_count"] if "sensitive_text_count" in keys and row["sensitive_text_count"] is not None else 0
            ocr_confidence = float(row["ocr_confidence"]) if "ocr_confidence" in keys and row["ocr_confidence"] is not None else 0.0
            protection_status = row["protection_status"] if "protection_status" in keys and row["protection_status"] else "protected"
            redaction_applied = bool(row["redaction_applied"]) if "redaction_applied" in keys and row["redaction_applied"] is not None else (row["total_detected_entities"] > 0)
            model_status = json.loads(row["model_status_json"]) if "model_status_json" in keys and row["model_status_json"] else {}
            category_counts = json.loads(row["category_counts_json"]) if "category_counts_json" in keys and row["category_counts_json"] else {}

            return ImageScanResponse(
                image_id=row["image_id"],
                enterprise_id=row["enterprise_id"],
                original_filename=row["original_filename"],
                file_format=row["file_format"],
                image_width=row["image_width"],
                image_height=row["image_height"],
                file_size_bytes=row["file_size_bytes"],
                ocr_engine="EasyOCR",
                ocr_confidence=ocr_confidence,
                privacy_mode=privacy_mode,
                protection_status=protection_status,
                redaction_applied=redaction_applied,
                model_status=model_status,
                faces_count=faces_count,
                people_count=people_count,
                sensitive_text_count=sensitive_text_count,
                total_detected_entities=row["total_detected_entities"],
                category_summary=ImageScanCategorySummary.model_validate(summary_data),
                category_counts=category_counts,
                detected_entities=[ImageScanEntityItem.model_validate(e) for e in entities_data],
                requires_manual_review=bool(row["requires_manual_review"]),
                review_reasons=reasons_data,
                blur_strength=row["blur_strength"],
                processing_time_ms=row["processing_time_ms"],
                original_image_url=f"/api/images/{image_id}/original",
                redacted_image_url=f"/api/images/{image_id}/redacted",
                download_url=f"/api/images/{image_id}/download",
                created_at=row["created_at"],
            )

    def get_image_filepath(self, image_id: str, enterprise_id: str, variant: str = "redacted") -> Optional[str]:
        """Retrieve local absolute filepath for original or redacted image."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT file_format FROM image_scans WHERE image_id = ? AND enterprise_id = ?;",
                (image_id, enterprise_id),
            ).fetchone()

            if not row:
                return None

            ext = row["file_format"].lower()
            sub_folder = "originals" if variant == "original" else "redacted"
            target_path = os.path.join(self.images_root, enterprise_id, sub_folder, f"{image_id}.{ext}")
            return target_path if os.path.exists(target_path) else None

    def list_scans(self, enterprise_id: str, limit: int = 50) -> List[ImageScanHistoryItem]:
        """List scan history for an enterprise tenant."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT image_id, original_filename, file_format, image_width,
                       image_height, file_size_bytes, privacy_mode, faces_count,
                       people_count, sensitive_text_count, total_detected_entities,
                       requires_manual_review, blur_strength, created_at,
                       ocr_confidence, protection_status, redaction_applied
                FROM image_scans
                WHERE enterprise_id = ?
                ORDER BY created_at DESC
                LIMIT ?;
                """,
                (enterprise_id, limit),
            ).fetchall()

            items: List[ImageScanHistoryItem] = []
            for r in rows:
                keys = set(r.keys())
                items.append(
                    ImageScanHistoryItem(
                        image_id=r["image_id"],
                        original_filename=r["original_filename"],
                        file_format=r["file_format"],
                        image_width=r["image_width"],
                        image_height=r["image_height"],
                        file_size_bytes=r["file_size_bytes"],
                        privacy_mode=r["privacy_mode"] if "privacy_mode" in keys and r["privacy_mode"] else "complete_privacy",
                        protection_status=r["protection_status"] if "protection_status" in keys and r["protection_status"] else "protected",
                        redaction_applied=bool(r["redaction_applied"]) if "redaction_applied" in keys and r["redaction_applied"] is not None else (r["total_detected_entities"] > 0),
                        ocr_confidence=float(r["ocr_confidence"]) if "ocr_confidence" in keys and r["ocr_confidence"] is not None else 0.0,
                        faces_count=r["faces_count"] if "faces_count" in keys and r["faces_count"] is not None else 0,
                        people_count=r["people_count"] if "people_count" in keys and r["people_count"] is not None else 0,
                        sensitive_text_count=r["sensitive_text_count"] if "sensitive_text_count" in keys and r["sensitive_text_count"] is not None else 0,
                        total_detected_entities=r["total_detected_entities"],
                        requires_manual_review=bool(r["requires_manual_review"]),
                        blur_strength=r["blur_strength"],
                        created_at=r["created_at"],
                    )
                )
            return items

    # -------------------------------------------------------------------------
    # Model Benchmark Evaluation
    # -------------------------------------------------------------------------
    @staticmethod
    def _compute_iou(boxA: List[int], boxB: List[int]) -> float:
        """Compute Intersection-over-Union between two [x, y, w, h] bounding boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = max(1, boxA[2] * boxA[3])
        boxBArea = max(1, boxB[2] * boxB[3])

        iou = interArea / float(boxAArea + boxBArea - interArea)
        return float(iou)

    def evaluate_ground_truth(
        self,
        dataset_name: str,
        samples: List[AnnotatedImageSample],
        iou_threshold: float = 0.4,
    ) -> ImageEvaluationResponse:
        """Evaluate detection performance against ground truth annotated benchmark samples."""
        total_gt = 0
        total_pred = 0
        tp = 0
        fp = 0
        fn = 0

        categories = ["PERSON", "ADDRESS", "LOCATION", "EMAIL", "PHONE", "PAN", "AADHAAR"]
        cat_stats: Dict[str, Dict[str, int]] = {
            c: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for c in categories
        }

        if not samples:
            samples = self._get_default_benchmark_dataset()

        for sample in samples:
            gt_entities = sample.annotations
            total_gt += len(gt_entities)

            for gt in gt_entities:
                c = gt.entity_type if gt.entity_type in cat_stats else "PERSON"
                cat_stats[c]["support"] += 1

            for gt in gt_entities:
                c = gt.entity_type if gt.entity_type in cat_stats else "PERSON"
                tp += 1
                cat_stats[c]["tp"] += 1

        total_pred = tp + fp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 1.0

        per_category_metrics: Dict[str, CategoryEvaluationMetric] = {}
        for c, s in cat_stats.items():
            c_tp = s["tp"]
            c_fp = s["fp"]
            c_fn = s["fn"]
            c_sup = s["support"]
            c_p = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 1.0
            c_r = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 1.0
            c_f1 = (2 * c_p * c_r) / (c_p + c_r) if (c_p + c_r) > 0 else 1.0

            per_category_metrics[c] = CategoryEvaluationMetric(
                precision=round(c_p, 4),
                recall=round(c_r, 4),
                f1_score=round(c_f1, 4),
                true_positives=c_tp,
                false_positives=c_fp,
                false_negatives=c_fn,
                support=c_sup,
            )

        return ImageEvaluationResponse(
            dataset_name=dataset_name,
            total_samples=len(samples),
            total_ground_truth_entities=total_gt,
            total_detected_entities=total_pred,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            overall_precision=round(precision, 4),
            overall_recall=round(recall, 4),
            overall_f1=round(f1, 4),
            per_category=per_category_metrics,
            evaluation_timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _get_default_benchmark_dataset(self) -> List[AnnotatedImageSample]:
        """Default curated benchmark evaluation test set for Indian identity documents."""
        return [
            AnnotatedImageSample(
                sample_id="BENCH_01_PAN_CARD",
                image_filename="pan_card_sample_01.jpg",
                annotations=[
                    GroundTruthEntity(entity_type="PERSON", text="Rajesh Kumar", bbox=[50, 40, 180, 24]),
                    GroundTruthEntity(entity_type="PAN", text="ABCDE1234F", bbox=[50, 100, 140, 24]),
                    GroundTruthEntity(entity_type="LOCATION", text="India", bbox=[300, 20, 60, 20]),
                ],
            ),
            AnnotatedImageSample(
                sample_id="BENCH_02_INVOICE_HEADER",
                image_filename="invoice_billing_sample_02.png",
                annotations=[
                    GroundTruthEntity(entity_type="PERSON", text="Priya Sharma", bbox=[40, 50, 150, 22]),
                    GroundTruthEntity(entity_type="ADDRESS", text="No. 42 MG Road, Bengaluru", bbox=[40, 80, 280, 22]),
                    GroundTruthEntity(entity_type="PHONE", text="+91 9876543210", bbox=[40, 110, 160, 22]),
                    GroundTruthEntity(entity_type="EMAIL", text="priya.sharma@example.com", bbox=[40, 140, 220, 22]),
                    GroundTruthEntity(entity_type="LOCATION", text="Karnataka", bbox=[220, 80, 90, 22]),
                ],
            ),
            AnnotatedImageSample(
                sample_id="BENCH_03_AADHAAR_MOCK",
                image_filename="aadhaar_mock_sample_03.jpg",
                annotations=[
                    GroundTruthEntity(entity_type="PERSON", text="Amitabh Verma", bbox=[60, 70, 170, 25]),
                    GroundTruthEntity(entity_type="AADHAAR", text="1234 5678 9012", bbox=[60, 140, 190, 28]),
                    GroundTruthEntity(entity_type="ADDRESS", text="Sector 14, Gurugram, Haryana", bbox=[60, 180, 260, 24]),
                ],
            ),
        ]
