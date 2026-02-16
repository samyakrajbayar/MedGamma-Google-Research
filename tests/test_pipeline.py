"""
MedVista AI — Pipeline Tests
===============================
Tests for the image preprocessing, report generation,
confidence engine, and privacy guard pipeline components.
"""

import sys
import os
import tempfile
import json
from pathlib import Path

import pytest
import numpy as np
from PIL import Image

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.image_preprocessor import ImagePreprocessor
from pipeline.report_generator import ReportGenerator
from pipeline.confidence_engine import ConfidenceEngine, ConfidenceResult
from pipeline.privacy_guard import PrivacyGuard


# ─────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────

@pytest.fixture
def sample_cxr():
    """Create a synthetic grayscale CXR-like image."""
    arr = np.random.randint(20, 200, (512, 512), dtype=np.uint8)
    return Image.fromarray(arr, mode="L")


@pytest.fixture
def sample_derm():
    """Create a synthetic skin-tone image."""
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :, 0] = 180  # Red
    arr[:, :, 1] = 140  # Green
    arr[:, :, 2] = 120  # Blue
    arr += np.random.randint(0, 30, arr.shape, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def sample_path():
    """Create a synthetic histopathology-like image (pink/purple tones)."""
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :, 0] = 200  # Red
    arr[:, :, 1] = 150  # Green
    arr[:, :, 2] = 180  # Blue
    arr += np.random.randint(0, 20, arr.shape, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ─────────────────────────────────────────────────────────
# Image Preprocessor Tests
# ─────────────────────────────────────────────────────────

class TestImagePreprocessor:

    def test_preprocess_rgb(self, sample_derm):
        result = ImagePreprocessor.preprocess(sample_derm, modality="dermatology")
        assert result.mode == "RGB"
        assert result.size == (448, 448)

    def test_preprocess_grayscale(self, sample_cxr):
        result = ImagePreprocessor.preprocess(sample_cxr, modality="radiology")
        assert result.mode == "RGB"
        assert result.size == (512, 512)

    def test_modality_detection_grayscale(self, sample_cxr):
        rgb_cxr = sample_cxr.convert("RGB")
        modality = ImagePreprocessor.detect_modality(rgb_cxr)
        assert modality == "radiology"

    def test_modality_detection_skin(self, sample_derm):
        modality = ImagePreprocessor.detect_modality(sample_derm)
        assert modality in ("dermatology", "pathology", "radiology")

    def test_image_stats(self, sample_derm):
        stats = ImagePreprocessor.get_image_stats(sample_derm)
        assert "width" in stats
        assert "height" in stats
        assert "mean_intensity" in stats
        assert stats["width"] == 256
        assert stats["height"] == 256

    def test_preprocess_rgba(self):
        arr = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)
        rgba_img = Image.fromarray(arr, mode="RGBA")
        result = ImagePreprocessor.preprocess(rgba_img, modality="general")
        assert result.mode == "RGB"


# ─────────────────────────────────────────────────────────
# Report Generator Tests
# ─────────────────────────────────────────────────────────

class TestReportGenerator:

    def test_generate_basic_report(self):
        report = ReportGenerator.generate(
            modality="radiology",
            patient_context="45-year-old male with cough",
        )
        assert "report_markdown" in report
        assert "report_id" in report
        assert "MEDVISTA" in report["report_id"]
        assert "radiology" in report["modality"]

    def test_generate_with_medgemma(self):
        medgemma_result = {
            "analysis": "No significant abnormalities detected.",
            "model_used": "test-model",
            "status": "demo",
        }
        report = ReportGenerator.generate(
            modality="dermatology",
            medgemma_analysis=medgemma_result,
        )
        assert "No significant abnormalities" in report["report_markdown"]

    def test_generate_with_foundation(self):
        foundation_result = {
            "model_used": "test-foundation",
            "differentials": [
                {"rank": 1, "condition": "TestCondition", "confidence": 0.85, "urgency": "HIGH"},
            ],
            "risk_assessment": "LOW RISK",
            "status": "demo",
        }
        report = ReportGenerator.generate(
            modality="dermatology",
            foundation_analysis=foundation_result,
        )
        assert "TestCondition" in report["report_markdown"]

    def test_summary_generation(self):
        report = ReportGenerator.generate(modality="pathology")
        summary = ReportGenerator.generate_summary(report)
        assert "Pathology" in summary


# ─────────────────────────────────────────────────────────
# Confidence Engine Tests
# ─────────────────────────────────────────────────────────

class TestConfidenceEngine:

    def test_assess_with_all_inputs(self):
        result = ConfidenceEngine.assess(
            foundation_results={"status": "success", "differentials": [{"confidence": 0.8}]},
            medgemma_results={"status": "success", "analysis": "x" * 600},
            image_quality={"quality_score": 0.9},
            has_clinical_context=True,
        )
        assert isinstance(result, ConfidenceResult)
        assert 0 <= result.overall_score <= 1
        assert result.level in ("HIGH", "MODERATE", "LOW", "VERY_LOW")

    def test_assess_demo_mode(self):
        result = ConfidenceEngine.assess(
            foundation_results={"status": "demo"},
            medgemma_results={"status": "demo", "analysis": "short"},
        )
        assert result.level in ("LOW", "VERY_LOW", "MODERATE")

    def test_assess_no_inputs(self):
        result = ConfidenceEngine.assess()
        assert result.overall_score == 0.5  # Baseline score with no inputs
        assert result.level == "MODERATE"

    def test_format_badge(self):
        result = ConfidenceEngine.assess(
            foundation_results={"status": "success"},
        )
        badge = ConfidenceEngine.format_confidence_badge(result)
        assert "Confidence" in badge
        assert "%" in badge


# ─────────────────────────────────────────────────────────
# Privacy Guard Tests
# ─────────────────────────────────────────────────────────

class TestPrivacyGuard:

    def test_validate_valid_image(self, tmp_path):
        img = Image.new("RGB", (100, 100))
        path = tmp_path / "test.png"
        img.save(path)

        guard = PrivacyGuard()
        valid, msg = guard.validate_file(str(path))
        assert valid is True
        assert "validated" in msg.lower() or "✅" in msg

    def test_validate_missing_file(self):
        guard = PrivacyGuard()
        valid, msg = guard.validate_file("/nonexistent/file.png")
        assert valid is False
        assert "not found" in msg.lower()

    def test_validate_unsupported_format(self, tmp_path):
        path = tmp_path / "test.xyz"
        path.write_text("not an image")

        guard = PrivacyGuard()
        valid, msg = guard.validate_file(str(path))
        assert valid is False
        assert "unsupported" in msg.lower()

    def test_scrub_metadata(self, sample_derm):
        guard = PrivacyGuard()
        clean = guard.scrub_image_metadata(sample_derm)
        assert clean.size == sample_derm.size
        assert clean.mode == sample_derm.mode

    def test_privacy_report(self):
        guard = PrivacyGuard()
        report = guard.get_privacy_report()
        assert "Privacy Guard" in report
        assert "HIPAA" in report

    def test_file_hash(self, tmp_path):
        path = tmp_path / "test.txt"
        path.write_text("test content")

        guard = PrivacyGuard()
        hash1 = guard.compute_file_hash(str(path))
        hash2 = guard.compute_file_hash(str(path))
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA-256 hex length


# ─────────────────────────────────────────────────────────
# Run Tests
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
