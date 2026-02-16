"""
MedVista AI — Configuration Module
Centralized configuration for models, devices, prompts, and safety thresholds.
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────
# Device & Hardware Configuration
# ─────────────────────────────────────────────────────────

def get_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = os.environ.get("MEDVISTA_DEVICE", get_device())
NUM_GPU = int(os.environ.get("MEDVISTA_NUM_GPU", torch.cuda.device_count() if torch.cuda.is_available() else 0))


# ─────────────────────────────────────────────────────────
# Project Paths
# ─────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.resolve()
MODELS_CACHE_DIR = Path(os.environ.get("MEDVISTA_CACHE", BASE_DIR / "model_cache"))
EXAMPLES_DIR = BASE_DIR / "examples" / "sample_images"
EXPORTS_DIR = BASE_DIR / "exports"
LOGS_DIR = BASE_DIR / "logs"

# Create directories
for _dir in [MODELS_CACHE_DIR, EXAMPLES_DIR, EXPORTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────
# Model Configuration
# ─────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    """Configuration for a single model."""
    model_id: str
    description: str
    dtype: torch.dtype = torch.float16
    quantize_4bit: bool = True
    max_new_tokens: int = 1024
    temperature: float = 0.3
    top_p: float = 0.9
    trust_remote_code: bool = True
    enabled: bool = True


# HAI-DEF Model Registry
MEDGEMMA_CONFIG = ModelConfig(
    model_id=os.environ.get("MEDVISTA_MEDGEMMA_ID", "google/medgemma-4b-it"),
    description="MedGemma 4B Multimodal — Primary analysis engine for medical image interpretation, VQA, and report generation",
    max_new_tokens=2048,
)

DERM_FOUNDATION_CONFIG = ModelConfig(
    model_id=os.environ.get("MEDVISTA_DERM_ID", "google/dermatology-foundation-v1"),
    description="Derm Foundation — Dermatology image embedding and skin condition classification",
    quantize_4bit=False,
)

CXR_FOUNDATION_CONFIG = ModelConfig(
    model_id=os.environ.get("MEDVISTA_CXR_ID", "google/cxr-foundation"),
    description="CXR Foundation — Chest X-ray embedding extraction and abnormality detection",
    quantize_4bit=False,
)

PATH_FOUNDATION_CONFIG = ModelConfig(
    model_id=os.environ.get("MEDVISTA_PATH_ID", "google/path-foundation"),
    description="Path Foundation — Histopathology embedding and tissue classification",
    quantize_4bit=False,
)


# ─────────────────────────────────────────────────────────
# Clinical Prompts (System Instructions)
# ─────────────────────────────────────────────────────────

SYSTEM_PROMPTS = {
    "radiology": (
        "You are MedVista AI, an expert radiology assistant. Analyze the provided chest X-ray "
        "image with the rigor of a board-certified radiologist. Provide:\n"
        "1. **Technical Quality Assessment** — Image quality, positioning, exposure\n"
        "2. **Systematic Review** — Heart, mediastinum, lungs, pleura, bones, soft tissues\n"
        "3. **Key Findings** — Each abnormality with location, severity, and confidence\n"
        "4. **Impression** — Summary of the most clinically significant findings\n"
        "5. **Recommendations** — Suggested follow-up studies or clinical actions\n\n"
        "IMPORTANT: Always include a disclaimer that this is AI-assisted analysis "
        "and must be verified by a qualified radiologist. Flag any critical/urgent findings prominently."
    ),

    "dermatology": (
        "You are MedVista AI, an expert dermatology assistant. Analyze the provided skin image "
        "with the thoroughness of a board-certified dermatologist. Provide:\n"
        "1. **Lesion Description** — Location, size, color, shape, borders, surface characteristics\n"
        "2. **Morphological Assessment** — Using ABCDE criteria for melanocytic lesions\n"
        "3. **Differential Diagnoses** — Top 3-5 possible conditions with confidence scores\n"
        "4. **Risk Assessment** — Benign vs. potentially malignant evaluation\n"
        "5. **Recommendations** — Biopsy, monitoring, or referral suggestions\n\n"
        "IMPORTANT: Always include a disclaimer that this is AI-assisted analysis "
        "and clinical correlation with full patient history is required."
    ),

    "pathology": (
        "You are MedVista AI, an expert pathology assistant. Analyze the provided histopathology "
        "image with the precision of a board-certified pathologist. Provide:\n"
        "1. **Tissue Identification** — Type of tissue, staining method\n"
        "2. **Architectural Assessment** — Tissue organization, cellular arrangement\n"
        "3. **Cytological Features** — Cell morphology, nuclear characteristics\n"
        "4. **Key Findings** — Abnormalities, atypical features, pathological changes\n"
        "5. **Diagnosis / Impression** — Most likely diagnosis with confidence level\n\n"
        "IMPORTANT: Always include a disclaimer that this is AI-assisted analysis "
        "and must be confirmed by a qualified pathologist."
    ),

    "clinical_qa": (
        "You are MedVista AI, a knowledgeable clinical assistant. Answer medical questions "
        "with evidence-based reasoning. When an image is provided, incorporate visual findings "
        "into your analysis. Be thorough but concise. Always cite confidence levels and "
        "recommend professional consultation for definitive clinical decisions."
    ),
}


# ─────────────────────────────────────────────────────────
# Confidence & Safety Thresholds
# ─────────────────────────────────────────────────────────

@dataclass
class SafetyConfig:
    """Configuration for safety thresholds and guardrails."""
    # Confidence thresholds
    high_confidence_threshold: float = 0.85
    medium_confidence_threshold: float = 0.60
    low_confidence_threshold: float = 0.30

    # Safety guardrails
    max_input_image_size_mb: int = 50
    supported_image_formats: tuple = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".dcm", ".dicom")
    max_conversation_turns: int = 20

    # PHI fields to strip from DICOM
    phi_tags_to_remove: tuple = (
        "PatientName", "PatientID", "PatientBirthDate", "PatientAddress",
        "PatientTelephoneNumbers", "ReferringPhysicianName",
        "InstitutionName", "InstitutionAddress", "StudyDescription",
        "PerformingPhysicianName", "OperatorsName",
    )


SAFETY_CONFIG = SafetyConfig()


# ─────────────────────────────────────────────────────────
# Report Template Configuration
# ─────────────────────────────────────────────────────────

REPORT_TEMPLATE = {
    "header": "MedVista AI — Medical Image Analysis Report",
    "disclaimer": (
        "⚠️ DISCLAIMER: This report is generated by MedVista AI for research and educational "
        "purposes only. It is NOT a substitute for professional medical diagnosis. All findings "
        "must be reviewed and confirmed by a qualified healthcare professional before any "
        "clinical decisions are made. MedVista AI should be used as a clinical decision support "
        "tool, not as a standalone diagnostic system."
    ),
    "footer": "Generated by MedVista AI | Powered by Google MedGemma & HAI-DEF Foundation Models",
}


# ─────────────────────────────────────────────────────────
# Application Settings
# ─────────────────────────────────────────────────────────

APP_CONFIG = {
    "title": "🏥 MedVista AI — Medical Image Analysis Platform",
    "description": "Multi-modal medical image analysis powered by Google MedGemma & HAI-DEF",
    "version": "1.0.0",
    "server_port": int(os.environ.get("MEDVISTA_PORT", 7860)),
    "share": os.environ.get("MEDVISTA_SHARE", "false").lower() == "true",
    "debug": os.environ.get("MEDVISTA_DEBUG", "false").lower() == "true",
    "max_file_size_mb": 50,
}
