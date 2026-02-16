<div align="center">

# 🏥 MedVista AI

### Multi-Modal Medical Image Analysis Platform

*Powered by Google MedGemma & Health AI Developer Foundations (HAI-DEF)*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Gradio](https://img.shields.io/badge/UI-Gradio%204.x-orange.svg)](https://gradio.app)
[![MedGemma](https://img.shields.io/badge/Model-MedGemma%204B-red.svg)](https://huggingface.co/google/medgemma-4b-it)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Models Used](#-models-used)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage Guide](#-usage-guide)
- [Configuration](#-configuration)
- [Project Structure](#-project-structure)
- [Privacy & Safety](#-privacy--safety)
- [API Reference](#-api-reference)
- [Testing](#-testing)
- [Deployment](#-deployment)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🌟 Overview

**MedVista AI** is a privacy-first, on-premise medical image analysis platform that leverages Google's most advanced open-weight medical AI models to assist healthcare professionals with clinical decision support.

### The Problem

Over **60% of the world's population** lacks timely access to specialist interpretation of medical images. Radiologists, dermatologists, and pathologists are critically short in supply — especially in rural and resource-limited settings. Delayed diagnosis leads to worse patient outcomes and higher healthcare costs.

### The Solution

MedVista AI provides an **on-premise, privacy-preserving AI assistant** that helps frontline healthcare workers interpret medical images with specialist-level guidance across three major modalities:

- 🫁 **Radiology** — Chest X-ray analysis with CXR Foundation
- 🔬 **Dermatology** — Skin lesion assessment with Derm Foundation
- 🧬 **Pathology** — Histopathology analysis with Path Foundation
- 💬 **Clinical Q&A** — Multi-turn medical visual question answering

All processing happens **locally** — no patient data ever leaves the system.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Modal Analysis** | CXR, dermatology, and pathology image interpretation |
| **4 HAI-DEF Models** | MedGemma 4B + CXR Foundation + Derm Foundation + Path Foundation |
| **Structured Reports** | Clinical-grade reports with findings, impressions, recommendations |
| **Confidence Scoring** | Multi-signal uncertainty quantification with visual indicators |
| **Longitudinal Comparison** | Side-by-side CXR comparison for temporal tracking |
| **DICOM Support** | Native DICOM file handling with proper windowing |
| **Privacy-First** | HIPAA-compliant PHI stripping, audit logging, zero data exfiltration |
| **Export Options** | PDF, JSON, Markdown report export |
| **Clinical Q&A** | Multi-turn visual question answering with MedGemma |
| **Demo Mode** | Full UI functionality even without GPU/models for development |
| **Premium UI** | Dark medical theme with responsive Gradio interface |
| **4-bit Quantization** | Runs on consumer GPUs (≥8GB VRAM) with NF4 quantization |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        GRADIO WEB UI                             │
│  ┌──────────┬──────────────┬───────────┬─────────┬────────────┐ │
│  │Radiology │ Dermatology  │ Pathology │Clin Q&A │Export/Priv.│ │
│  └────┬─────┴──────┬───────┴─────┬─────┴────┬────┴──────┬─────┘ │
├───────┼────────────┼─────────────┼──────────┼───────────┼───────┤
│       │    ANALYSIS PIPELINE     │          │           │       │
│  ┌────▼────┐ ┌─────▼─────┐ ┌────▼────┐ ┌──▼──┐  ┌─────▼────┐ │
│  │  Image  │ │ Confidence│ │ Report  │ │Priv.│  │  Export   │ │
│  │Preproc. │ │  Engine   │ │Generator│ │Guard│  │  Utils    │ │
│  └────┬────┘ └───────────┘ └─────────┘ └─────┘  └──────────┘ │
├───────┼──────────────────────────────────────────────────────────┤
│       │          MODEL LAYER (HAI-DEF)                           │
│  ┌────▼──────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────┐ │
│  │ MedGemma 4B   │ │CXR Foundation│ │  Derm    │ │  Path    │ │
│  │ (Multimodal)  │ │  (Embeddings)│ │Foundation│ │Foundation│ │
│  │ VQA + Reports │ │  Abnormality │ │  Dx + Rx │ │ Classify │ │
│  └───────────────┘ └──────────────┘ └──────────┘ └──────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🤖 Models Used

| Model | HuggingFace ID | Purpose | Parameters |
|-------|---------------|---------|------------|
| **MedGemma 4B Multimodal** | `google/medgemma-4b-it` | Primary image analysis, VQA, report generation | 4B |
| **CXR Foundation** | `google/cxr-foundation` | Chest X-ray embeddings & abnormality detection | — |
| **Derm Foundation** | `google/dermatology-foundation-v1` | Skin lesion embeddings & classification | — |
| **Path Foundation** | `google/path-foundation` | Histopathology embeddings & tissue classification | — |

> **Note:** All models are from Google's **Health AI Developer Foundations (HAI-DEF)** — an open-weight initiative to democratize medical AI.

---

## ⚙️ Installation

### Prerequisites

- **Python** 3.10 or higher
- **CUDA GPU** with ≥8GB VRAM (recommended) — or CPU for demo mode
- **Git** (for cloning)
- **HuggingFace account** with MedGemma access approved

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/medvista-ai.git
cd medvista-ai
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Authenticate with HuggingFace

You must accept the MedGemma license on HuggingFace before downloading:

1. Visit [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)
2. Click **"Agree and access repository"**
3. Login locally:

```bash
pip install huggingface_hub
huggingface-cli login
```

Enter your HuggingFace access token when prompted.

### Step 5: Launch MedVista AI

```bash
python app.py
```

Open your browser at **http://localhost:7860** 🎉

---

## 🚀 Quick Start

### 1. Launch the Application

```bash
python app.py
```

### 2. Load Models (Optional)

Click the **"🚀 Load All Models"** button in the UI header. If models aren't available, the app will run in **demo mode** with the full UI functional.

### 3. Analyze a Medical Image

1. Select a **tab** (Radiology, Dermatology, or Pathology)
2. **Upload** a medical image (PNG, JPG, DICOM)
3. Add **clinical context** (optional but recommended)
4. Click **"🔍 Analyze"**
5. Review the **structured analysis** with confidence scores

### 4. Export Your Report

1. Go to the **📥 Export & Privacy** tab
2. Select **PDF**, **JSON**, or **Markdown**
3. Click **"📥 Export Report"**
4. Download the generated file

---

## 📖 Usage Guide

### 🫁 Radiology — Chest X-Ray Analysis

**Best for:** PA/AP chest X-rays, DICOM files from PACS

1. Upload a chest X-ray image
2. Optionally upload a **prior CXR** for longitudinal comparison
3. Enter clinical context (e.g., "65-year-old male with dyspnea")
4. Click **"🔍 Analyze CXR"**

**What you get:**
- **Image Quality Assessment** — resolution, exposure, orientation
- **CXR Foundation Findings** — automated abnormality screening (cardiomegaly, effusion, pneumonia, etc.)
- **MedGemma Analysis** — comprehensive structured interpretation
- **Longitudinal Comparison** — temporal change detection (if prior provided)
- **Confidence Score** — calibrated reliability assessment

### 🔬 Dermatology — Skin Lesion Analysis

**Best for:** Clinical photographs, dermoscopy images

1. Upload a skin lesion image
2. Enter context (age, location, duration, symptoms)
3. Click **"🔍 Analyze Lesion"**

**What you get:**
- **Top 5 Differential Diagnoses** with confidence scores
- **ABCDE Morphological Assessment** via MedGemma
- **Risk Assessment** — benign vs. potentially malignant
- **Referral Recommendations**

### 🧬 Pathology — Histopathology Analysis

**Best for:** H&E stained slides, IHC images, tissue biopsies

1. Upload a histopathology image
2. Select **magnification** (10x, 20x, 40x)
3. Enter context (organ, specimen type, clinical question)
4. Click **"🔍 Analyze Tissue"**

**What you get:**
- **Tissue Type Classification** with confidence
- **Stain Detection** (H&E, IHC, Trichrome)
- **Anomaly Detection** — malignant/pre-malignant screening
- **MedGemma Interpretation** — detailed cytological assessment

### 💬 Clinical Q&A — Visual Question Answering

**Best for:** Follow-up questions, educational queries, multi-turn dialogue

1. Optionally upload a medical image
2. Type your clinical question
3. Click **"🩺 Ask MedGemma"**
4. Continue the conversation with follow-up questions

**Example questions:**
- "What are the key findings in this chest X-ray?"
- "Is this lesion consistent with a melanocytic nevus?"
- "What additional imaging would you recommend?"
- "Explain the BIRADS classification system"

---

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MEDVISTA_DEVICE` | Auto-detected | Force device: `cuda`, `mps`, or `cpu` |
| `MEDVISTA_PORT` | `7860` | Server port |
| `MEDVISTA_SHARE` | `false` | Create public Gradio share link |
| `MEDVISTA_DEBUG` | `false` | Enable debug logging |
| `MEDVISTA_CACHE` | `./model_cache` | Model cache directory |
| `MEDVISTA_MEDGEMMA_ID` | `google/medgemma-4b-it` | MedGemma model ID |
| `MEDVISTA_DERM_ID` | `google/dermatology-foundation-v1` | Derm Foundation model ID |
| `MEDVISTA_CXR_ID` | `google/cxr-foundation` | CXR Foundation model ID |
| `MEDVISTA_PATH_ID` | `google/path-foundation` | Path Foundation model ID |

### Example: Run on CPU with Custom Port

```bash
set MEDVISTA_DEVICE=cpu
set MEDVISTA_PORT=8080
python app.py
```

### Example: Share Publicly (Using Gradio Share)

```bash
set MEDVISTA_SHARE=true
python app.py
```

---

## 📁 Project Structure

```
medvista-ai/
├── app.py                          # Main Gradio application
├── config.py                       # Centralized configuration
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── models/                         # Model integration layer
│   ├── __init__.py
│   ├── medgemma_engine.py          # MedGemma 4B multimodal engine
│   ├── derm_analyzer.py            # Derm Foundation integration
│   ├── cxr_analyzer.py             # CXR Foundation integration
│   └── path_analyzer.py            # Path Foundation integration
│
├── pipeline/                       # Analysis pipeline
│   ├── __init__.py
│   ├── image_preprocessor.py       # DICOM conversion, modality detection
│   ├── report_generator.py         # Structured clinical reports
│   ├── confidence_engine.py        # Uncertainty quantification
│   └── privacy_guard.py            # HIPAA-compliant data protection
│
├── ui/                             # Gradio UI layer
│   ├── __init__.py
│   ├── themes.py                   # Custom medical dark theme
│   ├── components.py               # Reusable UI components
│   └── layouts.py                  # Tab layouts for each modality
│
├── utils/                          # Utility modules
│   ├── __init__.py
│   ├── dicom_utils.py              # DICOM file handling
│   └── export_utils.py             # PDF/JSON/MD report export
│
├── tests/                          # Test suite
│   ├── __init__.py
│   ├── test_pipeline.py            # Pipeline component tests
│   └── test_models.py              # Model configuration tests
│
├── exports/                        # Generated reports (auto-created)
├── logs/                           # Application & audit logs
├── model_cache/                    # Downloaded model weights
└── examples/
    └── sample_images/              # Sample medical images
```

---

## 🛡️ Privacy & Safety

MedVista AI is designed for **on-premise deployment** with zero data exfiltration:

### ✨ Advanced Capabilities

*   **Ensemble Fusion Engine:** Combines predictions from Foundation Models and MedGemma using weighted voting and disagreement detection to increase diagnostic accuracy.
*   **Attention Heatmaps:** Visualizes model focus using gradient-weighted class activation mapping (Grad-CAM) or attention rollout, providing "explainable AI" visual overlays.
*   **Clinical Guidelines Engine:** Maps AI findings to standard clinical guidelines (ACR, NCCN, AAD) to provide evidence-based triage recommendations and next steps.
*   **Batch Analysis:** Automatically processes entire directories of images, generating aggregated reports and CSV/JSON exports for population-level screening.
*   **Synthetic Data Generation:** Includes tools to generate synthetic medical images for demonstration and testing purposes.

### 🛡️ Privacy & Security
*   **Local Processing:** All analysis happens on-device. No data is sent to the cloud.
*   **PHI Stripping:** Automatic removal of DICOM metadata and pixel-burned annotations before analysis.
*   **Audit Logging:** Tracks all access and processing events for HIPAA compliance.

### Privacy Features

| Feature | Implementation |
|---------|---------------|
| **Metadata Scrubbing** | EXIF and embedded metadata removed from all images |
| **No Storage** | Patient images are not persisted after session ends |
| **File Validation** | Format and size checks before processing |
| **Hash Tracking** | SHA-256 file hashing for audit trail |

### Clinical Disclaimer

> ⚠️ **MedVista AI is for research and educational purposes only.** It is NOT a substitute for professional medical diagnosis. All AI-generated findings must be reviewed and confirmed by qualified healthcare professionals before any clinical decisions are made.

---

## 📚 API Reference

### MedGemmaEngine

```python
from models.medgemma_engine import MedGemmaEngine

engine = MedGemmaEngine()
engine.load_model()

# Analyze an image
result = engine.analyze_image(pil_image, modality="radiology", additional_context="...")

# Visual Q&A
result = engine.visual_qa(pil_image, "What abnormalities do you see?")

# Generate a report
result = engine.generate_report(pil_image, modality="radiology")
```

### DermAnalyzer

```python
from models.derm_analyzer import DermAnalyzer

analyzer = DermAnalyzer()
analyzer.load_model()

result = analyzer.analyze(pil_image, top_k=5)
formatted = analyzer.format_results(result)
```

### CXRAnalyzer

```python
from models.cxr_analyzer import CXRAnalyzer

analyzer = CXRAnalyzer()
analyzer.load_model()

result = analyzer.analyze(current_cxr, prior_image=prior_cxr)
formatted = analyzer.format_results(result)
```

### PathAnalyzer

```python
from models.path_analyzer import PathAnalyzer

analyzer = PathAnalyzer()
analyzer.load_model()

result = analyzer.analyze(histopath_image, magnification="40x")
formatted = analyzer.format_results(result)
```

### ReportGenerator

```python
from pipeline.report_generator import ReportGenerator

report = ReportGenerator.generate(
    modality="radiology",
    medgemma_analysis=medgemma_result,
    foundation_analysis=cxr_result,
    patient_context="45M with cough",
)

# Export
from utils.export_utils import ReportExporter
ReportExporter.to_pdf(report)
```

### PrivacyGuard

```python
from pipeline.privacy_guard import PrivacyGuard

guard = PrivacyGuard()
is_valid, msg = guard.validate_file("patient_xray.dcm")
success, msg, fields = guard.strip_dicom_phi("patient_xray.dcm")
clean_image = guard.scrub_image_metadata(pil_image)
```

---

## 🧪 Testing

### Run All Tests

```bash
python -m pytest tests/ -v
```

### Run Specific Test Files

```bash
# Pipeline tests
python -m pytest tests/test_pipeline.py -v

# Model configuration tests
python -m pytest tests/test_models.py -v
```

### Expected Output

All tests should pass without GPU or downloaded models — they test the demo mode and configuration:

```
tests/test_pipeline.py::TestImagePreprocessor::test_preprocess_rgb PASSED
tests/test_pipeline.py::TestImagePreprocessor::test_modality_detection PASSED
tests/test_pipeline.py::TestReportGenerator::test_generate_basic_report PASSED
tests/test_pipeline.py::TestConfidenceEngine::test_assess_with_all_inputs PASSED
tests/test_pipeline.py::TestPrivacyGuard::test_validate_valid_image PASSED
...
tests/test_models.py::TestModelInitialization::test_medgemma_demo_response PASSED
tests/test_models.py::TestModelInitialization::test_derm_demo_analysis PASSED
...
```

---

## 🚢 Deployment

### Local Development

```bash
python app.py
```

### Docker (Recommended for Production)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
CMD ["python", "app.py"]
```

```bash
docker build -t medvista-ai .
docker run -p 7860:7860 --gpus all medvista-ai
```

### GPU Considerations

| GPU VRAM | Configuration | Performance |
|----------|--------------|-------------|
| ≥24GB | Full precision, all models | Best quality |
| 16GB | 4-bit quantization, all models | Recommended |
| 8GB | 4-bit quantization, MedGemma only | Functional |
| CPU only | Demo mode | Full UI, demo outputs |

---

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `CUDA out of memory` | Enable 4-bit quantization (default) or use CPU mode |
| `Access denied` on HuggingFace | Accept MedGemma license at huggingface.co and login with `huggingface-cli login` |
| `Module not found` | Run `pip install -r requirements.txt` |
| `DICOM not supported` | Install pydicom: `pip install pydicom` |
| `PDF export fails` | Install fpdf2: `pip install fpdf2` |
| Models not loading | Check VRAM with `nvidia-smi`, ensure ≥8GB free |
| Slow inference | Ensure CUDA is detected (check "Device" in logs) |

### Force CPU Mode

```bash
set MEDVISTA_DEVICE=cpu
python app.py
```

### Debug Mode

```bash
set MEDVISTA_DEBUG=true
python app.py
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes and add tests
4. Run tests: `python -m pytest tests/ -v`
5. Submit a pull request

---

## 📄 License

This project is licensed under the **Apache License 2.0**.

MedGemma and HAI-DEF models are subject to their own licenses — see [Google's Health AI Developer Foundations Terms](https://huggingface.co/google/medgemma-4b-it).

---

<div align="center">

**Built with ❤️ for the MedGemma Impact Challenge**

*Powered by Google MedGemma & Health AI Developer Foundations*

</div>
