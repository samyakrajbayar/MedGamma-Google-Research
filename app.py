"""
MedVista AI — Main Application
================================
Multi-modal medical image analysis platform powered by
Google MedGemma & Health AI Developer Foundations (HAI-DEF).

Launch with: python app.py
Access at:   http://localhost:7860

Author: MedVista AI Team
License: Apache 2.0
"""

import sys
import os
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
from loguru import logger
from PIL import Image

# ─── Configuration ────────────────────────────────────
from config import APP_CONFIG, DEVICE, EXPORTS_DIR

# ─── Models ───────────────────────────────────────────
from models.medgemma_engine import MedGemmaEngine
from models.derm_analyzer import DermAnalyzer
from models.cxr_analyzer import CXRAnalyzer
from models.path_analyzer import PathAnalyzer

# ─── Pipeline ─────────────────────────────────────────
from pipeline.image_preprocessor import ImagePreprocessor
from pipeline.report_generator import ReportGenerator
from pipeline.confidence_engine import ConfidenceEngine
from pipeline.privacy_guard import PrivacyGuard
from pipeline.ensemble_engine import EnsembleFusionEngine
from pipeline.heatmap_visualizer import HeatmapVisualizer
from pipeline.clinical_guidelines import ClinicalGuidelinesEngine
from pipeline.batch_analyzer import BatchAnalyzer

# ─── Utilities ────────────────────────────────────────
from utils.export_utils import ReportExporter

# ─── UI ───────────────────────────────────────────────
from ui.themes import MedVistaTheme, get_custom_css
from ui.components import UIComponents
from ui.layouts import (
    build_radiology_tab,
    build_dermatology_tab,
    build_pathology_tab,
    build_qa_tab,
    build_export_tab,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Logger Configuration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>")
logger.add(str(PROJECT_ROOT / "logs" / "medvista.log"), rotation="10 MB", level="DEBUG")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Initialize Global Model Instances
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

logger.info("=" * 60)
logger.info("🏥 MedVista AI — Initializing...")
logger.info(f"   Device: {DEVICE}")
logger.info("=" * 60)

# Core MedGemma engine
medgemma = MedGemmaEngine()

# HAI-DEF Foundation models
derm_analyzer = DermAnalyzer()
cxr_analyzer = CXRAnalyzer()
path_analyzer = PathAnalyzer()

# Pipeline components
preprocessor = ImagePreprocessor()
report_gen = ReportGenerator()
confidence_engine = ConfidenceEngine()
privacy_guard = PrivacyGuard()
exporter = ReportExporter()

# State
latest_report_data = {"report_markdown": "", "report_id": "none"}
conversation_turns = []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Model Loading (lazy — triggered on first use or manually)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_all_models():
    """Attempt to load all models. Non-blocking — falls back to demo mode."""
    logger.info("Loading models...")
    results = {}
    results["medgemma"] = medgemma.load_model()
    results["derm"] = derm_analyzer.load_model()
    results["cxr"] = cxr_analyzer.load_model()
    results["path"] = path_analyzer.load_model()

    loaded = sum(results.values())
    logger.info(f"Models loaded: {loaded}/{len(results)}")
    return results


def get_model_status_html():
    """Generate model status HTML for display."""
    badges = []
    badges.append(UIComponents.model_status_badge("MedGemma 4B", medgemma.is_loaded, not medgemma.is_loaded))
    badges.append(UIComponents.model_status_badge("CXR Foundation", cxr_analyzer.is_loaded, not cxr_analyzer.is_loaded))
    badges.append(UIComponents.model_status_badge("Derm Foundation", derm_analyzer.is_loaded, not derm_analyzer.is_loaded))
    badges.append(UIComponents.model_status_badge("Path Foundation", path_analyzer.is_loaded, not path_analyzer.is_loaded))
    return "<div style='display: flex; gap: 8px; flex-wrap: wrap; justify-content: center;'>" + "".join(badges) + "</div>"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Analysis Handler Functions
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def analyze_cxr(image, prior_image, context):
    """Full CXR analysis pipeline with ensemble fusion, heatmaps, and guidelines."""
    global latest_report_data

    if image is None:
        return "*Please upload a chest X-ray image.*", "*Waiting...*", "*Waiting...*", "", None, None, ""

    logger.info("Starting CXR analysis...")

    # Preprocess
    processed = preprocessor.preprocess(image, modality="radiology")
    img_stats = preprocessor.get_image_stats(processed)

    # CXR Foundation analysis
    prior_processed = preprocessor.preprocess(prior_image, modality="radiology") if prior_image else None
    cxr_results = cxr_analyzer.analyze(processed, prior_processed)

    # MedGemma analysis
    medgemma_results = medgemma.analyze_image(processed, modality="radiology", additional_context=context)

    # Confidence
    confidence_result = confidence_engine.assess(
        foundation_results=cxr_results,
        medgemma_results=medgemma_results,
        image_quality=cxr_results.get("quality_assessment"),
        has_clinical_context=bool(context),
    )

    # Ensemble Fusion
    ensemble = EnsembleFusionEngine.fuse("radiology", cxr_results, medgemma_results)
    ensemble_md = EnsembleFusionEngine.format_results(ensemble)

    # Attention Heatmap
    heatmap_img = HeatmapVisualizer.generate_heatmap(processed, modality="radiology")
    regions = HeatmapVisualizer.detect_regions(processed, modality="radiology")
    annotated_img = HeatmapVisualizer.generate_annotated_image(processed, regions)

    # Clinical Guidelines
    finding_names = [f["finding"] for f in ensemble.consensus_findings[:5]]
    guideline_matches = ClinicalGuidelinesEngine.match_findings(finding_names, "radiology")
    guidelines_md = ClinicalGuidelinesEngine.format_guidelines(guideline_matches)

    # Format outputs
    quality_md = f"### Image Quality\n"
    qa = cxr_results.get("quality_assessment", {})
    if isinstance(qa, dict):
        quality_md += f"- **Resolution:** {qa.get('resolution', 'N/A')}\n"
        quality_md += f"- **Orientation:** {qa.get('orientation_estimate', 'N/A')}\n"
        quality_md += f"- **Exposure:** {qa.get('exposure_quality', 'N/A')}\n"
        quality_md += f"- **Overall:** {qa.get('overall', 'N/A')}\n"

    findings_md = cxr_analyzer.format_results(cxr_results)
    analysis_md = medgemma_results.get("analysis", "Analysis not available")
    analysis_md += f"\n\n---\n\n{ensemble_md}\n\n---\n\n{guidelines_md}"
    confidence_md = confidence_engine.format_confidence_badge(confidence_result)

    # Store for report export
    latest_report_data = report_gen.generate(
        modality="radiology",
        medgemma_analysis=medgemma_results,
        foundation_analysis=cxr_results,
        patient_context=context,
        image_stats=img_stats,
    )

    return quality_md, findings_md, analysis_md, confidence_md, heatmap_img, annotated_img, guidelines_md


def analyze_derm(image, context):
    """Full dermatology analysis pipeline with ensemble, heatmap, guidelines."""
    global latest_report_data

    if image is None:
        return "*Please upload a skin lesion image.*", "*Waiting...*", "", "", None, None, ""

    logger.info("Starting dermatology analysis...")

    processed = preprocessor.preprocess(image, modality="dermatology")
    img_stats = preprocessor.get_image_stats(processed)

    # Derm Foundation analysis
    derm_results = derm_analyzer.analyze(processed)

    # MedGemma analysis
    medgemma_results = medgemma.analyze_image(processed, modality="dermatology", additional_context=context)

    # Confidence
    confidence_result = confidence_engine.assess(
        foundation_results=derm_results,
        medgemma_results=medgemma_results,
        has_clinical_context=bool(context),
    )

    # Ensemble Fusion
    ensemble = EnsembleFusionEngine.fuse("dermatology", derm_results, medgemma_results)
    ensemble_md = EnsembleFusionEngine.format_results(ensemble)

    # Attention Heatmap
    heatmap_img = HeatmapVisualizer.generate_heatmap(processed, modality="dermatology")
    regions = HeatmapVisualizer.detect_regions(processed, modality="dermatology")
    annotated_img = HeatmapVisualizer.generate_annotated_image(processed, regions)

    # Clinical Guidelines
    finding_names = [d["condition"] for d in derm_results.get("differentials", [])[:3]]
    guideline_matches = ClinicalGuidelinesEngine.match_findings(finding_names, "dermatology")
    guidelines_md = ClinicalGuidelinesEngine.format_guidelines(guideline_matches)

    differentials_md = derm_analyzer.format_results(derm_results)
    analysis_md = medgemma_results.get("analysis", "Analysis not available")
    analysis_md += f"\n\n---\n\n{ensemble_md}\n\n---\n\n{guidelines_md}"
    risk_md = f"### Risk Assessment\n\n{derm_results.get('risk_assessment', 'N/A')}"
    confidence_md = confidence_engine.format_confidence_badge(confidence_result)

    latest_report_data = report_gen.generate(
        modality="dermatology",
        medgemma_analysis=medgemma_results,
        foundation_analysis=derm_results,
        patient_context=context,
        image_stats=img_stats,
    )

    return differentials_md, analysis_md, risk_md, confidence_md, heatmap_img, annotated_img, guidelines_md


def analyze_path(image, magnification, context):
    """Full pathology analysis pipeline with ensemble, heatmap, guidelines."""
    global latest_report_data

    if image is None:
        return "*Please upload a histopathology image.*", "*Waiting...*", "", "", None, None, ""

    logger.info("Starting pathology analysis...")

    processed = preprocessor.preprocess(image, modality="pathology")
    img_stats = preprocessor.get_image_stats(processed)

    # Path Foundation analysis
    path_results = path_analyzer.analyze(processed, magnification=magnification)

    # MedGemma analysis
    medgemma_results = medgemma.analyze_image(processed, modality="pathology", additional_context=context)

    # Confidence
    confidence_result = confidence_engine.assess(
        foundation_results=path_results,
        medgemma_results=medgemma_results,
        has_clinical_context=bool(context),
    )

    # Ensemble Fusion
    ensemble = EnsembleFusionEngine.fuse("pathology", path_results, medgemma_results)
    ensemble_md = EnsembleFusionEngine.format_results(ensemble)

    # Attention Heatmap
    heatmap_img = HeatmapVisualizer.generate_heatmap(processed, modality="pathology")
    regions = HeatmapVisualizer.detect_regions(processed, modality="pathology")
    annotated_img = HeatmapVisualizer.generate_annotated_image(processed, regions)

    # Clinical Guidelines
    tc = path_results.get("tissue_classification", {})
    finding_names = list(tc.keys())[:3] if isinstance(tc, dict) else []
    guideline_matches = ClinicalGuidelinesEngine.match_findings(finding_names, "pathology")
    guidelines_md = ClinicalGuidelinesEngine.format_guidelines(guideline_matches)

    classification_md = path_analyzer.format_results(path_results)
    analysis_md = medgemma_results.get("analysis", "Analysis not available")
    analysis_md += f"\n\n---\n\n{ensemble_md}\n\n---\n\n{guidelines_md}"
    stain_md = f"### Stain Detection\n\n**Predicted:** {path_results.get('stain_info', {}).get('predicted_stain', 'N/A')}"
    confidence_md = confidence_engine.format_confidence_badge(confidence_result)

    latest_report_data = report_gen.generate(
        modality="pathology",
        medgemma_analysis=medgemma_results,
        foundation_analysis=path_results,
        patient_context=context,
        image_stats=img_stats,
    )

    return classification_md, analysis_md, stain_md, confidence_md, heatmap_img, annotated_img, guidelines_md


def ask_clinical_qa(image, question):
    """Handle clinical Q&A with MedGemma."""
    global conversation_turns

    if not question or not question.strip():
        return "*Please enter a question.*", ""

    logger.info(f"Clinical Q&A: {question[:80]}...")

    # Process image if provided
    processed_image = None
    if image is not None:
        processed_image = preprocessor.preprocess(image, modality="general")

    # MedGemma VQA
    result = medgemma.visual_qa(processed_image, question, modality="clinical_qa")

    answer = result.get("analysis", "Unable to generate answer")

    # Track conversation
    conversation_turns.append({"role": "user", "content": question})
    conversation_turns.append({"role": "assistant", "content": answer})

    # Format history
    history_md = "### Conversation History\n\n"
    for i in range(0, len(conversation_turns), 2):
        if i + 1 < len(conversation_turns):
            q = conversation_turns[i]["content"][:100]
            a = conversation_turns[i + 1]["content"][:150]
            turn_num = i // 2 + 1
            history_md += f"**Turn {turn_num}:** {q}...\n\n"

    return answer, history_md


def clear_qa():
    """Clear Q&A conversation."""
    global conversation_turns
    conversation_turns = []
    medgemma.clear_history()
    return None, "", "*Ask a question to begin...*", ""


def export_report(format_choice):
    """Export the latest report."""
    global latest_report_data

    if not latest_report_data or latest_report_data.get("report_id") == "none":
        return "⚠️ No analysis report available. Run an analysis first.", None

    try:
        if format_choice == "PDF":
            path = exporter.to_pdf(latest_report_data)
        elif format_choice == "JSON":
            path = exporter.to_json(latest_report_data)
        else:
            path = exporter.to_markdown(latest_report_data)

        if path:
            return f"✅ Report exported successfully!\n\n**File:** `{path}`", path
        else:
            return "❌ Export failed. Check logs for details.", None

    except Exception as e:
        return f"❌ Export error: {str(e)}", None


def get_privacy_status():
    """Get current privacy guard status."""
    return privacy_guard.get_privacy_report()


def generate_report_for_tab(modality):
    """Generate a standalone report for the current analysis."""
    global latest_report_data
    if latest_report_data and latest_report_data.get("report_markdown"):
        return latest_report_data["report_markdown"]
    return "*No analysis data available. Run an analysis first.*"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Build Gradio Application
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def create_app() -> gr.Blocks:
    """Build and return the complete Gradio application."""

    theme = MedVistaTheme()
    custom_css = get_custom_css()

    with gr.Blocks(
        theme=theme,
        css=custom_css,
        title=APP_CONFIG["title"],
        analytics_enabled=False,
    ) as app:

        # ── Header ──────────────────────────────────
        gr.HTML(UIComponents.header())
        gr.HTML(UIComponents.disclaimer())

        # ── Model Status ────────────────────────────
        model_status = gr.HTML(value=get_model_status_html())

        with gr.Row():
            load_models_btn = gr.Button("🚀 Load All Models", variant="primary", size="sm")
            refresh_status_btn = gr.Button("🔄 Refresh Status", size="sm")

        load_models_btn.click(
            fn=lambda: (load_all_models(), get_model_status_html())[1],
            outputs=[model_status],
        )
        refresh_status_btn.click(
            fn=get_model_status_html,
            outputs=[model_status],
        )

        # ── Tabs ────────────────────────────────────
        with gr.Tabs() as tabs:
            # Radiology Tab
            rad = build_radiology_tab()
            rad["analyze_btn"].click(
                fn=analyze_cxr,
                inputs=[rad["image"], rad["prior"], rad["context"]],
                outputs=[
                    rad["quality"], rad["findings"], rad["analysis"], rad["confidence"],
                    rad["heatmap"], rad["annotated"], rad["guidelines"],
                ],
            )
            rad["report_btn"].click(
                fn=lambda: generate_report_for_tab("radiology"),
                outputs=[rad["analysis"]],
            )
            rad["clear_btn"].click(
                fn=lambda: ("*Waiting...*", "*Waiting...*", "*Upload an image to begin analysis...*", "", None, None, ""),
                outputs=[
                    rad["quality"], rad["findings"], rad["analysis"], rad["confidence"],
                    rad["heatmap"], rad["annotated"], rad["guidelines"],
                ],
            )

            # Dermatology Tab
            derm = build_dermatology_tab()
            derm["analyze_btn"].click(
                fn=analyze_derm,
                inputs=[derm["image"], derm["context"]],
                outputs=[
                    derm["differentials"], derm["analysis"], derm["risk"], derm["confidence"],
                    derm["heatmap"], derm["annotated"], derm["guidelines"],
                ],
            )
            derm["report_btn"].click(
                fn=lambda: generate_report_for_tab("dermatology"),
                outputs=[derm["analysis"]],
            )
            derm["clear_btn"].click(
                fn=lambda: ("*Waiting...*", "*Upload an image to begin analysis...*", "", "", None, None, ""),
                outputs=[
                    derm["differentials"], derm["analysis"], derm["risk"], derm["confidence"],
                    derm["heatmap"], derm["annotated"], derm["guidelines"],
                ],
            )

            # Pathology Tab
            path = build_pathology_tab()
            path["analyze_btn"].click(
                fn=analyze_path,
                inputs=[path["image"], path["magnification"], path["context"]],
                outputs=[
                    path["classification"], path["analysis"], path["stain"], path["confidence"],
                    path["heatmap"], path["annotated"], path["guidelines"],
                ],
            )
            path["report_btn"].click(
                fn=lambda: generate_report_for_tab("pathology"),
                outputs=[path["analysis"]],
            )
            path["clear_btn"].click(
                fn=lambda: ("*Waiting...*", "*Upload an image to begin analysis...*", "", "", None, None, ""),
                outputs=[
                    path["classification"], path["analysis"], path["stain"], path["confidence"],
                    path["heatmap"], path["annotated"], path["guidelines"],
                ],
            )

            # Clinical Q&A Tab
            qa = build_qa_tab()
            qa["ask_btn"].click(
                fn=ask_clinical_qa,
                inputs=[qa["image"], qa["question"]],
                outputs=[qa["answer"], qa["history"]],
            )
            qa["clear_btn"].click(
                fn=clear_qa,
                outputs=[qa["image"], qa["question"], qa["answer"], qa["history"]],
            )

            # Export & Privacy Tab
            export = build_export_tab()
            export["export_btn"].click(
                fn=export_report,
                inputs=[export["format"]],
                outputs=[export["status"], export["file"]],
            )
            export["refresh_btn"].click(
                fn=get_privacy_status,
                outputs=[export["privacy_report"]],
            )

        # ── Footer ──────────────────────────────────
        gr.HTML(UIComponents.footer())

    return app


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Application Entry Point
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    logger.info("Building MedVista AI application...")

    app = create_app()

    logger.info(f"Launching on port {APP_CONFIG['server_port']}...")
    logger.info("Access at: http://localhost:{port}".format(port=APP_CONFIG['server_port']))

    app.launch(
        server_name="0.0.0.0",
        server_port=APP_CONFIG["server_port"],
        share=APP_CONFIG["share"],
        show_error=True,
        favicon_path=None,
    )
