"""
MedVista AI — Tab Layouts
===========================
Builds the Gradio tab layouts for each analysis modality.
Each tab provides a focused interface for its specific clinical domain,
including attention heatmaps, annotated ROIs, and clinical guidelines.
"""

import gradio as gr
from .components import UIComponents


def build_radiology_tab():
    """Build the Radiology analysis tab with advanced outputs."""
    with gr.TabItem("🫁 Radiology", id="radiology"):
        gr.HTML(UIComponents.info_card(
            "Chest X-Ray Analysis",
            "Upload a chest X-ray (PA/AP) for automated analysis using CXR Foundation "
            "embeddings, MedGemma multimodal interpretation, ensemble fusion, and "
            "attention visualization. Supports DICOM and standard image formats."
        ))

        with gr.Row():
            with gr.Column(scale=1):
                cxr_image = UIComponents.create_image_upload("Upload Chest X-Ray")
                cxr_prior = gr.Image(
                    label="Prior CXR (Optional — for longitudinal comparison)",
                    type="pil",
                    sources=["upload", "clipboard"],
                    height=200,
                )
                cxr_context = UIComponents.create_context_input()

                with gr.Row():
                    cxr_analyze_btn = gr.Button("🔍 Analyze CXR", variant="primary", size="lg")
                    cxr_report_btn = gr.Button("📄 Generate Report", variant="secondary", size="lg")
                    cxr_clear_btn = gr.Button("🗑️ Clear", size="lg")

            with gr.Column(scale=1):
                cxr_quality = gr.Markdown(label="Image Quality", value="*Waiting for image...*")
                cxr_findings = gr.Markdown(label="CXR Foundation Findings", value="*Waiting for analysis...*")
                cxr_analysis = UIComponents.create_output_panel("MedGemma + Ensemble Analysis")
                cxr_confidence = gr.Markdown(label="Confidence", value="")

        # Advanced outputs row
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🔥 Attention Heatmap")
                cxr_heatmap = gr.Image(label="Attention Heatmap", type="pil", interactive=False, height=350)
            with gr.Column(scale=1):
                gr.Markdown("### 📍 Annotated Regions of Interest")
                cxr_annotated = gr.Image(label="Annotated ROIs", type="pil", interactive=False, height=350)
        
        with gr.Accordion("📋 Clinical Guidelines & Recommendations", open=False):
            cxr_guidelines = gr.Markdown(value="*Run analysis to see guideline recommendations...*")

    return {
        "image": cxr_image, "prior": cxr_prior, "context": cxr_context,
        "analyze_btn": cxr_analyze_btn, "report_btn": cxr_report_btn, "clear_btn": cxr_clear_btn,
        "quality": cxr_quality, "findings": cxr_findings,
        "analysis": cxr_analysis, "confidence": cxr_confidence,
        "heatmap": cxr_heatmap, "annotated": cxr_annotated, "guidelines": cxr_guidelines,
    }


def build_dermatology_tab():
    """Build the Dermatology analysis tab with advanced outputs."""
    with gr.TabItem("🔬 Dermatology", id="dermatology"):
        gr.HTML(UIComponents.info_card(
            "Skin Lesion Analysis",
            "Upload a dermatology image for AI-powered differential diagnosis using Derm Foundation "
            "embeddings, MedGemma ABCDE assessment, ensemble consensus, and lesion attention mapping."
        ))

        with gr.Row():
            with gr.Column(scale=1):
                derm_image = UIComponents.create_image_upload("Upload Skin Lesion Image")
                derm_context = UIComponents.create_context_input(
                    "Clinical Context (age, location, duration, symptoms...)"
                )

                with gr.Row():
                    derm_analyze_btn = gr.Button("🔍 Analyze Lesion", variant="primary", size="lg")
                    derm_report_btn = gr.Button("📄 Generate Report", variant="secondary", size="lg")
                    derm_clear_btn = gr.Button("🗑️ Clear", size="lg")

            with gr.Column(scale=1):
                derm_differentials = gr.Markdown(label="Differential Diagnoses", value="*Waiting for analysis...*")
                derm_analysis = UIComponents.create_output_panel("MedGemma + Ensemble Analysis")
                derm_risk = gr.Markdown(label="Risk Assessment", value="")
                derm_confidence = gr.Markdown(label="Confidence", value="")

        # Advanced outputs row
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🔥 Lesion Attention Map")
                derm_heatmap = gr.Image(label="Attention Heatmap", type="pil", interactive=False, height=350)
            with gr.Column(scale=1):
                gr.Markdown("### 📍 Annotated Lesion Regions")
                derm_annotated = gr.Image(label="Annotated ROIs", type="pil", interactive=False, height=350)

        with gr.Accordion("📋 Dermatology Guidelines & Recommendations", open=False):
            derm_guidelines = gr.Markdown(value="*Run analysis to see guideline recommendations...*")

    return {
        "image": derm_image, "context": derm_context,
        "analyze_btn": derm_analyze_btn, "report_btn": derm_report_btn, "clear_btn": derm_clear_btn,
        "differentials": derm_differentials, "analysis": derm_analysis,
        "risk": derm_risk, "confidence": derm_confidence,
        "heatmap": derm_heatmap, "annotated": derm_annotated, "guidelines": derm_guidelines,
    }


def build_pathology_tab():
    """Build the Pathology analysis tab with advanced outputs."""
    with gr.TabItem("🧬 Pathology", id="pathology"):
        gr.HTML(UIComponents.info_card(
            "Histopathology Analysis",
            "Upload a histopathology image for tissue classification, anomaly detection, "
            "ensemble fusion, and tissue attention mapping. Supports H&E and IHC stained slides."
        ))

        with gr.Row():
            with gr.Column(scale=1):
                path_image = UIComponents.create_image_upload("Upload Histopathology Image")

                path_magnification = gr.Radio(
                    label="Magnification",
                    choices=["10x", "20x", "40x"],
                    value="20x",
                )
                path_context = UIComponents.create_context_input(
                    "Clinical Context (organ, specimen type, clinical question...)"
                )

                with gr.Row():
                    path_analyze_btn = gr.Button("🔍 Analyze Tissue", variant="primary", size="lg")
                    path_report_btn = gr.Button("📄 Generate Report", variant="secondary", size="lg")
                    path_clear_btn = gr.Button("🗑️ Clear", size="lg")

            with gr.Column(scale=1):
                path_classification = gr.Markdown(label="Tissue Classification", value="*Waiting for analysis...*")
                path_analysis = UIComponents.create_output_panel("MedGemma + Ensemble Analysis")
                path_stain = gr.Markdown(label="Stain Detection", value="")
                path_confidence = gr.Markdown(label="Confidence", value="")

        # Advanced outputs row
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🔥 Tissue Attention Map")
                path_heatmap = gr.Image(label="Attention Heatmap", type="pil", interactive=False, height=350)
            with gr.Column(scale=1):
                gr.Markdown("### 📍 Annotated Tissue Regions")
                path_annotated = gr.Image(label="Annotated ROIs", type="pil", interactive=False, height=350)

        with gr.Accordion("📋 Pathology Guidelines & Recommendations", open=False):
            path_guidelines = gr.Markdown(value="*Run analysis to see guideline recommendations...*")

    return {
        "image": path_image, "magnification": path_magnification, "context": path_context,
        "analyze_btn": path_analyze_btn, "report_btn": path_report_btn, "clear_btn": path_clear_btn,
        "classification": path_classification, "analysis": path_analysis,
        "stain": path_stain, "confidence": path_confidence,
        "heatmap": path_heatmap, "annotated": path_annotated, "guidelines": path_guidelines,
    }


def build_qa_tab():
    """Build the Clinical Q&A tab."""
    with gr.TabItem("💬 Clinical Q&A", id="qa"):
        gr.HTML(UIComponents.info_card(
            "Medical Visual Question Answering",
            "Ask clinical questions about medical images or general medical topics. "
            "MedGemma provides evidence-based answers with multi-turn conversation support."
        ))

        with gr.Row():
            with gr.Column(scale=1):
                qa_image = gr.Image(
                    label="Medical Image (Optional)",
                    type="pil",
                    sources=["upload", "clipboard"],
                    height=300,
                )
                qa_question = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask a clinical question about the image or any medical topic...",
                    lines=3,
                )

                with gr.Row():
                    qa_ask_btn = gr.Button("🩺 Ask MedGemma", variant="primary", size="lg")
                    qa_clear_btn = gr.Button("🗑️ Clear Chat", size="lg")

                # Example questions
                gr.Markdown("### 💡 Example Questions")
                gr.Markdown(
                    "- *What are the most common causes of bilateral pleural effusions?*\n"
                    "- *How do I differentiate between transudate and exudate?*\n"
                    "- *What does the ABCDE criteria for melanoma assessment involve?*\n"
                    "- *What follow-up is recommended for a 6mm pulmonary nodule?*\n"
                    "- *Explain Light's criteria for pleural fluid analysis.*"
                )

            with gr.Column(scale=1):
                qa_answer = gr.Markdown(
                    label="MedGemma Response",
                    value="*Ask a question to begin...*",
                    elem_classes=["analysis-output"],
                )
                qa_history = gr.Markdown(label="Conversation History", value="")

    return {
        "image": qa_image, "question": qa_question,
        "ask_btn": qa_ask_btn, "clear_btn": qa_clear_btn,
        "answer": qa_answer, "history": qa_history,
    }


def build_export_tab():
    """Build the Report Export tab."""
    with gr.TabItem("📥 Export & Privacy", id="export"):
        gr.HTML(UIComponents.info_card(
            "Report Export & Privacy Dashboard",
            "Export your analysis reports in PDF, JSON, or Markdown format. "
            "Review privacy compliance status and audit logs."
        ))

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📄 Export Report\n\nExport the most recent analysis report:")
                export_format = gr.Radio(
                    label="Export Format",
                    choices=["PDF", "JSON", "Markdown"],
                    value="PDF",
                )
                export_btn = gr.Button("📥 Export Report", variant="primary", size="lg")
                export_status = gr.Markdown(value="")
                export_file = gr.File(label="Download Report", visible=True)

            with gr.Column(scale=1):
                gr.Markdown("### 🛡️ Privacy Dashboard")
                privacy_report = gr.Markdown(value="*Loading privacy status...*")
                refresh_privacy_btn = gr.Button("🔄 Refresh Privacy Status", size="sm")

    return {
        "format": export_format, "export_btn": export_btn,
        "status": export_status, "file": export_file,
        "privacy_report": privacy_report, "refresh_btn": refresh_privacy_btn,
    }
