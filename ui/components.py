"""
MedVista AI — Reusable UI Components
=======================================
Shared Gradio components for consistent UI across all tabs.
"""

import gradio as gr


class UIComponents:
    """Factory for reusable Gradio UI components."""

    @staticmethod
    def header() -> str:
        """Return the app header HTML."""
        return """
        <div class="app-header">
            <h1>🏥 MedVista AI</h1>
            <p>Multi-Modal Medical Image Analysis Platform</p>
            <p style="font-size: 0.85rem; color: #64748B;">
                Powered by Google MedGemma & HAI-DEF Foundation Models
            </p>
        </div>
        """

    @staticmethod
    def disclaimer() -> str:
        """Return the disclaimer HTML."""
        return """
        <div class="disclaimer-box">
            <p style="margin: 0; color: #F59E0B;">
                ⚠️ <strong>IMPORTANT DISCLAIMER:</strong> MedVista AI is a research and educational
                tool only. It is NOT a substitute for professional medical diagnosis. All findings
                must be verified by qualified healthcare professionals. Never make clinical
                decisions based solely on AI analysis.
            </p>
        </div>
        """

    @staticmethod
    def footer() -> str:
        """Return the app footer HTML."""
        return """
        <div class="app-footer">
            <p>🏥 MedVista AI v1.0.0 | Powered by <strong>Google MedGemma</strong> & <strong>HAI-DEF</strong></p>
            <p>Built for the MedGemma Impact Challenge | Privacy-First • On-Premise • Open Source</p>
        </div>
        """

    @staticmethod
    def model_status_badge(model_name: str, is_loaded: bool, is_demo: bool = False) -> str:
        """Generate a model status badge."""
        if is_loaded:
            return f'<span class="model-status status-loaded">✅ {model_name}: Loaded</span>'
        elif is_demo:
            return f'<span class="model-status status-demo">🔶 {model_name}: Demo Mode</span>'
        else:
            return f'<span class="model-status status-error">❌ {model_name}: Not Available</span>'

    @staticmethod
    def info_card(title: str, content: str) -> str:
        """Generate an info card HTML."""
        return f"""
        <div class="info-card">
            <h3 style="color: #60A5FA; margin-top: 0;">{title}</h3>
            <p style="color: #CBD5E1; margin-bottom: 0;">{content}</p>
        </div>
        """

    @staticmethod
    def create_image_upload(label: str = "Upload Medical Image") -> gr.Image:
        """Create a standardized image upload component."""
        return gr.Image(
            label=label,
            type="pil",
            sources=["upload", "clipboard"],
            height=350,
            elem_classes=["image-upload-area"],
        )

    @staticmethod
    def create_output_panel(label: str = "Analysis Results") -> gr.Markdown:
        """Create a standardized output panel."""
        return gr.Markdown(
            value="*Upload an image to begin analysis...*",
            label=label,
            elem_classes=["analysis-output"],
        )

    @staticmethod
    def create_context_input(label: str = "Clinical Context (Optional)") -> gr.Textbox:
        """Create a clinical context input."""
        return gr.Textbox(
            label=label,
            placeholder="Enter any relevant clinical history, symptoms, or patient demographics...",
            lines=3,
            max_lines=5,
        )
