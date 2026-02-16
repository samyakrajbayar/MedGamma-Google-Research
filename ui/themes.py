"""
MedVista AI — Custom Gradio Theme
====================================
Professional medical-grade theme with a carefully curated color palette,
typography, and component styling for clinical applications.
"""

import gradio as gr


class MedVistaTheme(gr.themes.Soft):
    """
    Custom premium theme for MedVista AI.

    Design principles:
    - Clinical professionalism with modern aesthetics
    - High contrast for readability in clinical settings
    - Calming medical blue/teal palette
    - Clear visual hierarchy
    - Accessible color choices
    """

    def __init__(self):
        super().__init__(
            primary_hue=gr.themes.Color(
                c50="#EFF6FF",
                c100="#DBEAFE",
                c200="#BFDBFE",
                c300="#93C5FD",
                c400="#60A5FA",
                c500="#3B82F6",
                c600="#2563EB",
                c700="#1D4ED8",
                c800="#1E40AF",
                c900="#1E3A8A",
                c950="#172554",
                name="medical_blue",
            ),
            secondary_hue=gr.themes.Color(
                c50="#F0FDFA",
                c100="#CCFBF1",
                c200="#99F6E4",
                c300="#5EEAD4",
                c400="#2DD4BF",
                c500="#14B8A6",
                c600="#0D9488",
                c700="#0F766E",
                c800="#115E59",
                c900="#134E4A",
                c950="#042F2E",
                name="teal",
            ),
            neutral_hue=gr.themes.Color(
                c50="#F8FAFC",
                c100="#F1F5F9",
                c200="#E2E8F0",
                c300="#CBD5E1",
                c400="#94A3B8",
                c500="#64748B",
                c600="#475569",
                c700="#334155",
                c800="#1E293B",
                c900="#0F172A",
                c950="#020617",
                name="slate",
            ),
            font=gr.themes.GoogleFont("Inter"),
            font_mono=gr.themes.GoogleFont("JetBrains Mono"),
        )

        # Apply custom styling
        self.set(
            # Layout
            body_background_fill="linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F172A 100%)",
            body_background_fill_dark="linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F172A 100%)",

            # Blocks
            block_background_fill="#1E293B",
            block_background_fill_dark="#1E293B",
            block_border_color="#334155",
            block_border_width="1px",
            block_label_background_fill="#2563EB",
            block_label_text_color="white",
            block_shadow="0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -2px rgba(0, 0, 0, 0.2)",
            block_title_text_color="#E2E8F0",

            # Buttons
            button_primary_background_fill="linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%)",
            button_primary_background_fill_hover="linear-gradient(135deg, #3B82F6 0%, #2563EB 100%)",
            button_primary_text_color="white",
            button_primary_shadow="0 4px 12px rgba(37, 99, 235, 0.4)",
            button_secondary_background_fill="#334155",
            button_secondary_background_fill_hover="#475569",
            button_secondary_text_color="#E2E8F0",

            # Inputs
            input_background_fill="#0F172A",
            input_background_fill_dark="#0F172A",
            input_border_color="#334155",
            input_border_color_focus="#2563EB",
            input_shadow="0 1px 3px rgba(0, 0, 0, 0.2)",

            # Text
            body_text_color="#E2E8F0",
            body_text_color_dark="#E2E8F0",
            body_text_color_subdued="#94A3B8",

            # Borders & Radius
            border_color_primary="#334155",
            radius_size=gr.themes.sizes.radius_md,
            shadow_spread="4px",

            # Spacing
            layout_gap=gr.themes.sizes.spacing_lg,
        )


def get_custom_css() -> str:
    """Return custom CSS for additional styling beyond Gradio theme."""
    return """
    /* ─── Global Overrides ─── */
    .gradio-container {
        max-width: 1400px !important;
        margin: 0 auto !important;
    }

    /* ─── Header Styling ─── */
    .app-header {
        text-align: center;
        padding: 1.5rem 0;
        margin-bottom: 1rem;
        border-bottom: 2px solid #2563EB;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.1) 0%, rgba(20, 184, 166, 0.05) 100%);
        border-radius: 12px;
    }

    .app-header h1 {
        font-size: 2rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #60A5FA 0%, #2DD4BF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem !important;
    }

    .app-header p {
        color: #94A3B8 !important;
        font-size: 1rem;
    }

    /* ─── Tab Styling ─── */
    .tab-nav button {
        font-weight: 600 !important;
        padding: 0.75rem 1.5rem !important;
        border-radius: 8px 8px 0 0 !important;
        transition: all 0.2s ease !important;
    }

    .tab-nav button.selected {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: white !important;
        border-bottom: 3px solid #60A5FA !important;
    }

    /* ─── Analysis Output ─── */
    .analysis-output {
        background: rgba(15, 23, 42, 0.8) !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 1rem !important;
    }

    .analysis-output h2, .analysis-output h3 {
        color: #60A5FA !important;
    }

    /* ─── Status Badges ─── */
    .model-status {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .status-loaded { background: rgba(16, 185, 129, 0.15); color: #10B981; border: 1px solid rgba(16, 185, 129, 0.3); }
    .status-demo { background: rgba(245, 158, 11, 0.15); color: #F59E0B; border: 1px solid rgba(245, 158, 11, 0.3); }
    .status-error { background: rgba(239, 68, 68, 0.15); color: #EF4444; border: 1px solid rgba(239, 68, 68, 0.3); }

    /* ─── Confidence Bar ─── */
    .confidence-bar {
        height: 12px;
        border-radius: 6px;
        background: #1E293B;
        overflow: hidden;
        margin: 8px 0;
    }

    .confidence-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.5s ease;
    }

    /* ─── Card Styling ─── */
    .info-card {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(20, 184, 166, 0.04) 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.25rem;
        margin: 0.5rem 0;
    }

    /* ─── Disclaimer Box ─── */
    .disclaimer-box {
        background: rgba(245, 158, 11, 0.08) !important;
        border: 1px solid rgba(245, 158, 11, 0.25) !important;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }

    /* ─── Footer ─── */
    .app-footer {
        text-align: center;
        padding: 1rem 0;
        margin-top: 1rem;
        border-top: 1px solid #334155;
        color: #64748B;
        font-size: 0.85rem;
    }

    /* ─── Animations ─── */
    @keyframes pulse-glow {
        0%, 100% { box-shadow: 0 0 8px rgba(37, 99, 235, 0.3); }
        50% { box-shadow: 0 0 20px rgba(37, 99, 235, 0.6); }
    }

    .analyzing {
        animation: pulse-glow 2s infinite;
    }

    /* ─── Image Upload Area ─── */
    .image-upload-area {
        border: 2px dashed #334155 !important;
        border-radius: 12px !important;
        background: rgba(15, 23, 42, 0.5) !important;
        transition: border-color 0.3s ease !important;
    }

    .image-upload-area:hover {
        border-color: #2563EB !important;
    }

    /* ─── Scrollbar ─── */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: #0F172A; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #475569; }
    """
