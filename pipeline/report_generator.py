"""
MedVista AI — Structured Report Generator
============================================
Generates comprehensive clinical reports by combining MedGemma analysis
with foundation model findings into structured, exportable documents.
"""

import time
from datetime import datetime
from typing import Optional
from pathlib import Path

from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import REPORT_TEMPLATE


class ReportGenerator:
    """
    Generates structured clinical reports combining multiple model outputs.

    Report Sections:
    1. Header & Metadata
    2. Clinical Indication
    3. Technique / Image Quality
    4. Findings (from all models)
    5. Impression / Summary
    6. Recommendations
    7. Confidence Assessment
    8. Disclaimer
    """

    @staticmethod
    def generate(
        modality: str,
        medgemma_analysis: Optional[dict] = None,
        foundation_analysis: Optional[dict] = None,
        patient_context: str = "",
        image_stats: Optional[dict] = None,
    ) -> dict:
        """
        Generate a combined structured report.

        Args:
            modality: Clinical modality (radiology, dermatology, pathology)
            medgemma_analysis: Output from MedGemma engine
            foundation_analysis: Output from foundation model analyzer
            patient_context: Additional clinical context
            image_stats: Image statistics from preprocessor

        Returns:
            dict with report_markdown, report_data, and metadata
        """
        start_time = time.time()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        report_id = f"MEDVISTA-{datetime.now().strftime('%Y%m%d%H%M%S')}"

        sections = []

        # ── Header ──────────────────────────────────────
        sections.append(f"# {REPORT_TEMPLATE['header']}")
        sections.append(f"\n**Report ID:** {report_id}")
        sections.append(f"**Generated:** {timestamp}")
        sections.append(f"**Modality:** {modality.title()}")
        if patient_context:
            sections.append(f"**Clinical Context:** {patient_context}")
        sections.append("")

        # ── Disclaimer (prominent) ──────────────────────
        sections.append(f"> {REPORT_TEMPLATE['disclaimer']}")
        sections.append("")

        # ── Image Quality / Technique ───────────────────
        sections.append("## Image Quality & Technique\n")
        if image_stats:
            sections.append(f"- **Resolution:** {image_stats.get('width', 'N/A')}x{image_stats.get('height', 'N/A')}")
            sections.append(f"- **Channels:** {image_stats.get('channels', 'N/A')}")
            sections.append(f"- **Mean Intensity:** {image_stats.get('mean_intensity', 'N/A')}")

        if foundation_analysis and foundation_analysis.get("quality_assessment"):
            qa = foundation_analysis["quality_assessment"]
            if isinstance(qa, dict):
                sections.append(f"- **Technical Quality:** {qa.get('overall', 'N/A')}")
                sections.append(f"- **Exposure:** {qa.get('exposure_quality', 'N/A')}")
        sections.append("")

        # ── Foundation Model Findings ───────────────────
        sections.append("## Specialized Foundation Model Analysis\n")
        if foundation_analysis:
            model_name = foundation_analysis.get("model_used", "Unknown")
            sections.append(f"*Model: {model_name}*\n")

            # Derm differentials
            if "differentials" in foundation_analysis:
                sections.append("### Differential Diagnoses\n")
                sections.append("| Rank | Condition | Confidence | Urgency |")
                sections.append("|------|-----------|------------|---------|")
                for d in foundation_analysis["differentials"][:5]:
                    conf = f"{d['confidence']*100:.1f}%"
                    sections.append(f"| {d['rank']} | {d['condition']} | {conf} | {d['urgency']} |")
                sections.append("")

                if "risk_assessment" in foundation_analysis:
                    sections.append(f"**Risk Assessment:** {foundation_analysis['risk_assessment']}\n")

            # CXR findings
            if "findings" in foundation_analysis:
                sections.append("### Detected Findings\n")
                detected = [f for f in foundation_analysis["findings"] if f.get("detected")]
                if detected:
                    for f in detected:
                        conf = f"{f['confidence']*100:.1f}%"
                        sections.append(f"- **{f['finding']}** ({f['region']}) — Confidence: {conf}, Severity: {f['severity']}")
                else:
                    sections.append("- No significant abnormalities detected by foundation model screening\n")
                sections.append("")

            # Pathology classification
            if "tissue_classification" in foundation_analysis:
                sections.append("### Tissue Classification\n")
                for tc in foundation_analysis["tissue_classification"][:3]:
                    conf = f"{tc['confidence']*100:.1f}%"
                    sections.append(f"- **{tc['tissue_type']}** ({tc['category']}) — {conf}")
                sections.append("")

                if "anomalies" in foundation_analysis:
                    detected_anomalies = [a for a in foundation_analysis["anomalies"] if a["detected"]]
                    if detected_anomalies:
                        sections.append("### ⚠️ Anomalies Detected\n")
                        for a in detected_anomalies:
                            sections.append(f"- **{a['finding']}** — Score: {a['score']:.3f}")
                        sections.append("")

            # Longitudinal comparison
            if foundation_analysis.get("longitudinal_comparison"):
                lc = foundation_analysis["longitudinal_comparison"]
                sections.append("### Longitudinal Comparison\n")
                sections.append(f"- **Assessment:** {lc.get('assessment', 'N/A')}")
                sections.append(f"- **Similarity:** {lc.get('embedding_similarity', 'N/A')}")
                sections.append("")
        else:
            sections.append("*Foundation model analysis not available*\n")

        # ── MedGemma Analysis ───────────────────────────
        sections.append("## AI-Powered Comprehensive Analysis\n")
        if medgemma_analysis:
            model_name = medgemma_analysis.get("model_used", "Unknown")
            sections.append(f"*Model: {model_name}*\n")
            sections.append(medgemma_analysis.get("analysis", "Analysis not available"))
            sections.append("")
        else:
            sections.append("*MedGemma analysis not available*\n")

        # ── Footer ──────────────────────────────────────
        sections.append("---")
        sections.append(f"*{REPORT_TEMPLATE['footer']}*")

        # Compile
        report_markdown = "\n".join(sections)
        elapsed = time.time() - start_time

        return {
            "report_markdown": report_markdown,
            "report_id": report_id,
            "timestamp": timestamp,
            "modality": modality,
            "generation_time": f"{elapsed:.2f}s",
            "sections_count": len(sections),
        }

    @staticmethod
    def generate_summary(report_data: dict) -> str:
        """Generate a brief one-paragraph summary of the report."""
        return (
            f"**Report {report_data['report_id']}** — {report_data['modality'].title()} analysis "
            f"generated at {report_data['timestamp']}. "
            f"Report contains {report_data['sections_count']} sections. "
            f"Generation time: {report_data['generation_time']}."
        )
