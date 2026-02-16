"""
MedVista AI — Confidence Engine
================================
Provides uncertainty quantification, confidence calibration,
and visual confidence indicators for model outputs.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from loguru import logger


@dataclass
class ConfidenceResult:
    """Structured confidence assessment result."""
    overall_score: float
    level: str  # HIGH, MODERATE, LOW, VERY_LOW
    color: str  # Hex color for UI
    emoji: str
    explanation: str
    factors: list


class ConfidenceEngine:
    """
    Provides calibrated confidence scoring for MedVista AI outputs.

    Combines multiple signals:
    - Foundation model embedding distances
    - MedGemma generation quality metrics
    - Image quality scores
    - Clinical context availability
    """

    # Threshold configuration
    THRESHOLDS = {
        "HIGH": {"min": 0.75, "color": "#10B981", "emoji": "🟢"},
        "MODERATE": {"min": 0.50, "color": "#F59E0B", "emoji": "🟡"},
        "LOW": {"min": 0.25, "color": "#EF4444", "emoji": "🟠"},
        "VERY_LOW": {"min": 0.0, "color": "#DC2626", "emoji": "🔴"},
    }

    @staticmethod
    def assess(
        foundation_results: Optional[dict] = None,
        medgemma_results: Optional[dict] = None,
        image_quality: Optional[dict] = None,
        has_clinical_context: bool = False,
    ) -> ConfidenceResult:
        """
        Compute overall confidence for an analysis session.

        Args:
            foundation_results: Output from foundation model analyzer
            medgemma_results: Output from MedGemma engine
            image_quality: Image quality assessment dict
            has_clinical_context: Whether clinical context was provided

        Returns:
            ConfidenceResult with computed score and metadata
        """
        factors = []
        scores = []

        # Factor 1: Foundation model analysis quality
        if foundation_results:
            status = foundation_results.get("status", "unknown")
            if status == "success":
                scores.append(0.85)
                factors.append("✅ Foundation model analysis completed successfully")
            elif status == "demo":
                scores.append(0.30)
                factors.append("⚠️ Foundation model running in demo mode")
            else:
                scores.append(0.15)
                factors.append("❌ Foundation model analysis encountered errors")

            # Check top differential confidence (for derm)
            if "differentials" in foundation_results:
                top_conf = foundation_results["differentials"][0]["confidence"] if foundation_results["differentials"] else 0
                scores.append(min(top_conf * 1.5, 1.0))
                factors.append(f"📊 Top differential confidence: {top_conf*100:.1f}%")

        # Factor 2: MedGemma analysis quality
        if medgemma_results:
            status = medgemma_results.get("status", "unknown")
            if status == "success":
                analysis_len = len(medgemma_results.get("analysis", ""))
                quality = min(analysis_len / 500, 1.0)  # Longer = more detailed
                scores.append(quality * 0.9)
                factors.append(f"✅ MedGemma analysis: {analysis_len} chars")
            elif status == "demo":
                scores.append(0.25)
                factors.append("⚠️ MedGemma running in demo mode")
            else:
                scores.append(0.10)
                factors.append("❌ MedGemma analysis failed")

        # Factor 3: Image quality
        if image_quality:
            q_score = image_quality.get("quality_score", 0.5)
            scores.append(q_score)
            factors.append(f"📷 Image quality score: {q_score:.2f}")

        # Factor 4: Clinical context bonus
        if has_clinical_context:
            scores.append(0.80)
            factors.append("📋 Clinical context provided — improves accuracy")
        else:
            scores.append(0.50)
            factors.append("📋 No clinical context — accuracy may be limited")

        # Compute weighted average
        if scores:
            overall = float(np.mean(scores))
        else:
            overall = 0.0

        # Determine level
        level, config = ConfidenceEngine._get_level(overall)

        explanation = ConfidenceEngine._build_explanation(level, factors)

        return ConfidenceResult(
            overall_score=round(overall, 3),
            level=level,
            color=config["color"],
            emoji=config["emoji"],
            explanation=explanation,
            factors=factors,
        )

    @staticmethod
    def _get_level(score: float) -> tuple:
        """Determine confidence level from score."""
        for level, config in ConfidenceEngine.THRESHOLDS.items():
            if score >= config["min"]:
                return level, config
        return "VERY_LOW", ConfidenceEngine.THRESHOLDS["VERY_LOW"]

    @staticmethod
    def _build_explanation(level: str, factors: list) -> str:
        """Build a human-readable explanation of the confidence level."""
        explanations = {
            "HIGH": "Analysis has high confidence. Multiple model signals align with strong evidence.",
            "MODERATE": "Analysis has moderate confidence. Results are suggestive but should be verified.",
            "LOW": "Analysis has low confidence. Results should be interpreted with caution.",
            "VERY_LOW": "Analysis has very low confidence. Models may be running in demo mode or image quality is poor.",
        }
        return explanations.get(level, "Unknown confidence level")

    @staticmethod
    def format_confidence_badge(result: ConfidenceResult) -> str:
        """Format a confidence badge for display in markdown."""
        bar_filled = int(result.overall_score * 10)
        bar_empty = 10 - bar_filled
        bar = "█" * bar_filled + "░" * bar_empty

        lines = [
            f"### {result.emoji} Confidence: {result.level} ({result.overall_score*100:.0f}%)\n",
            f"```\n[{bar}] {result.overall_score*100:.0f}%\n```\n",
            f"**Assessment:** {result.explanation}\n",
            "**Contributing Factors:**",
        ]

        for factor in result.factors:
            lines.append(f"- {factor}")

        return "\n".join(lines)
