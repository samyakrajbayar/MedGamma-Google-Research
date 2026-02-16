"""
MedVista AI — Ensemble Fusion Engine
======================================
Multi-model ensemble that cross-validates and fuses outputs from
MedGemma + Foundation models to produce higher-confidence outputs.

Key capabilities:
- Weighted evidence fusion across model outputs
- Cross-validation between foundation embeddings and MedGemma text analysis
- Disagreement detection and flagging
- Ensemble confidence calibration
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


@dataclass
class EnsembleVote:
    """Represents a single model's vote in the ensemble."""
    model_name: str
    finding: str
    confidence: float
    raw_output: dict = field(default_factory=dict)


@dataclass
class EnsembleResult:
    """Aggregated result from ensemble fusion."""
    consensus_findings: List[Dict]
    agreement_score: float  # 0-1: how much models agree
    disagreements: List[str]
    fused_confidence: float
    model_contributions: Dict[str, float]  # model → weight
    fusion_explanation: str
    processing_time: float


class EnsembleFusionEngine:
    """
    Multi-model ensemble fusion engine.

    Fusion Strategy:
    1. Collect outputs from Foundation model + MedGemma
    2. Extract structured findings from each
    3. Cross-validate findings across models
    4. Weight by model reliability per modality
    5. Generate fused consensus with disagreement flags

    Weighting:
    - Foundation models have higher weight for their specialty domain
    - MedGemma has higher weight for nuanced interpretation
    - Agreement between models boosts confidence
    """

    # Per-modality model reliability weights
    MODALITY_WEIGHTS = {
        "radiology": {
            "cxr_foundation": 0.55,
            "medgemma": 0.45,
        },
        "dermatology": {
            "derm_foundation": 0.50,
            "medgemma": 0.50,
        },
        "pathology": {
            "path_foundation": 0.55,
            "medgemma": 0.45,
        },
    }

    # Known finding categories per modality
    FINDING_CATEGORIES = {
        "radiology": [
            "cardiomegaly", "pleural_effusion", "pneumonia", "pneumothorax",
            "atelectasis", "consolidation", "edema", "nodule", "mass",
            "rib_fracture", "mediastinal_widening", "hilar_lymphadenopathy",
            "fibrosis", "calcification", "normal",
        ],
        "dermatology": [
            "melanoma", "basal_cell_carcinoma", "squamous_cell_carcinoma",
            "actinic_keratosis", "seborrheic_keratosis", "dermatofibroma",
            "nevus", "vascular_lesion", "benign_keratosis", "dermatitis",
            "psoriasis", "fungal_infection", "normal",
        ],
        "pathology": [
            "malignant", "pre_malignant", "benign", "inflammatory",
            "necrotic", "fibrotic", "normal_tissue", "artifact",
        ],
    }

    @staticmethod
    def fuse(
        modality: str,
        foundation_results: Optional[dict] = None,
        medgemma_results: Optional[dict] = None,
    ) -> EnsembleResult:
        """
        Fuse outputs from multiple models into a consensus result.

        Args:
            modality: Clinical modality (radiology, dermatology, pathology)
            foundation_results: Output from the domain-specific foundation model
            medgemma_results: Output from MedGemma multimodal engine

        Returns:
            EnsembleResult with consensus findings and agreement metrics
        """
        start = time.time()
        logger.info(f"Ensemble fusion for {modality}")

        weights = EnsembleFusionEngine.MODALITY_WEIGHTS.get(
            modality, {"foundation": 0.5, "medgemma": 0.5}
        )

        # Collect votes from each model
        foundation_votes = EnsembleFusionEngine._extract_votes(
            "foundation", foundation_results, modality
        )
        medgemma_votes = EnsembleFusionEngine._extract_votes(
            "medgemma", medgemma_results, modality
        )

        all_votes = foundation_votes + medgemma_votes

        # Group votes by finding category
        finding_groups = {}
        for vote in all_votes:
            category = vote.finding.lower().replace(" ", "_")
            if category not in finding_groups:
                finding_groups[category] = []
            finding_groups[category].append(vote)

        # Apply weighted fusion
        consensus = []
        disagreements = []

        for category, votes in finding_groups.items():
            models_voting = {v.model_name for v in votes}
            confidences = [v.confidence for v in votes]

            # Weighted confidence
            weighted_conf = 0.0
            total_weight = 0.0
            for v in votes:
                w = weights.get(v.model_name, 0.5)
                weighted_conf += v.confidence * w
                total_weight += w

            fused_conf = weighted_conf / total_weight if total_weight > 0 else 0.0

            # Agreement check
            if len(models_voting) > 1:
                # Multiple models agree — boost confidence
                agreement_boost = 1.15
                fused_conf = min(fused_conf * agreement_boost, 1.0)
                status = "AGREED"
            elif len(all_votes) > 1:
                # Only one model detected this — flag disagreement
                status = "SINGLE_MODEL"
                disagreements.append(
                    f"⚠️ '{category}' detected only by {list(models_voting)[0]} "
                    f"(confidence: {max(confidences)*100:.0f}%)"
                )
            else:
                status = "SOLO"

            consensus.append({
                "finding": category,
                "fused_confidence": round(fused_conf, 3),
                "models_agreeing": list(models_voting),
                "status": status,
                "individual_confidences": {
                    v.model_name: round(v.confidence, 3) for v in votes
                },
            })

        # Sort by confidence
        consensus.sort(key=lambda x: x["fused_confidence"], reverse=True)

        # Calculate overall agreement
        if len(consensus) > 0:
            agreed = sum(1 for c in consensus if c["status"] == "AGREED")
            agreement_score = agreed / len(consensus)
        else:
            agreement_score = 0.0

        # Overall fused confidence
        if consensus:
            fused_confidence = np.mean([c["fused_confidence"] for c in consensus[:3]])
        else:
            fused_confidence = 0.0

        # Model contributions
        model_contributions = {}
        for vote in all_votes:
            if vote.model_name not in model_contributions:
                model_contributions[vote.model_name] = 0
            model_contributions[vote.model_name] += 1

        # Generate explanation
        explanation = EnsembleFusionEngine._generate_explanation(
            consensus, agreement_score, disagreements, modality
        )

        processing_time = time.time() - start

        return EnsembleResult(
            consensus_findings=consensus,
            agreement_score=round(agreement_score, 3),
            disagreements=disagreements,
            fused_confidence=round(float(fused_confidence), 3),
            model_contributions=model_contributions,
            fusion_explanation=explanation,
            processing_time=processing_time,
        )

    @staticmethod
    def _extract_votes(
        model_type: str, results: Optional[dict], modality: str
    ) -> List[EnsembleVote]:
        """Extract structured finding votes from model output."""
        votes = []

        if not results:
            return votes

        model_name = model_type
        if model_type == "foundation":
            model_name = f"{modality.split('_')[0]}_foundation" if "_" in modality else f"{modality}_foundation"
            if modality == "radiology":
                model_name = "cxr_foundation"
            elif modality == "dermatology":
                model_name = "derm_foundation"
            elif modality == "pathology":
                model_name = "path_foundation"

        # Extract from differentials (derm/path style)
        if "differentials" in results:
            for d in results["differentials"]:
                votes.append(EnsembleVote(
                    model_name=model_name,
                    finding=d.get("condition", d.get("finding", "unknown")),
                    confidence=d.get("confidence", 0.5),
                    raw_output=d,
                ))

        # Extract from findings (CXR style)
        if "findings" in results and isinstance(results["findings"], list):
            for f in results["findings"]:
                if isinstance(f, dict):
                    votes.append(EnsembleVote(
                        model_name=model_name,
                        finding=f.get("finding", "unknown"),
                        confidence=f.get("probability", f.get("confidence", 0.5)),
                        raw_output=f,
                    ))
                elif isinstance(f, str):
                    votes.append(EnsembleVote(
                        model_name=model_name,
                        finding=f,
                        confidence=0.5,
                    ))

        # Extract from tissue classification (path style)
        if "tissue_classification" in results:
            tc = results["tissue_classification"]
            if isinstance(tc, dict):
                for label, conf in tc.items():
                    if isinstance(conf, (int, float)):
                        votes.append(EnsembleVote(
                            model_name=model_name,
                            finding=label,
                            confidence=float(conf),
                        ))

        # Extract from MedGemma text analysis
        if model_type == "medgemma" and "analysis" in results:
            text = results["analysis"].lower()
            categories = EnsembleFusionEngine.FINDING_CATEGORIES.get(modality, [])
            for cat in categories:
                readable = cat.replace("_", " ")
                if readable in text:
                    # Estimate confidence from text context
                    if any(w in text for w in ["consistent with", "suggestive of", "likely"]):
                        conf = 0.70
                    elif any(w in text for w in ["possible", "cannot exclude"]):
                        conf = 0.45
                    elif any(w in text for w in ["no evidence", "no significant", "unremarkable"]):
                        conf = 0.10
                    else:
                        conf = 0.55

                    votes.append(EnsembleVote(
                        model_name="medgemma",
                        finding=cat,
                        confidence=conf,
                    ))

        return votes

    @staticmethod
    def _generate_explanation(
        consensus: list, agreement: float, disagreements: list, modality: str
    ) -> str:
        """Generate human-readable fusion explanation."""
        lines = [f"### 🔗 Ensemble Fusion Results — {modality.title()}\n"]

        if agreement >= 0.75:
            lines.append("**Strong consensus** — Foundation model and MedGemma largely agree.\n")
        elif agreement >= 0.5:
            lines.append("**Moderate consensus** — Some agreement between models with minor divergences.\n")
        else:
            lines.append("**Weak consensus** — Models show significant disagreement. Manual review strongly recommended.\n")

        if consensus:
            lines.append("**Top Findings:**\n")
            for i, c in enumerate(consensus[:5], 1):
                models = ", ".join(c["models_agreeing"])
                status_icon = "✅" if c["status"] == "AGREED" else "⚠️"
                lines.append(
                    f"{i}. {status_icon} **{c['finding'].replace('_', ' ').title()}** — "
                    f"{c['fused_confidence']*100:.0f}% (from: {models})"
                )

        if disagreements:
            lines.append("\n**Disagreements:**\n")
            for d in disagreements:
                lines.append(f"- {d}")

        return "\n".join(lines)

    @staticmethod
    def format_results(result: EnsembleResult) -> str:
        """Format ensemble results as markdown for UI display."""
        lines = [result.fusion_explanation, ""]

        # Agreement bar
        bar_filled = int(result.agreement_score * 10)
        bar_empty = 10 - bar_filled
        bar = "█" * bar_filled + "░" * bar_empty
        lines.append(f"\n**Model Agreement:** [{bar}] {result.agreement_score*100:.0f}%")
        lines.append(f"**Fused Confidence:** {result.fused_confidence*100:.0f}%")
        lines.append(f"**Processing Time:** {result.processing_time*1000:.0f}ms")

        return "\n".join(lines)
