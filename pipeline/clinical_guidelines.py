"""
MedVista AI — Clinical Guidelines Engine
==========================================
Maps AI findings to evidence-based clinical guidelines and
generates structured follow-up recommendations.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from loguru import logger


@dataclass
class Guideline:
    """Represents a clinical guideline recommendation."""
    title: str
    source: str
    year: int
    recommendation: str
    urgency: str  # ROUTINE, URGENT, EMERGENT
    follow_up_actions: List[str]
    evidence_level: str  # A, B, C, D
    reference_url: str = ""


@dataclass
class GuidelineMatch:
    """Result of matching a finding to clinical guidelines."""
    finding: str
    matched_guidelines: List[Guideline]
    risk_level: str
    triage_priority: int  # 1 (highest) to 5 (lowest)
    summary: str


class ClinicalGuidelinesEngine:
    """Evidence-based clinical guidelines engine."""

    RADIOLOGY_GUIDELINES = {
        "cardiomegaly": Guideline(
            title="Cardiomegaly Assessment", source="ACC/AHA", year=2022,
            recommendation="CTR >0.5 suggests cardiomegaly. Consider echo for functional assessment.",
            urgency="URGENT",
            follow_up_actions=["Order echocardiogram", "Check BNP/NT-proBNP", "Assess volume status"],
            evidence_level="A",
        ),
        "pneumonia": Guideline(
            title="CAP Management", source="ATS/IDSA", year=2019,
            recommendation="CXR consolidation with clinical presentation. Apply CURB-65. Start empiric therapy.",
            urgency="URGENT",
            follow_up_actions=["Calculate CURB-65", "Start empiric antibiotics <4hrs", "Blood cultures x2", "Follow-up CXR 6-8 weeks"],
            evidence_level="A",
        ),
        "pleural_effusion": Guideline(
            title="Pleural Effusion Workup", source="BTS", year=2023,
            recommendation="If >10mm on decubitus, consider diagnostic thoracentesis. Apply Light's criteria.",
            urgency="URGENT",
            follow_up_actions=["Lateral decubitus CXR or US", "Diagnostic thoracentesis", "Light's criteria analysis"],
            evidence_level="B",
        ),
        "pneumothorax": Guideline(
            title="Pneumothorax Management", source="BTS/ACCP", year=2023,
            recommendation="CRITICAL: Assess size and stability. Tension PTX: immediate needle decompression.",
            urgency="EMERGENT",
            follow_up_actions=["Assess vitals/SpO2", "Size: >2cm at hilum = large", "Chest tube if large/symptomatic"],
            evidence_level="A",
        ),
        "nodule": Guideline(
            title="Pulmonary Nodule Follow-up", source="Fleischner Society", year=2017,
            recommendation="Apply Fleischner guidelines based on size, morphology, and risk factors.",
            urgency="ROUTINE",
            follow_up_actions=["<6mm low risk: no follow-up", "6-8mm: CT 6-12mo", ">8mm: CT 3mo, PET/CT, or biopsy"],
            evidence_level="B",
        ),
        "normal": Guideline(
            title="Normal CXR", source="ACR", year=2023,
            recommendation="No acute cardiopulmonary abnormality.",
            urgency="ROUTINE", follow_up_actions=["Routine clinical follow-up"], evidence_level="A",
        ),
    }

    DERMATOLOGY_GUIDELINES = {
        "melanoma": Guideline(
            title="Melanoma Protocol", source="AAD/NCCN", year=2024,
            recommendation="CRITICAL: Suspicious for melanoma. Urgent excisional biopsy with 1-3mm margins.",
            urgency="EMERGENT",
            follow_up_actions=["URGENT derm referral <2 weeks", "Excisional biopsy", "If confirmed: AJCC staging", "SLNB if >0.8mm Breslow"],
            evidence_level="A",
        ),
        "basal_cell_carcinoma": Guideline(
            title="BCC Management", source="AAD/NCCN", year=2024,
            recommendation="Features consistent with BCC. Excellent prognosis. Treatment by location/subtype.",
            urgency="URGENT",
            follow_up_actions=["Biopsy for confirmation", "Mohs surgery for face/high-risk", "Standard excision 4mm margins"],
            evidence_level="A",
        ),
        "nevus": Guideline(
            title="Melanocytic Nevus Monitoring", source="AAD", year=2023,
            recommendation="Benign melanocytic nevus. Monitor with ABCDE criteria.",
            urgency="ROUTINE",
            follow_up_actions=["Document with photography", "Teach ABCDE self-exam", "Annual skin exam if >50 nevi"],
            evidence_level="B",
        ),
    }

    PATHOLOGY_GUIDELINES = {
        "malignant": Guideline(
            title="Malignant Tissue — Oncology Protocol", source="CAP/NCCN", year=2024,
            recommendation="CRITICAL: Malignancy detected. Synoptic reporting, molecular testing, staging required.",
            urgency="EMERGENT",
            follow_up_actions=["CAP synoptic template", "IHC panel", "NGS molecular testing", "Tumor board", "AJCC staging"],
            evidence_level="A",
        ),
        "pre_malignant": Guideline(
            title="Pre-Malignant Surveillance", source="CAP", year=2023,
            recommendation="Dysplasia detected. Grade low vs high. High-grade may warrant treatment as CIS.",
            urgency="URGENT",
            follow_up_actions=["Grade dysplasia", "Ki-67/p53 IHC", "Repeat biopsy if high-grade"],
            evidence_level="B",
        ),
        "benign": Guideline(
            title="Benign Tissue", source="CAP", year=2023,
            recommendation="Benign tissue. Report findings and correlate clinically.",
            urgency="ROUTINE",
            follow_up_actions=["Complete path report", "Clinical correlation"],
            evidence_level="A",
        ),
    }

    @staticmethod
    def match_findings(findings: List[str], modality: str) -> List[GuidelineMatch]:
        """Match findings to clinical guidelines."""
        db = {"radiology": ClinicalGuidelinesEngine.RADIOLOGY_GUIDELINES,
              "dermatology": ClinicalGuidelinesEngine.DERMATOLOGY_GUIDELINES,
              "pathology": ClinicalGuidelinesEngine.PATHOLOGY_GUIDELINES}.get(modality, {})

        matches = []
        for finding in findings:
            key = finding.lower().replace(" ", "_").replace("-", "_")
            if key in db:
                g = db[key]
                risk = {"EMERGENT": "CRITICAL", "URGENT": "HIGH", "ROUTINE": "LOW"}.get(g.urgency, "MODERATE")
                priority = {"EMERGENT": 1, "URGENT": 2, "ROUTINE": 4}.get(g.urgency, 3)
                matches.append(GuidelineMatch(finding=finding, matched_guidelines=[g],
                    risk_level=risk, triage_priority=priority, summary=g.recommendation))
            else:
                matches.append(GuidelineMatch(finding=finding, matched_guidelines=[],
                    risk_level="MODERATE", triage_priority=3,
                    summary=f"Finding '{finding}' detected. Clinical correlation recommended."))

        matches.sort(key=lambda m: m.triage_priority)
        return matches

    @staticmethod
    def format_guidelines(matches: List[GuidelineMatch]) -> str:
        """Format guideline matches as markdown."""
        if not matches:
            return "*No guideline matches found.*"

        icons = {"CRITICAL": "🔴", "HIGH": "🟠", "MODERATE": "🟡", "LOW": "🟢"}
        lines = ["### 📋 Clinical Guidelines & Recommendations\n"]

        for match in matches:
            icon = icons.get(match.risk_level, "⚪")
            lines.append(f"#### {icon} {match.finding.replace('_', ' ').title()}")
            lines.append(f"**Risk:** {match.risk_level} | **Priority:** P{match.triage_priority}\n")
            lines.append(f"{match.summary}\n")
            if match.matched_guidelines:
                g = match.matched_guidelines[0]
                lines.append(f"**Source:** {g.source} ({g.year}) | Evidence: {g.evidence_level}")
                if g.follow_up_actions:
                    lines.append("\n**Actions:**")
                    for a in g.follow_up_actions:
                        lines.append(f"- {a}")
            lines.append("\n---\n")
        return "\n".join(lines)

    @staticmethod
    def get_triage_summary(matches: List[GuidelineMatch]) -> str:
        """Generate triage summary."""
        if not matches:
            return "No findings to triage."
        parts = []
        for level, icon in [("CRITICAL", "🔴"), ("HIGH", "🟠"), ("MODERATE", "🟡"), ("LOW", "🟢")]:
            items = [m for m in matches if m.risk_level == level]
            if items:
                names = ", ".join(m.finding.replace("_", " ").title() for m in items)
                parts.append(f"{icon} **{level} ({len(items)}):** {names}")
        return "\n".join(parts)
