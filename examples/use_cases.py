"""
MedVista AI — Example Use Cases
=================================
Complete demonstration scripts showing how to use MedVista AI
for common clinical workflows.

Run: python examples/use_cases.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
from models.medgemma_engine import MedGemmaEngine
from models.derm_analyzer import DermAnalyzer
from models.cxr_analyzer import CXRAnalyzer
from models.path_analyzer import PathAnalyzer
from pipeline.image_preprocessor import ImagePreprocessor
from pipeline.report_generator import ReportGenerator
from pipeline.confidence_engine import ConfidenceEngine
from pipeline.ensemble_engine import EnsembleFusionEngine
from pipeline.heatmap_visualizer import HeatmapVisualizer
from pipeline.clinical_guidelines import ClinicalGuidelinesEngine
from pipeline.privacy_guard import PrivacyGuard
from utils.export_utils import ReportExporter


def separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


# ─── Use Case 1: Chest X-Ray Screening ────────────────────
def use_case_1_cxr_screening():
    """
    Use Case: Emergency Department CXR Screening
    Scenario: A 65-year-old male presents with acute dyspnea and cough.
    """
    separator("USE CASE 1: Emergency CXR Screening")

    print("📋 Clinical Scenario:")
    print("   Patient: 65-year-old male")
    print("   Presenting: Acute dyspnea, productive cough x3 days")
    print("   History: Former smoker, hypertension")
    print()

    # Load or generate example CXR
    example_path = Path(__file__).parent / "sample_images" / "sample_chest_xray.png"
    if not example_path.exists():
        from examples.generate_examples import generate_cxr_example
        img = generate_cxr_example(str(example_path))
    else:
        img = Image.open(example_path)

    # Step 1: Preprocess
    print("Step 1: Image Preprocessing...")
    processed = ImagePreprocessor.preprocess(img, modality="radiology")
    stats = ImagePreprocessor.get_image_stats(processed)
    print(f"   Resolution: {stats['width']}x{stats['height']}")
    print(f"   Mean Intensity: {stats['mean_intensity']:.1f}")

    # Step 2: CXR Foundation Analysis
    print("\nStep 2: CXR Foundation Analysis...")
    cxr = CXRAnalyzer()
    cxr_results = cxr.analyze(processed)
    print(f"   Status: {cxr_results['status']}")
    print(f"   Findings: {len(cxr_results.get('findings', []))}")

    # Step 3: MedGemma Analysis
    print("\nStep 3: MedGemma Multimodal Analysis...")
    medgemma = MedGemmaEngine()
    clinical_context = "65-year-old male with acute dyspnea, productive cough, former smoker, HTN"
    mg_results = medgemma.analyze_image(processed, modality="radiology", additional_context=clinical_context)
    print(f"   Status: {mg_results['status']}")
    print(f"   Analysis length: {len(mg_results.get('analysis', ''))} chars")

    # Step 4: Ensemble Fusion
    print("\nStep 4: Ensemble Model Fusion...")
    ensemble = EnsembleFusionEngine.fuse("radiology", cxr_results, mg_results)
    print(f"   Agreement Score: {ensemble.agreement_score*100:.0f}%")
    print(f"   Fused Confidence: {ensemble.fused_confidence*100:.0f}%")
    print(f"   Consensus Findings: {len(ensemble.consensus_findings)}")

    # Step 5: Clinical Guidelines
    print("\nStep 5: Clinical Guideline Matching...")
    finding_names = [f["finding"] for f in ensemble.consensus_findings[:5]]
    guidelines = ClinicalGuidelinesEngine.match_findings(finding_names, "radiology")
    triage = ClinicalGuidelinesEngine.get_triage_summary(guidelines)
    print(f"   {triage}")

    # Step 6: Attention Heatmap
    print("\nStep 6: Generating Attention Heatmap...")
    heatmap = HeatmapVisualizer.generate_heatmap(processed, modality="radiology")
    regions = HeatmapVisualizer.detect_regions(processed, modality="radiology")
    annotated = HeatmapVisualizer.generate_annotated_image(processed, regions)

    heatmap_path = str(Path(__file__).parent / "sample_images" / "cxr_heatmap.png")
    heatmap.save(heatmap_path)
    annotated_path = str(Path(__file__).parent / "sample_images" / "cxr_annotated.png")
    annotated.save(annotated_path)
    print(f"   Heatmap saved: {heatmap_path}")
    print(f"   Annotated saved: {annotated_path}")
    print(f"   Regions detected: {len(regions)}")

    # Step 7: Generate Report
    print("\nStep 7: Generating Clinical Report...")
    report = ReportGenerator.generate(
        modality="radiology",
        medgemma_analysis=mg_results,
        foundation_analysis=cxr_results,
        patient_context=clinical_context,
        image_stats=stats,
    )
    print(f"   Report ID: {report['report_id']}")

    # Step 8: Export
    print("\nStep 8: Exporting Report...")
    json_path = ReportExporter.to_json(report)
    md_path = ReportExporter.to_markdown(report)
    print(f"   JSON: {json_path}")
    print(f"   Markdown: {md_path}")

    print("\n✅ CXR Screening workflow complete!")
    return report


# ─── Use Case 2: Dermatology Triage ───────────────────────
def use_case_2_derm_triage():
    """
    Use Case: Primary Care Skin Lesion Triage
    Scenario: A 42-year-old female with a changing mole on her back.
    """
    separator("USE CASE 2: Dermatology Lesion Triage")

    print("📋 Clinical Scenario:")
    print("   Patient: 42-year-old female")
    print("   Presenting: Changing pigmented lesion on upper back")
    print("   Duration: Growing for 6 months, occasional itching")
    print("   History: Fair skin, family history of melanoma")
    print()

    example_path = Path(__file__).parent / "sample_images" / "sample_skin_lesion.png"
    if not example_path.exists():
        from examples.generate_examples import generate_derm_example
        img = generate_derm_example(str(example_path))
    else:
        img = Image.open(example_path)

    # Preprocess
    processed = ImagePreprocessor.preprocess(img, modality="dermatology")

    # Derm Foundation
    print("Step 1: Derm Foundation Analysis...")
    derm = DermAnalyzer()
    derm_results = derm.analyze(processed)
    print(f"   Top differential: {derm_results['differentials'][0]['condition']}")
    print(f"   Confidence: {derm_results['differentials'][0]['confidence']*100:.0f}%")

    # MedGemma ABCDE
    print("\nStep 2: MedGemma ABCDE Assessment...")
    medgemma = MedGemmaEngine()
    context = "42F, changing pigmented lesion on upper back, growing 6mo, pruritic, fair skin, FHx melanoma"
    mg_results = medgemma.analyze_image(processed, modality="dermatology", additional_context=context)
    print(f"   Analysis: {mg_results['analysis'][:100]}...")

    # Ensemble
    print("\nStep 3: Ensemble Fusion...")
    ensemble = EnsembleFusionEngine.fuse("dermatology", derm_results, mg_results)
    print(EnsembleFusionEngine.format_results(ensemble))

    # Guidelines
    print("\nStep 4: Clinical Guidelines...")
    finding_names = [d["condition"] for d in derm_results["differentials"][:3]]
    guidelines = ClinicalGuidelinesEngine.match_findings(finding_names, "dermatology")
    print(ClinicalGuidelinesEngine.get_triage_summary(guidelines))

    # Heatmap
    print("\nStep 5: Attention Heatmap...")
    heatmap = HeatmapVisualizer.generate_heatmap(processed, modality="dermatology")
    regions = HeatmapVisualizer.detect_regions(processed, modality="dermatology")
    heatmap_path = str(Path(__file__).parent / "sample_images" / "derm_heatmap.png")
    heatmap.save(heatmap_path)
    print(f"   Heatmap saved: {heatmap_path}")
    print(f"   Regions: {[r.label for r in regions]}")

    print("\n✅ Dermatology triage workflow complete!")


# ─── Use Case 3: Pathology Tissue Assessment ──────────────
def use_case_3_pathology():
    """
    Use Case: Surgical Pathology Preliminary Assessment
    Scenario: Colon biopsy specimen from a 58-year-old male with rectal bleeding.
    """
    separator("USE CASE 3: Pathology Tissue Assessment")

    print("📋 Clinical Scenario:")
    print("   Patient: 58-year-old male")
    print("   Specimen: Colon biopsy from colonoscopy")
    print("   Indication: Rectal bleeding, polyp found at 35cm")
    print("   Stain: H&E")
    print()

    example_path = Path(__file__).parent / "sample_images" / "sample_histopathology.png"
    if not example_path.exists():
        from examples.generate_examples import generate_path_example
        img = generate_path_example(str(example_path))
    else:
        img = Image.open(example_path)

    processed = ImagePreprocessor.preprocess(img, modality="pathology")

    # Path Foundation
    print("Step 1: Path Foundation Analysis...")
    path_analyzer = PathAnalyzer()
    path_results = path_analyzer.analyze(processed, magnification="20x")
    print(f"   Stain: {path_results['stain_info']['predicted_stain']}")

    # MedGemma
    print("\nStep 2: MedGemma Analysis...")
    medgemma = MedGemmaEngine()
    context = "58M, colon biopsy, rectal bleeding, polyp at 35cm, H&E stain, 20x magnification"
    mg_results = medgemma.analyze_image(processed, modality="pathology", additional_context=context)

    # Ensemble
    print("\nStep 3: Ensemble Fusion...")
    ensemble = EnsembleFusionEngine.fuse("pathology", path_results, mg_results)
    print(EnsembleFusionEngine.format_results(ensemble))

    # Guidelines
    print("\nStep 4: Clinical Guidelines...")
    tc = path_results.get("tissue_classification", {})
    findings = list(tc.keys())[:3] if isinstance(tc, dict) else []
    guidelines = ClinicalGuidelinesEngine.match_findings(findings, "pathology")
    print(ClinicalGuidelinesEngine.get_triage_summary(guidelines))

    # Heatmap
    print("\nStep 5: Tissue Attention Map...")
    heatmap = HeatmapVisualizer.generate_heatmap(processed, modality="pathology")
    heatmap_path = str(Path(__file__).parent / "sample_images" / "path_heatmap.png")
    heatmap.save(heatmap_path)
    print(f"   Heatmap saved: {heatmap_path}")

    print("\n✅ Pathology assessment workflow complete!")


# ─── Use Case 4: Multi-Turn Clinical Q&A ──────────────────
def use_case_4_clinical_qa():
    """
    Use Case: Teaching Hospital Clinical Q&A
    Scenario: Resident asks follow-up questions about a CXR.
    """
    separator("USE CASE 4: Multi-Turn Clinical Q&A")

    medgemma = MedGemmaEngine()

    questions = [
        "What are the most common causes of bilateral pleural effusions?",
        "How do I differentiate between transudate and exudate using Light's criteria?",
        "What imaging follow-up would you recommend for a patient with resolving pneumonia?",
    ]

    for i, question in enumerate(questions, 1):
        print(f"\n🩺 Question {i}: {question}")
        result = medgemma.visual_qa(None, question)
        answer = result.get("analysis", "No answer available")
        print(f"   Answer: {answer[:200]}...")

    medgemma.clear_history()
    print("\n✅ Clinical Q&A session complete!")


# ─── Use Case 5: Privacy-First Workflow ───────────────────
def use_case_5_privacy():
    """
    Use Case: HIPAA-Compliant Image Processing
    Scenario: Incoming DICOM file needs PHI stripping before analysis.
    """
    separator("USE CASE 5: Privacy-First Workflow")

    guard = PrivacyGuard()

    # Validate a test image
    example_path = Path(__file__).parent / "sample_images" / "sample_chest_xray.png"
    if example_path.exists():
        print("Step 1: File Validation...")
        valid, msg = guard.validate_file(str(example_path))
        print(f"   Valid: {valid}")
        print(f"   Message: {msg}")

        print("\nStep 2: Metadata Scrubbing...")
        img = Image.open(example_path)
        clean = guard.scrub_image_metadata(img)
        print(f"   Original size: {img.size}")
        print(f"   Clean size: {clean.size}")

        print("\nStep 3: File Hashing (Audit Trail)...")
        hash_val = guard.compute_file_hash(str(example_path))
        print(f"   SHA-256: {hash_val[:32]}...")

    print("\nStep 4: Privacy Compliance Report...")
    report = guard.get_privacy_report()
    print(report[:300])

    print("\n✅ Privacy workflow complete!")


# ─── Main ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("🏥 MedVista AI — Use Case Demonstrations")
    print("=" * 60)
    print()
    print("Available use cases:")
    print("  1. Emergency CXR Screening")
    print("  2. Dermatology Lesion Triage")
    print("  3. Pathology Tissue Assessment")
    print("  4. Multi-Turn Clinical Q&A")
    print("  5. Privacy-First Workflow")
    print()

    if len(sys.argv) > 1:
        case = sys.argv[1]
    else:
        case = "all"

    cases = {
        "1": use_case_1_cxr_screening,
        "2": use_case_2_derm_triage,
        "3": use_case_3_pathology,
        "4": use_case_4_clinical_qa,
        "5": use_case_5_privacy,
    }

    if case == "all":
        for fn in cases.values():
            fn()
    elif case in cases:
        cases[case]()
    else:
        print(f"Unknown use case: {case}")
        print("Usage: python examples/use_cases.py [1|2|3|4|5|all]")
