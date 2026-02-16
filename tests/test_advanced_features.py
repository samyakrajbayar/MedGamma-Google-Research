"""
Tests for Advanced Features
===========================
Verifies the functionality of:
- Ensemble Fusion Engine
- Heatmap Visualizer
- Clinical Guidelines Engine
- Batch Analyzer
"""

import sys
import os
import pytest
from pathlib import Path
from PIL import Image
import numpy as np

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.ensemble_engine import EnsembleFusionEngine
from pipeline.heatmap_visualizer import HeatmapVisualizer
from pipeline.clinical_guidelines import ClinicalGuidelinesEngine
from pipeline.batch_analyzer import BatchAnalyzer, BatchItem


class TestEnsembleEngine:
    def test_fusion_agreement(self):
        # Mock inputs where models agree
        foundation = {"findings": [{"finding": "cardiomegaly", "confidence": 0.8}]}
        medgemma = {"analysis": "Results are consistent with cardiomegaly."}
        
        result = EnsembleFusionEngine.fuse("radiology", foundation, medgemma)
        
        assert len(result.consensus_findings) >= 1
        assert result.consensus_findings[0]["finding"] == "cardiomegaly"
        assert result.consensus_findings[0]["status"] == "AGREED"
        assert result.agreement_score > 0.5
        assert result.fused_confidence > 0.8  # Boosted by agreement

    def test_fusion_disagreement(self):
        # Mock inputs where models disagree
        foundation = {"findings": [{"finding": "pneumonia", "confidence": 0.9}]}
        medgemma = {"analysis": "No acute cardiopulmonary abnormality."}
        
        result = EnsembleFusionEngine.fuse("radiology", foundation, medgemma)
        
        assert len(result.disagreements) > 0
        assert result.agreement_score < 0.5
        # Pneumonia should be flagged as SINGLE_MODEL
        pneumonia = next((f for f in result.consensus_findings if f["finding"] == "pneumonia"), None)
        assert pneumonia is not None
        assert pneumonia["status"] == "SINGLE_MODEL"


class TestHeatmapVisualizer:
    def test_heatmap_generation(self):
        # Create dummy image
        img = Image.new("RGB", (100, 100), color="white")
        heatmap = HeatmapVisualizer.generate_heatmap(img, modality="radiology")
        
        assert isinstance(heatmap, Image.Image)
        assert heatmap.size == (100, 100)

    def test_region_detection(self):
        img = Image.new("RGB", (200, 200), color="black")
        # Draw a bright spot to detect
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 100, 100], fill="white")
        
        regions = HeatmapVisualizer.detect_regions(img, modality="radiology")
        assert len(regions) > 0
        
        # Check annotation generation
        annotated = HeatmapVisualizer.generate_annotated_image(img, regions)
        assert isinstance(annotated, Image.Image)


class TestClinicalGuidelines:
    def test_guideline_matching(self):
        findings = ["cardiomegaly", "pneumonia", "unknown_finding"]
        matches = ClinicalGuidelinesEngine.match_findings(findings, "radiology")
        
        assert len(matches) == 3
        
        # Check Cardiomegaly match
        cardio = next(m for m in matches if m.finding == "cardiomegaly")
        assert len(cardio.matched_guidelines) > 0
        assert cardio.matched_guidelines[0].source == "ACC/AHA"
        assert cardio.risk_level == "HIGH"
        
        # Check Pneumonia match
        pneumo = next(m for m in matches if m.finding == "pneumonia")
        assert pneumo.risk_level == "HIGH"
        
        # Check Unknown match
        unknown = next(m for m in matches if m.finding == "unknown_finding")
        assert len(unknown.matched_guidelines) == 0
        assert unknown.risk_level == "MODERATE"  # Default


class TestBatchAnalyzer:
    def test_scan_directory(self, tmp_path):
        # Create dummy files
        d = tmp_path / "images"
        d.mkdir()
        (d / "img1.png").touch()
        (d / "img2.jpg").touch()
        (d / "text.txt").touch()
        
        files = BatchAnalyzer.scan_directory(str(d))
        assert len(files) == 2
        assert any("img1.png" in f for f in files)
        assert any("img2.jpg" in f for f in files)

    def test_batch_execution(self, tmp_path):
        # Create dummy image
        img_path = str(tmp_path / "test.png")
        Image.new("RGB", (100, 100)).save(img_path)
        
        def mock_analyze(img, modality):
            return {"confidence": 0.9}
            
        result = BatchAnalyzer.analyze_batch([img_path], "radiology", mock_analyze)
        
        assert result.total_images == 1
        assert result.completed == 1
        assert result.failed == 0
        assert result.avg_confidence == 0.9
