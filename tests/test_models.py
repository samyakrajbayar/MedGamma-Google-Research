"""
MedVista AI — Model Configuration Tests
==========================================
Tests for model configuration, initialization, and graceful fallback behavior.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    MEDGEMMA_CONFIG, DERM_FOUNDATION_CONFIG,
    CXR_FOUNDATION_CONFIG, PATH_FOUNDATION_CONFIG,
    SAFETY_CONFIG, DEVICE, APP_CONFIG,
)
from models.medgemma_engine import MedGemmaEngine
from models.derm_analyzer import DermAnalyzer
from models.cxr_analyzer import CXRAnalyzer
from models.path_analyzer import PathAnalyzer


# ─────────────────────────────────────────────────────────
# Configuration Tests
# ─────────────────────────────────────────────────────────

class TestConfiguration:

    def test_medgemma_config(self):
        assert "medgemma" in MEDGEMMA_CONFIG.model_id.lower()
        assert MEDGEMMA_CONFIG.max_new_tokens > 0
        assert 0 < MEDGEMMA_CONFIG.temperature <= 2.0

    def test_foundation_configs(self):
        assert "derm" in DERM_FOUNDATION_CONFIG.model_id.lower()
        assert "cxr" in CXR_FOUNDATION_CONFIG.model_id.lower()
        assert "path" in PATH_FOUNDATION_CONFIG.model_id.lower()

    def test_safety_config(self):
        assert SAFETY_CONFIG.max_input_image_size_mb > 0
        assert len(SAFETY_CONFIG.supported_image_formats) > 0
        assert ".png" in SAFETY_CONFIG.supported_image_formats
        assert ".dcm" in SAFETY_CONFIG.supported_image_formats

    def test_device_detection(self):
        assert DEVICE in ("cuda", "mps", "cpu")

    def test_app_config(self):
        assert APP_CONFIG["server_port"] == 7860
        assert "MedVista" in APP_CONFIG["title"]
        assert APP_CONFIG["version"] == "1.0.0"


# ─────────────────────────────────────────────────────────
# Model Initialization Tests (no model download)
# ─────────────────────────────────────────────────────────

class TestModelInitialization:

    def test_medgemma_init(self):
        engine = MedGemmaEngine()
        assert not engine.is_loaded
        assert engine.config.model_id == MEDGEMMA_CONFIG.model_id

    def test_medgemma_model_info(self):
        engine = MedGemmaEngine()
        info = engine.get_model_info()
        assert "model_id" in info
        assert "device" in info
        assert info["is_loaded"] is False

    def test_medgemma_demo_response(self):
        engine = MedGemmaEngine()
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        result = engine.analyze_image(img, modality="radiology")
        assert "analysis" in result
        assert result["status"] == "demo"

    def test_medgemma_clear_history(self):
        engine = MedGemmaEngine()
        engine.conversation_history.append({"role": "test"})
        engine.clear_history()
        assert len(engine.conversation_history) == 0

    def test_derm_analyzer_init(self):
        analyzer = DermAnalyzer()
        assert not analyzer.is_loaded

    def test_derm_demo_analysis(self):
        analyzer = DermAnalyzer()
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        result = analyzer.analyze(img)
        assert result["status"] == "demo"
        assert len(result["differentials"]) > 0

    def test_derm_format_results(self):
        analyzer = DermAnalyzer()
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        result = analyzer.analyze(img)
        formatted = analyzer.format_results(result)
        assert "Dermatology" in formatted
        assert "Differential" in formatted

    def test_cxr_analyzer_init(self):
        analyzer = CXRAnalyzer()
        assert not analyzer.is_loaded

    def test_cxr_demo_analysis(self):
        analyzer = CXRAnalyzer()
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (256, 256), dtype=np.uint8), mode="L")
        result = analyzer.analyze(img.convert("RGB"))
        assert result["status"] == "demo"
        assert "findings" in result
        assert "quality_assessment" in result

    def test_cxr_quality_assessment(self):
        analyzer = CXRAnalyzer()
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(30, 200, (512, 512), dtype=np.uint8), mode="L")
        qa = analyzer._assess_quality(img.convert("RGB"))
        assert "resolution" in qa
        assert "512x512" in qa["resolution"]

    def test_path_analyzer_init(self):
        analyzer = PathAnalyzer()
        assert not analyzer.is_loaded

    def test_path_demo_analysis(self):
        analyzer = PathAnalyzer()
        from PIL import Image
        import numpy as np
        img = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        result = analyzer.analyze(img, magnification="20x")
        assert result["status"] == "demo"
        assert "tissue_classification" in result
        assert "stain_info" in result

    def test_path_stain_detection(self):
        analyzer = PathAnalyzer()
        from PIL import Image
        import numpy as np
        # Create an H&E-like image (purple/pink)
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[:, :, 0] = 180
        arr[:, :, 1] = 120
        arr[:, :, 2] = 170
        img = Image.fromarray(arr)
        stain = analyzer._identify_stain(img)
        assert "predicted_stain" in stain
        assert "color_profile" in stain


# ─────────────────────────────────────────────────────────
# Run Tests
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
