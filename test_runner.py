
import sys
import os
import traceback
from PIL import Image

# Ensure project root is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from pipeline.heatmap_visualizer import HeatmapVisualizer
from pipeline.batch_analyzer import BatchAnalyzer

print("Testing Heatmap...")
try:
    img = Image.new("RGB", (100, 100), color="white")
    heatmap = HeatmapVisualizer.generate_heatmap(img, modality="radiology")
    print("Heatmap generated successfully")
except Exception as e:
    traceback.print_exc()

print("Testing BatchAnalyzer...")
try:
    def mock_analyze(img, mod): return {}
    res = BatchAnalyzer.analyze_batch([], "radiology", mock_analyze)
    print("Batch analysis (empty) successful")
except Exception as e:
    traceback.print_exc()
