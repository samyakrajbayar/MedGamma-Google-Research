import sys
import os
import traceback

try:
    import numpy
    print("numpy imported")
except ImportError as e:
    print(f"numpy failed: {e}")

try:
    from PIL import Image
    print("PIL imported")
except ImportError as e:
    print(f"PIL failed: {e}")

try:
    sys.path.insert(0, os.getcwd())
    from pipeline.heatmap_visualizer import HeatmapVisualizer
    print("HeatmapVisualizer imported")
except Exception as e:
    traceback.print_exc()
    print(f"HeatmapVisualizer failed: {e}")

try:
    from pipeline.batch_analyzer import BatchAnalyzer
    print("BatchAnalyzer imported")
except Exception as e:
    traceback.print_exc()
    print(f"BatchAnalyzer failed: {e}")
