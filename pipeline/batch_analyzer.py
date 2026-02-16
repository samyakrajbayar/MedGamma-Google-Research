"""
MedVista AI — Batch Analysis Engine
=====================================
Process multiple medical images in sequence with aggregated reporting.

Supports:
- Directory scanning for medical images/DICOM files
- Sequential analysis with progress tracking
- Aggregated statistics and summary
- CSV/JSON batch export
"""

import time
import json
import csv
from pathlib import Path
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field
from PIL import Image
from loguru import logger


@dataclass
class BatchItem:
    """Single item in a batch analysis."""
    filename: str
    filepath: str
    modality: str
    status: str = "pending"  # pending, processing, completed, failed
    analysis: Optional[dict] = None
    confidence: float = 0.0
    error: Optional[str] = None
    processing_time: float = 0.0


@dataclass
class BatchResult:
    """Aggregated batch analysis result."""
    total_images: int
    completed: int
    failed: int
    avg_confidence: float
    total_time: float
    items: List[BatchItem]
    summary: str


class BatchAnalyzer:
    """Process multiple medical images with aggregated reporting."""

    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".dcm", ".dicom"}

    @staticmethod
    def scan_directory(directory: str) -> List[str]:
        """Find all medical images in a directory."""
        path = Path(directory)
        if not path.exists():
            return []
        files = []
        for ext in BatchAnalyzer.SUPPORTED_EXTENSIONS:
            files.extend(path.glob(f"*{ext}"))
            files.extend(path.glob(f"*{ext.upper()}"))
        return sorted([str(f) for f in files])

    @staticmethod
    def analyze_batch(
        filepaths: List[str],
        modality: str,
        analyze_fn: Callable,
        progress_fn: Optional[Callable] = None,
    ) -> BatchResult:
        """
        Run analysis on a batch of images.

        Args:
            filepaths: List of image file paths
            modality: Clinical modality
            analyze_fn: Function(image, modality) -> dict
            progress_fn: Optional progress callback(current, total)
        """
        start = time.time()
        items = []

        for i, fp in enumerate(filepaths):
            item = BatchItem(
                filename=Path(fp).name,
                filepath=fp,
                modality=modality,
            )

            try:
                item.status = "processing"
                if progress_fn:
                    progress_fn(i + 1, len(filepaths))

                img = Image.open(fp).convert("RGB")
                t0 = time.time()
                result = analyze_fn(img, modality)
                item.processing_time = time.time() - t0
                item.analysis = result
                item.confidence = result.get("confidence", 0.5)
                item.status = "completed"

            except Exception as e:
                item.status = "failed"
                item.error = str(e)
                logger.error(f"Batch item failed: {fp} — {e}")

            items.append(item)

        total_time = time.time() - start
        completed = [i for i in items if i.status == "completed"]
        failed = [i for i in items if i.status == "failed"]

        avg_conf = (
            sum(i.confidence for i in completed) / len(completed)
            if completed else 0.0
        )

        summary = BatchAnalyzer._generate_summary(items, total_time)

        return BatchResult(
            total_images=len(filepaths),
            completed=len(completed),
            failed=len(failed),
            avg_confidence=round(avg_conf, 3),
            total_time=round(total_time, 2),
            items=items,
            summary=summary,
        )

    @staticmethod
    def export_batch_csv(result: BatchResult, output_path: str) -> str:
        """Export batch results to CSV."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "modality", "status", "confidence", "processing_time_s", "error"])
            for item in result.items:
                writer.writerow([
                    item.filename, item.modality, item.status,
                    f"{item.confidence:.3f}", f"{item.processing_time:.2f}",
                    item.error or "",
                ])

        return str(path)

    @staticmethod
    def export_batch_json(result: BatchResult, output_path: str) -> str:
        """Export batch results to JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "total_images": result.total_images,
            "completed": result.completed,
            "failed": result.failed,
            "avg_confidence": result.avg_confidence,
            "total_time": result.total_time,
            "items": [
                {
                    "filename": i.filename,
                    "modality": i.modality,
                    "status": i.status,
                    "confidence": i.confidence,
                    "processing_time": i.processing_time,
                    "error": i.error,
                }
                for i in result.items
            ],
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        return str(path)

    @staticmethod
    def _generate_summary(items: List[BatchItem], total_time: float) -> str:
        completed = [i for i in items if i.status == "completed"]
        failed = [i for i in items if i.status == "failed"]

        lines = [
            "### 📊 Batch Analysis Summary\n",
            f"**Total Images:** {len(items)}",
            f"**Completed:** ✅ {len(completed)} | **Failed:** ❌ {len(failed)}",
            f"**Total Time:** {total_time:.1f}s | **Avg per Image:** {total_time/max(len(items),1):.1f}s",
        ]

        if completed:
            confs = [i.confidence for i in completed]
            lines.append(f"**Avg Confidence:** {sum(confs)/len(confs)*100:.0f}%")
            lines.append(f"**Min/Max Confidence:** {min(confs)*100:.0f}% / {max(confs)*100:.0f}%")

        if failed:
            lines.append("\n**Failed Items:**")
            for f_item in failed:
                lines.append(f"- ❌ `{f_item.filename}`: {f_item.error}")

        return "\n".join(lines)

    @staticmethod
    def format_results(result: BatchResult) -> str:
        """Format batch results as markdown for UI."""
        return result.summary
