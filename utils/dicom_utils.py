"""
MedVista AI — DICOM Utilities
===============================
DICOM file handling, metadata extraction, and conversion utilities.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from loguru import logger

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False


class DicomHandler:
    """Utility class for DICOM file operations."""

    @staticmethod
    def is_dicom(file_path: str) -> bool:
        """Check if a file is a DICOM file."""
        path = Path(file_path)
        if path.suffix.lower() in (".dcm", ".dicom"):
            return True

        # Check magic bytes
        try:
            with open(file_path, "rb") as f:
                f.seek(128)
                magic = f.read(4)
                return magic == b"DICM"
        except Exception:
            return False

    @staticmethod
    def extract_metadata(file_path: str) -> dict:
        """Extract non-PHI metadata from a DICOM file."""
        if not PYDICOM_AVAILABLE:
            return {"error": "pydicom not installed"}

        try:
            ds = pydicom.dcmread(file_path)
            return {
                "modality": getattr(ds, "Modality", "Unknown"),
                "body_part": getattr(ds, "BodyPartExamined", "N/A"),
                "study_date": getattr(ds, "StudyDate", "N/A"),
                "rows": getattr(ds, "Rows", "N/A"),
                "columns": getattr(ds, "Columns", "N/A"),
                "bits_stored": getattr(ds, "BitsStored", "N/A"),
                "photometric": getattr(ds, "PhotometricInterpretation", "N/A"),
                "pixel_spacing": str(getattr(ds, "PixelSpacing", "N/A")),
                "manufacturer": getattr(ds, "Manufacturer", "N/A"),
            }
        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def to_pil_image(file_path: str, window_center: Optional[float] = None,
                     window_width: Optional[float] = None) -> Optional[Image.Image]:
        """
        Convert a DICOM file to a PIL Image with proper windowing.

        Args:
            file_path: Path to the DICOM file
            window_center: Optional custom window center
            window_width: Optional custom window width

        Returns:
            PIL Image or None if conversion fails
        """
        if not PYDICOM_AVAILABLE:
            logger.error("pydicom not installed")
            return None

        try:
            ds = pydicom.dcmread(file_path)
            pixel_array = ds.pixel_array.astype(float)

            # Apply windowing
            if window_center is None:
                wc = getattr(ds, "WindowCenter", None)
                window_center = float(wc[0]) if isinstance(wc, pydicom.multival.MultiValue) else (float(wc) if wc else None)

            if window_width is None:
                ww = getattr(ds, "WindowWidth", None)
                window_width = float(ww[0]) if isinstance(ww, pydicom.multival.MultiValue) else (float(ww) if ww else None)

            if window_center is not None and window_width is not None:
                lower = window_center - window_width / 2
                upper = window_center + window_width / 2
                pixel_array = np.clip(pixel_array, lower, upper)

            # Normalize
            pmin, pmax = pixel_array.min(), pixel_array.max()
            if pmax > pmin:
                pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255
            pixel_array = pixel_array.astype(np.uint8)

            # Invert if needed
            if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
                pixel_array = 255 - pixel_array

            return Image.fromarray(pixel_array)

        except Exception as e:
            logger.error(f"DICOM conversion error: {e}")
            return None
