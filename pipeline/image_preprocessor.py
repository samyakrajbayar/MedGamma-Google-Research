"""
MedVista AI — Image Preprocessor
==================================
Handles image preprocessing, format conversion, automatic modality detection,
and DICOM-to-image conversion for optimal model input.
"""

import io
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from loguru import logger

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False
    logger.warning("pydicom not installed — DICOM handling disabled")


class ImagePreprocessor:
    """
    Comprehensive medical image preprocessing pipeline.

    Features:
    - DICOM to PIL Image conversion with proper windowing
    - Automatic modality detection (CXR, Dermatology, Pathology)
    - Image normalization and enhancement
    - Size standardization for model input
    """

    # Standard sizes for each modality
    TARGET_SIZES = {
        "radiology": (512, 512),
        "dermatology": (448, 448),
        "pathology": (448, 448),
        "general": (512, 512),
    }

    @staticmethod
    def load_image(file_path: str) -> Tuple[Image.Image, dict]:
        """
        Load an image from file path, handling both standard images and DICOM files.

        Args:
            file_path: Path to the image or DICOM file

        Returns:
            Tuple of (PIL Image, metadata dict)
        """
        path = Path(file_path)
        metadata = {"format": path.suffix.lower(), "source": str(path)}

        if path.suffix.lower() in (".dcm", ".dicom"):
            if not PYDICOM_AVAILABLE:
                raise RuntimeError("pydicom not installed. Install with: pip install pydicom")
            return ImagePreprocessor._load_dicom(path, metadata)
        else:
            img = Image.open(file_path)
            metadata["original_size"] = img.size
            metadata["mode"] = img.mode
            return img, metadata

    @staticmethod
    def _load_dicom(path: Path, metadata: dict) -> Tuple[Image.Image, dict]:
        """Convert DICOM file to PIL Image with proper windowing."""
        ds = pydicom.dcmread(str(path))
        pixel_array = ds.pixel_array.astype(float)

        # Apply DICOM windowing
        window_center = getattr(ds, "WindowCenter", None)
        window_width = getattr(ds, "WindowWidth", None)

        if window_center is not None and window_width is not None:
            if isinstance(window_center, pydicom.multival.MultiValue):
                window_center = float(window_center[0])
            if isinstance(window_width, pydicom.multival.MultiValue):
                window_width = float(window_width[0])

            window_center = float(window_center)
            window_width = float(window_width)

            lower = window_center - window_width / 2
            upper = window_center + window_width / 2
            pixel_array = np.clip(pixel_array, lower, upper)

        # Normalize to 0-255
        if pixel_array.max() > pixel_array.min():
            pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255
        pixel_array = pixel_array.astype(np.uint8)

        # Handle photometric interpretation
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixel_array = 255 - pixel_array

        img = Image.fromarray(pixel_array)

        # Extract DICOM metadata
        metadata.update({
            "modality": getattr(ds, "Modality", "Unknown"),
            "study_description": getattr(ds, "StudyDescription", "N/A"),
            "body_part": getattr(ds, "BodyPartExamined", "N/A"),
            "original_size": img.size,
            "bits_stored": getattr(ds, "BitsStored", "N/A"),
            "is_dicom": True,
        })

        return img, metadata

    @staticmethod
    def detect_modality(image: Image.Image, metadata: Optional[dict] = None) -> str:
        """
        Automatically detect the imaging modality from image characteristics.

        Args:
            image: PIL Image to classify
            metadata: Optional metadata from DICOM or file

        Returns:
            Modality string: 'radiology', 'dermatology', or 'pathology'
        """
        # Check DICOM metadata first
        if metadata and metadata.get("is_dicom"):
            modality = metadata.get("modality", "").upper()
            if modality in ("CR", "DX", "CT", "MR"):
                return "radiology"

        # Analyze image characteristics
        img_array = np.array(image.convert("RGB"))
        h, w = img_array.shape[:2]

        # Calculate color statistics
        mean_rgb = img_array.mean(axis=(0, 1))
        std_rgb = img_array.std(axis=(0, 1))
        color_variance = np.std(mean_rgb)

        # Heuristic modality detection
        # CXR: predominantly grayscale, low color variance
        if color_variance < 15 and np.mean(std_rgb) < 60:
            return "radiology"

        # Pathology: typically high saturation, pink/purple (H&E stain)
        r, g, b = mean_rgb
        if (r > 100 and b > 80 and g < r * 0.9) and color_variance > 20:
            return "pathology"

        # Dermatology: skin tones, moderate color variance
        if r > g > b and color_variance > 10:
            return "dermatology"

        return "radiology"  # Default

    @staticmethod
    def preprocess(
        image: Image.Image,
        modality: str = "general",
        enhance: bool = True,
    ) -> Image.Image:
        """
        Preprocess image for optimal model input.

        Args:
            image: PIL Image to preprocess
            modality: Target modality for size standards
            enhance: Whether to apply enhancement

        Returns:
            Preprocessed PIL Image
        """
        # Convert to RGB if necessary
        if image.mode != "RGB":
            if image.mode == "L":
                image = image.convert("RGB")
            elif image.mode == "RGBA":
                # Create white background
                bg = Image.new("RGB", image.size, (255, 255, 255))
                bg.paste(image, mask=image.split()[-1])
                image = bg
            else:
                image = image.convert("RGB")

        # Resize to target size
        target_size = ImagePreprocessor.TARGET_SIZES.get(modality, (512, 512))
        image = ImagePreprocessor._resize_maintaining_aspect(image, target_size)

        # Apply enhancements
        if enhance:
            image = ImagePreprocessor._enhance_image(image, modality)

        return image

    @staticmethod
    def _resize_maintaining_aspect(image: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
        """Resize image maintaining aspect ratio with padding."""
        img_w, img_h = image.size
        target_w, target_h = target_size

        # Calculate scale
        scale = min(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Resize
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # Pad to target size
        if (new_w, new_h) != (target_w, target_h):
            padded = Image.new("RGB", target_size, (0, 0, 0))
            paste_x = (target_w - new_w) // 2
            paste_y = (target_h - new_h) // 2
            padded.paste(image, (paste_x, paste_y))
            return padded

        return image

    @staticmethod
    def _enhance_image(image: Image.Image, modality: str) -> Image.Image:
        """Apply modality-specific image enhancement."""
        if modality == "radiology":
            # Enhance contrast for X-rays
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.2)
        elif modality == "pathology":
            # Sharpen for histopathology detail
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.3)
        elif modality == "dermatology":
            # Balanced enhancement for skin images
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.1)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.1)

        return image

    @staticmethod
    def get_image_stats(image: Image.Image) -> dict:
        """Get statistical information about an image."""
        img_array = np.array(image)
        w, h = image.size

        stats = {
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 3),
            "mode": image.mode,
            "channels": len(image.getbands()),
            "mean_intensity": round(float(img_array.mean()), 2),
            "std_intensity": round(float(img_array.std()), 2),
            "min_intensity": int(img_array.min()),
            "max_intensity": int(img_array.max()),
        }

        if image.mode == "RGB":
            rgb_means = img_array.mean(axis=(0, 1))
            stats.update({
                "mean_red": round(float(rgb_means[0]), 2),
                "mean_green": round(float(rgb_means[1]), 2),
                "mean_blue": round(float(rgb_means[2]), 2),
            })

        return stats
