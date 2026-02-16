"""
MedVista AI — Example Image Generator
=======================================
Generates synthetic medical images for demonstration and testing.
These are NOT real medical images — they simulate visual patterns
found in CXR, dermoscopy, and histopathology images.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from pathlib import Path


def generate_cxr_example(save_path: str = None) -> Image.Image:
    """Generate a synthetic chest X-ray-like image."""
    w, h = 512, 512
    img = np.zeros((h, w), dtype=np.float32)

    # Background gradient (mediastinum darker)
    for y in range(h):
        for x in range(w):
            # Lung fields — lighter areas on sides
            cx, cy = w // 2, h // 2
            dist_from_center = abs(x - cx) / (w / 2)
            vertical_pos = y / h

            # Lungs: bright, center: dark (mediastinum)
            lung_brightness = 0.7 * dist_from_center * (1.0 - 0.3 * abs(vertical_pos - 0.5))
            mediastinum = 0.3 * (1.0 - dist_from_center) * (1.0 - abs(vertical_pos - 0.45) * 1.5)
            img[y, x] = 0.15 + lung_brightness - mediastinum * 0.5

    # Add noise for texture
    noise = np.random.normal(0, 0.03, (h, w))
    img = np.clip(img + noise, 0, 1)

    # Create heart shadow (center-left)
    heart_cx, heart_cy = int(w * 0.52), int(h * 0.55)
    for y in range(h):
        for x in range(w):
            dist = np.sqrt(((x - heart_cx) / 70) ** 2 + ((y - heart_cy) / 85) ** 2)
            if dist < 1.0:
                img[y, x] *= (0.3 + 0.7 * dist)

    # Rib-like structures
    for rib_y in range(int(h * 0.2), int(h * 0.75), 40):
        for x in range(int(w * 0.1), int(w * 0.9)):
            rib_dist = abs(x - w // 2)
            curve = int(5 * np.sin(rib_dist / 50))
            y = rib_y + curve
            if 0 <= y < h:
                img[y, x] = min(img[y, x] + 0.08, 1.0)

    # Convert to uint8 and PIL
    img_uint8 = (img * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_uint8, mode="L").convert("RGB")

    # Add label
    draw = ImageDraw.Draw(pil_img)
    draw.text((10, 10), "DEMO CXR — Not Real", fill=(100, 100, 100))

    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=1))

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(save_path)

    return pil_img


def generate_derm_example(save_path: str = None) -> Image.Image:
    """Generate a synthetic dermatology image with a skin lesion."""
    w, h = 448, 448

    # Skin-tone background
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = 195  # R
    arr[:, :, 1] = 160  # G
    arr[:, :, 2] = 138  # B

    # Add skin texture noise
    noise = np.random.randint(-8, 8, arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Draw a central lesion (irregular shape)
    cx, cy = w // 2, h // 2
    points = []
    for angle in np.linspace(0, 2 * np.pi, 36):
        r = 55 + np.random.randint(-12, 12)
        px = int(cx + r * np.cos(angle))
        py = int(cy + r * np.sin(angle))
        points.append((px, py))

    # Dark brown lesion
    draw.polygon(points, fill=(82, 45, 30))

    # Inner variation (darker center)
    inner_points = []
    for angle in np.linspace(0, 2 * np.pi, 24):
        r = 30 + np.random.randint(-8, 8)
        px = int(cx + r * np.cos(angle))
        py = int(cy + r * np.sin(angle))
        inner_points.append((px, py))
    draw.polygon(inner_points, fill=(55, 28, 18))

    # Color variation spots
    for _ in range(8):
        sx = cx + np.random.randint(-40, 40)
        sy = cy + np.random.randint(-40, 40)
        sr = np.random.randint(3, 8)
        color = (np.random.randint(40, 90), np.random.randint(20, 50), np.random.randint(10, 35))
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=color)

    img = img.filter(ImageFilter.GaussianBlur(radius=1))

    draw = ImageDraw.Draw(img)
    draw.text((10, 10), "DEMO LESION — Not Real", fill=(150, 150, 150))

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path)

    return img


def generate_path_example(save_path: str = None) -> Image.Image:
    """Generate a synthetic histopathology image (H&E staining pattern)."""
    w, h = 448, 448

    # Pink/purple background (H&E staining)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = 220  # R (eosin pink)
    arr[:, :, 1] = 190  # G
    arr[:, :, 2] = 210  # B (hematoxylin purple)

    noise = np.random.randint(-10, 10, arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Simulate cell nuclei (dark purple spots)
    for _ in range(200):
        cx = np.random.randint(20, w - 20)
        cy = np.random.randint(20, h - 20)
        r = np.random.randint(3, 7)

        # Nucleus color (dark purple — hematoxylin)
        nucl_color = (
            np.random.randint(60, 100),
            np.random.randint(30, 60),
            np.random.randint(90, 140),
        )
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=nucl_color)

    # Simulate tissue structures (glandular lumens — white spaces)
    for _ in range(6):
        lx = np.random.randint(50, w - 50)
        ly = np.random.randint(50, h - 50)
        lr = np.random.randint(15, 35)
        draw.ellipse(
            [lx - lr, ly - lr, lx + lr, ly + lr],
            fill=(240, 235, 230),
            outline=(180, 150, 170),
            width=2,
        )

    # Simulate connective tissue (pink streaks)
    for _ in range(10):
        x1 = np.random.randint(0, w)
        y1 = np.random.randint(0, h)
        x2 = x1 + np.random.randint(-80, 80)
        y2 = y1 + np.random.randint(-80, 80)
        draw.line([(x1, y1), (x2, y2)], fill=(230, 180, 190), width=2)

    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    draw = ImageDraw.Draw(img)
    draw.text((10, 10), "DEMO H&E — Not Real", fill=(120, 100, 120))

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path)

    return img


def generate_all_examples(output_dir: str = None):
    """Generate all example images."""
    if output_dir is None:
        output_dir = str(Path(__file__).parent / "sample_images")

    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)

    images = {
        "sample_chest_xray.png": generate_cxr_example,
        "sample_skin_lesion.png": generate_derm_example,
        "sample_histopathology.png": generate_path_example,
    }

    generated = []
    for name, gen_fn in images.items():
        path = str(base / name)
        gen_fn(save_path=path)
        generated.append(path)
        print(f"✅ Generated: {path}")

    return generated


if __name__ == "__main__":
    generate_all_examples()
    print("\n🎉 All example images generated successfully!")
