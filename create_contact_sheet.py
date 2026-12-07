"""Generate a simple thumbnail contact sheet for an image directory."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def build_contact_sheet(
    image_dir: Path,
    output_path: Path,
    columns: int = 3,
    thumb_w: int = 320,
    thumb_h: int = 220,
) -> int:
    files = sorted(p for p in image_dir.glob("*") if p.is_file())
    if not files:
        raise ValueError(f"No image files found in {image_dir}")

    rows = (len(files) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + 35)), "white")
    draw = ImageDraw.Draw(sheet)

    for i, file in enumerate(files):
        with Image.open(file) as image:
            image = image.convert("RGB")
            image.thumbnail((thumb_w - 10, thumb_h - 10))
            x = (i % columns) * thumb_w + (thumb_w - image.width) // 2
            y = (i // columns) * (thumb_h + 35)
            sheet.paste(image, (x, y))
            draw.text(((i % columns) * thumb_w + 8, y + thumb_h), file.name, fill="black")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=90)
    print(f"Saved: {output_path} (images included: {len(files)})")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create raw image contact sheet.")
    parser.add_argument("--images", default="data/fresh_images")
    parser.add_argument("--output", default="audit_output/fresh/contact_sheet.jpg")
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()
    build_contact_sheet(Path(args.images), Path(args.output), columns=args.columns)
