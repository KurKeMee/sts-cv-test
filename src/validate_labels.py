"""Validation of YOLO detection labels.

Label line format: ``class_id x_center y_center width height`` (normalized to 0..1).

Policy per problem:
  * broken image / missing .txt          -> image excluded from the dataset (needs annotation)
  * wrong field count, NaN, bad class id -> row dropped
  * unknown class id                     -> row dropped
  * box sticks out of the image          -> box clipped to the image border
  * degenerate (zero/tiny) box           -> row dropped
  * exact duplicate row                  -> row dropped
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .utils import list_images, read_classes

TOL = 1e-6  # float noise tolerated silently
MIN_SIDE = 1e-4  # normalized; smaller boxes are considered degenerate


@dataclass(frozen=True)
class Box:
    cls: int
    x: float
    y: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.cls} {self.x:.6f} {self.y:.6f} {self.w:.6f} {self.h:.6f}"

    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x - self.w / 2, self.y - self.h / 2, self.x + self.w / 2, self.y + self.h / 2)


@dataclass
class Issue:
    image: str
    kind: str  # broken_image, missing_label, empty_label, bad_format, unknown_class, ...
    detail: str
    action: str  # fixed | dropped | excluded | info


@dataclass
class ImageReport:
    name: str
    path: Path
    size: tuple[int, int] | None
    status: str  # ok | background | unlabeled | needs_review | broken
    boxes: list[Box] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return Path(self.name).stem

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "background")


def check_image(path: Path) -> tuple[tuple[int, int] | None, str | None]:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            return im.size, None
    except Exception as exc:  # noqa: BLE001 - any decoder error means a broken file
        return None, f"{type(exc).__name__}: {exc}"


def parse_label_file(
    label_path: Path, image_name: str, num_classes: int
) -> tuple[list[Box], list[Issue], int]:
    """Returns (valid boxes, issues, number of non-empty lines)."""
    boxes: list[Box] = []
    issues: list[Issue] = []
    seen: set[tuple] = set()
    lines = [
        (i, ln.strip())
        for i, ln in enumerate(label_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
        if ln.strip()
    ]
    for lineno, line in lines:
        where = f"line {lineno}: '{line}'"
        parts = line.split()
        if len(parts) != 5:
            issues.append(Issue(image_name, "bad_format", f"{where} (expected 5 fields)", "dropped"))
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            issues.append(Issue(image_name, "bad_format", f"{where} (not numeric)", "dropped"))
            continue
        if not all(math.isfinite(v) for v in vals) or vals[0] != int(vals[0]):
            issues.append(Issue(image_name, "bad_format", f"{where} (NaN/inf or non-integer class)", "dropped"))
            continue
        cls = int(vals[0])
        if not 0 <= cls < num_classes:
            issues.append(
                Issue(image_name, "unknown_class", f"{where} (class {cls}, valid 0..{num_classes - 1})", "dropped")
            )
            continue
        x, y, w, h = vals[1:]
        if w <= 0 or h <= 0:
            issues.append(Issue(image_name, "degenerate_box", f"{where} (w/h <= 0)", "dropped"))
            continue
        x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        outside = x1 < -TOL or y1 < -TOL or x2 > 1 + TOL or y2 > 1 + TOL
        cx1, cy1, cx2, cy2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        nw, nh = cx2 - cx1, cy2 - cy1
        if nw < MIN_SIDE or nh < MIN_SIDE:
            issues.append(Issue(image_name, "degenerate_box", f"{where} (empty after clipping)", "dropped"))
            continue
        box = Box(cls, (cx1 + cx2) / 2, (cy1 + cy2) / 2, nw, nh)
        if outside:
            issues.append(
                Issue(image_name, "out_of_range", f"{where} -> clipped to '{box.to_line()}'", "fixed")
            )
        key = (box.cls, round(box.x, 5), round(box.y, 5), round(box.w, 5), round(box.h, 5))
        if key in seen:
            issues.append(Issue(image_name, "duplicate_box", where, "dropped"))
            continue
        seen.add(key)
        boxes.append(box)
    return boxes, issues, len(lines)


def validate_image(image_path: Path, labels_dir: Path, num_classes: int) -> ImageReport:
    size, err = check_image(image_path)
    name = image_path.name
    if err:
        return ImageReport(name, image_path, None, "broken", issues=[Issue(name, "broken_image", err, "excluded")])
    label_path = labels_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        return ImageReport(
            name, image_path, size, "unlabeled",
            issues=[Issue(name, "missing_label", "no .txt file; objects may be present, needs annotation", "excluded")],
        )
    boxes, issues, n_lines = parse_label_file(label_path, name, num_classes)
    if n_lines == 0:
        issues.append(Issue(name, "empty_label", "empty .txt, treated as background image", "info"))
        return ImageReport(name, image_path, size, "background", [], issues)
    if not boxes:
        issues.append(Issue(name, "no_valid_boxes", "all rows were invalid, needs manual review", "excluded"))
        return ImageReport(name, image_path, size, "needs_review", [], issues)
    return ImageReport(name, image_path, size, "ok", boxes, issues)


def validate_dataset(input_dir: Path, num_classes: int) -> tuple[list[ImageReport], list[Issue]]:
    images_dir, labels_dir = input_dir / "images", input_dir / "labels"
    images = list_images(images_dir)
    stems = Counter(p.stem for p in images)
    dup = [s for s, c in stems.items() if c > 1]
    if dup:
        raise ValueError(f"Images with the same stem but different extensions: {dup}")
    reports = [validate_image(p, labels_dir, num_classes) for p in images]
    extra: list[Issue] = []
    if labels_dir.exists():
        for lf in sorted(labels_dir.glob("*.txt")):
            if lf.stem not in stems:
                extra.append(Issue(lf.name, "orphan_label", "label without image", "info"))
    return reports, extra


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a YOLO dataset (read-only).")
    ap.add_argument("--input", required=True, help="dir with images/, labels/, classes.txt")
    args = ap.parse_args(argv)
    root = Path(args.input)
    classes = read_classes(root / "classes.txt")
    reports, extra = validate_dataset(root, len(classes))
    issues = [i for r in reports for i in r.issues] + extra
    for i in issues:
        print(f"[{i.kind}] {i.image}: {i.detail} -> {i.action}")
    status = Counter(r.status for r in reports)
    print(f"\nImages: {len(reports)} | " + ", ".join(f"{k}: {v}" for k, v in sorted(status.items())))
    return 1 if any(i.action != "info" for i in issues) else 0


if __name__ == "__main__":
    sys.exit(main())
