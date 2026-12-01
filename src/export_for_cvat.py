"""Build files for CVAT: annotations in "YOLO 1.1" format + labels JSON.

    python -m src.export_for_cvat --input test_data/traffic_v5_mini --output cvat

Annotations are the *cleaned* labels (same rules as prepare_dataset). Images without a label file
get an empty .txt here only so that CVAT lists them; this does not mean "background".
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from .prepare_dataset import PALETTE
from .utils import read_classes
from .validate_labels import validate_dataset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="cvat")
    args = ap.parse_args(argv)
    inp, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    names = read_classes(inp / "classes.txt")
    reports, _ = validate_dataset(inp, len(names))
    reports = [r for r in reports if r.status != "broken"]

    labels = [
        {"name": n, "color": "#%02x%02x%02x" % PALETTE[i % len(PALETTE)], "attributes": []}
        for i, n in enumerate(names)
    ]
    (out / "cvat_labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    with zipfile.ZipFile(out / "cvat_annotations_yolo11.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("obj.names", "\n".join(names) + "\n")
        z.writestr(
            "obj.data",
            f"classes = {len(names)}\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n",
        )
        z.writestr("train.txt", "".join(f"data/obj_train_data/{r.name}\n" for r in reports))
        for r in reports:
            z.writestr(f"obj_train_data/{r.stem}.txt", "".join(b.to_line() + "\n" for b in r.boxes))
    print(f"{len(reports)} images -> {out / 'cvat_annotations_yolo11.zip'}, {out / 'cvat_labels.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
