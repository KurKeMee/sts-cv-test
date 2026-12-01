"""Build files for CVAT import: "Ultralytics YOLO Detection 1.0" (default) or "YOLO 1.1" + labels JSON.

    python -m src.export_for_cvat --input test_data/traffic_v5_mini --output cvat

Annotations are the *cleaned* labels (same rules as prepare_dataset). Images without a label file
get an empty .txt here only so that CVAT lists them; this does not mean "background".
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import yaml

from .prepare_dataset import PALETTE
from .utils import read_classes
from .validate_labels import validate_dataset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="cvat")
    ap.add_argument("--format", choices=["ultralytics", "yolo11"], default="ultralytics")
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

    zpath = out / f"cvat_annotations_{args.format}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        if args.format == "ultralytics":
            z.writestr("data.yaml", yaml.safe_dump({"names": dict(enumerate(names)), "path": ".", "train": "train.txt"}, allow_unicode=True))
            z.writestr("train.txt", "".join(f"images/train/{r.name}\n" for r in reports))
            for r in reports:
                z.write(r.path, f"images/train/{r.name}")
                z.writestr(f"labels/train/{r.stem}.txt", "".join(b.to_line() + "\n" for b in r.boxes))
        else:
            z.writestr("obj.names", "\n".join(names) + "\n")
            z.writestr("obj.data", f"classes = {len(names)}\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")
            z.writestr("train.txt", "".join(f"data/obj_train_data/{r.name}\n" for r in reports))
            for r in reports:
                z.writestr(f"obj_train_data/{r.stem}.txt", "".join(b.to_line() + "\n" for b in r.boxes))
    print(f"{len(reports)} images -> {zpath}, {out / 'cvat_labels.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
