"""Build a clean train/val/test dataset from the raw mini-sample.

    python -m src.prepare_dataset --input test_data/traffic_v5_mini --output data/processed --seed 42

The input directory is never modified. Output is fully deterministic for a given seed.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from .utils import files_under, read_classes, sha256_file
from .validate_labels import ImageReport, Issue, validate_dataset

SPLITS = ("train", "val", "test")
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128),
]


def split_names(names: list[str], seed: int, val_ratio: float = 0.15, test_ratio: float = 0.15) -> dict[str, list[str]]:
    """Deterministic random split. Sorted first, so the result does not depend on listing order."""
    names = sorted(names)
    n = len(names)
    if n < 3:
        raise ValueError(f"Need at least 3 images to build train/val/test, got {n}")
    n_test = max(1, math.floor(n * test_ratio + 0.5))
    n_val = max(1, math.floor(n * val_ratio + 0.5))
    if n_test + n_val >= n:
        raise ValueError("val/test ratios leave no images for train")
    random.Random(seed).shuffle(names)
    return {
        "test": sorted(names[:n_test]),
        "val": sorted(names[n_test : n_test + n_val]),
        "train": sorted(names[n_test + n_val :]),
    }


def _clean_dir(path: Path) -> None:
    """Remove generated content but keep .gitkeep."""
    if not path.exists():
        return
    for item in path.iterdir():
        if item.name == ".gitkeep":
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()


def draw_boxes(report: ImageReport, class_names: list[str], dst: Path, max_side: int = 1280) -> None:
    with Image.open(report.path) as im:
        im = im.convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)))
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    lw = max(2, im.width // 500)
    for b in report.boxes:
        x1, y1, x2, y2 = (b.xyxy()[0] * im.width, b.xyxy()[1] * im.height, b.xyxy()[2] * im.width, b.xyxy()[3] * im.height)
        color = PALETTE[b.cls % len(PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        label = class_names[b.cls]
        tb = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle([tb[0], tb[1] - 2, tb[2] + 2, tb[3]], fill=color)
        draw.text((x1 + 1, y1 - 1), label, fill=(0, 0, 0), font=font)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=85)


def write_manifest(output: Path, manifest: Path) -> int:
    """sha256sum-compatible manifest (paths relative to the processed dir)."""
    rels = files_under(output)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(f"{sha256_file(output / r)}  {r}\n" for r in rels), encoding="utf-8")
    return len(rels)


def build_report(
    path: Path, args: argparse.Namespace, class_names: list[str], reports: list[ImageReport],
    extra_issues: list[Issue], split: dict[str, list[str]], by_name: dict[str, ImageReport], n_files: int,
) -> None:
    status = Counter(r.status for r in reports)
    all_issues = [i for r in reports for i in r.issues] + extra_issues
    kinds = Counter((i.kind, i.action) for i in all_issues)
    L: list[str] = ["# Отчёт по данным", ""]
    L += [
        f"Источник: `{Path(args.input).as_posix()}` (не изменяется) · seed: `{args.seed}` · "
        f"доли val/test: {args.val_ratio}/{args.test_ratio}",
        "",
        "## 1. Что было во входных данных",
        "",
        "| Статус | Изображений |",
        "|---|---|",
        f"| Всего изображений | {len(reports)} |",
        f"| Разметка корректна (после исправлений) | {status['ok']} |",
        f"| Пустой `.txt` (фон) | {status['background']} |",
        f"| **Нет `.txt` — требуется разметка** | {status['unlabeled']} |",
        f"| Все строки невалидны — нужна ручная проверка | {status['needs_review']} |",
        f"| Битые изображения | {status['broken']} |",
        "",
        "## 2. Найденные проблемы",
        "",
    ]
    if kinds:
        L += ["| Тип | Действие | Кол-во |", "|---|---|---|"]
        L += [f"| `{k}` | {a} | {c} |" for (k, a), c in sorted(kinds.items())]
    else:
        L.append("Проблем не найдено.")
    fixes = [i for i in all_issues if i.action in ("fixed", "dropped")]
    if fixes:
        L += ["", "### Исправленные и удалённые строки", ""]
        L += [f"- `{i.image}` — **{i.kind}** ({i.action}): {i.detail}" for i in fixes]
    excluded = [r for r in reports if not r.usable]
    L += ["", "## 3. Исключены из train/val/test", ""]
    if excluded:
        L += [
            "Для этих изображений нельзя считать отсутствие разметки признаком «объектов нет», "
            "поэтому они не попали в выборки. Их нужно доразметить (например, в CVAT) и повторно "
            "запустить подготовку данных.",
            "",
        ]
        L += [f"- `{r.name}` — {r.status}: {r.issues[0].detail}" for r in excluded]
    else:
        L.append("Нет.")
    L += ["", "## 4. Разбиение", "", "| Split | Изображений | Боксов |", "|---|---|---|"]
    per_class: dict[str, Counter] = {}
    for s in SPLITS:
        c = Counter(b.cls for n in split[s] for b in by_name[n].boxes)
        per_class[s] = c
        L.append(f"| {s} | {len(split[s])} | {sum(c.values())} |")
    L += ["", "### Боксов по классам", "", "| id | Класс | " + " | ".join(SPLITS) + " |", "|---|---|" + "---|" * len(SPLITS)]
    for i, name in enumerate(class_names):
        L.append(f"| {i} | {name} | " + " | ".join(str(per_class[s][i]) for s in SPLITS) + " |")
    absent = [class_names[i] for i in range(len(class_names)) if sum(per_class[s][i] for s in SPLITS) == 0]
    if absent:
        L += ["", "> Классы без единого размеченного бокса во всей выборке: " + ", ".join(absent) + "."]
    missing = [(s, class_names[i]) for s in ("val", "test") for i in range(len(class_names)) if per_class[s][i] == 0]
    if missing:
        L += [
            "",
            "> Внимание: выборка маленькая, а разбиение случайное (не стратифицированное). "
            "В val/test нет примеров части классов, метрики по ним не определены: "
            + ", ".join(f"{s}: {c}" for s, c in missing[:40])
            + ("…" if len(missing) > 40 else ""),
        ]
    L += [
        "",
        "## 5. Артефакты",
        "",
        f"- Визуализация боксов: `reports/samples/<split>/` ({sum(len(v) for v in split.values())} файлов)",
        f"- Манифест: `reports/manifest.sha256` ({n_files} файлов), проверка: "
        "`cd data/processed && sha256sum -c ../../reports/manifest.sha256`",
        "- Полный список проблем: `reports/issues.csv`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")


def prepare(args: argparse.Namespace) -> dict:
    inp, out, rep = Path(args.input), Path(args.output), Path(args.reports)
    class_names = read_classes(inp / "classes.txt")
    reports, extra = validate_dataset(inp, len(class_names))
    by_name = {r.name: r for r in reports}
    usable = [r.name for r in reports if r.usable]
    split = split_names(usable, args.seed, args.val_ratio, args.test_ratio)

    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    (out / "dataset.yaml").unlink(missing_ok=True)
    samples = rep / "samples"
    _clean_dir(samples)

    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
        for name in split[s]:
            r = by_name[name]
            shutil.copy2(r.path, out / "images" / s / name)
            (out / "labels" / s / f"{r.stem}.txt").write_text(
                "".join(b.to_line() + "\n" for b in r.boxes), encoding="utf-8"
            )
            draw_boxes(r, class_names, samples / s / f"{r.stem}.jpg")

    # No `path:` key: Ultralytics then resolves train/val/test relative to this file's directory.
    (out / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "train": "images/train", "val": "images/val", "test": "images/test",
                "nc": len(class_names), "names": dict(enumerate(class_names)),
            },
            sort_keys=False, allow_unicode=True,
        ),
        encoding="utf-8",
    )

    n_files = write_manifest(out, rep / "manifest.sha256")
    all_issues = [i for r in reports for i in r.issues] + extra
    with open(rep / "issues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "kind", "action", "detail"])
        w.writerows([i.image, i.kind, i.action, i.detail] for i in all_issues)
    build_report(rep / "dataset_report.md", args, class_names, reports, extra, split, by_name, n_files)
    return {"split": {k: len(v) for k, v in split.items()}, "excluded": len(reports) - len(usable)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    summary = prepare(ap.parse_args(argv))
    print(f"split sizes: {summary['split']}, excluded images: {summary['excluded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
