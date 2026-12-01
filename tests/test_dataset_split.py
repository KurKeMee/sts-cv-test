import argparse
from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.prepare_dataset import prepare, split_names

NAMES = [f"img_{i:02d}.png" for i in range(30)]


def test_split_is_deterministic_and_order_independent():
    a = split_names(NAMES, seed=42)
    b = split_names(list(reversed(NAMES)), seed=42)
    assert a == b


def test_different_seed_changes_split():
    assert split_names(NAMES, seed=1) != split_names(NAMES, seed=2)


def test_splits_are_disjoint_and_complete():
    s = split_names(NAMES, seed=42)
    all_names = s["train"] + s["val"] + s["test"]
    assert sorted(all_names) == sorted(NAMES)
    assert len(set(all_names)) == len(NAMES)
    assert all(len(s[k]) > 0 for k in s)


def test_too_few_images_raises():
    with pytest.raises(ValueError):
        split_names(["a", "b"], seed=0)


def make_raw(root: Path, n: int = 10, unlabeled: int = 2) -> Path:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.txt").write_text("car\nbus\n")
    for i in range(n):
        Image.new("RGB", (80, 60), "gray").save(root / "images" / f"i{i}.png")
        if i >= unlabeled:
            (root / "labels" / f"i{i}.txt").write_text("0 0.5 0.5 0.3 0.3\n5 0.5 0.5 0.3 0.3\n")
    return root


def test_prepare_end_to_end(tmp_path):
    raw = make_raw(tmp_path / "raw")
    before = sorted(p.name for p in raw.rglob("*"))
    args = argparse.Namespace(
        input=str(raw), output=str(tmp_path / "out"), reports=str(tmp_path / "rep"),
        seed=42, val_ratio=0.15, test_ratio=0.15,
    )
    summary = prepare(args)
    assert summary["excluded"] == 2
    assert sum(summary["split"].values()) == 8
    assert sorted(p.name for p in raw.rglob("*")) == before  # input untouched

    out = tmp_path / "out"
    cfg = yaml.safe_load((out / "dataset.yaml").read_text())
    assert cfg["nc"] == 2 and cfg["names"] == {0: "car", 1: "bus"}
    assert "path" not in cfg  # no absolute paths
    for split in ("train", "val", "test"):
        for lbl in (out / "labels" / split).glob("*.txt"):
            assert all(line.split()[0] in {"0", "1"} for line in lbl.read_text().splitlines())
            assert len(lbl.read_text().splitlines()) == 1  # unknown class 5 was dropped
        assert len(list((out / "images" / split).iterdir())) == len(list((out / "labels" / split).iterdir()))
    assert (tmp_path / "rep" / "manifest.sha256").exists()
    assert (tmp_path / "rep" / "dataset_report.md").exists()
