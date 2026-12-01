"""YOLO experiment with local TensorBoard logging.

    python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run
    python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import yaml

from .tensorboard_logger import TBLogger, make_ultralytics_callbacks
from .utils import dataset_fingerprint, git_info, list_images, set_seed, timestamp

DEFAULTS = {
    "experiment": {"name": "yolo", "seed": 42},
    "model": "yolov8n.pt",
    "train": {"epochs": 3, "imgsz": 640, "batch": 4, "workers": 2, "device": "cpu", "plots": True},
    "predict_examples": {"count": 4, "conf": 0.25},
}


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path, args: argparse.Namespace) -> dict:
    cfg = deep_merge(DEFAULTS, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.name is not None:
        cfg["experiment"]["name"] = args.name
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    return cfg


def inspect_dataset(data_yaml: Path) -> dict:
    """Check that dataset.yaml is consistent with files on disk; return a summary."""
    if not data_yaml.exists():
        raise SystemExit(f"dataset yaml not found: {data_yaml}. Run `python -m src.prepare_dataset` first.")
    d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = data_yaml.parent / (d.get("path") or ".")
    names = d.get("names")
    n_names = len(names)
    if d.get("nc") is not None and d["nc"] != n_names:
        raise SystemExit(f"nc={d['nc']} does not match {n_names} class names")
    splits: dict[str, dict] = {}
    for s in ("train", "val", "test"):
        if s not in d:
            continue
        img_dir = root / d[s]
        if not img_dir.is_dir():
            raise SystemExit(f"split '{s}': directory not found: {img_dir}")
        images = list_images(img_dir)
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        missing = [p.name for p in images if not (lbl_dir / f"{p.stem}.txt").exists()]
        if not images:
            raise SystemExit(f"split '{s}' has no images")
        if missing:
            raise SystemExit(f"split '{s}': images without label files: {missing[:3]}...")
        splits[s] = {"images": len(images), "dir": img_dir}
    if "train" not in splits or "val" not in splits:
        raise SystemExit("dataset.yaml must define train and val")
    return {"root": root, "names": names, "splits": splits}


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def collect_meta(cfg: dict, args: argparse.Namespace, ds: dict, run_name: str) -> dict:
    return {
        "run_name": run_name,
        "argv": sys.argv[1:],
        "git": git_info(),
        "dataset": {
            "yaml": Path(args.data).as_posix(),
            "fingerprint_sha256": dataset_fingerprint(ds["root"]),
            "images": {k: v["images"] for k, v in ds["splits"].items()},
            "num_classes": len(ds["names"]),
        },
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{p: package_version(p) for p in ("ultralytics", "torch", "tensorboard")},
        },
    }


def fenced(text: str) -> str:  # TensorBoard text tab renders markdown
    return "    " + text.replace("\n", "\n    ")


def log_setup(logger: TBLogger, cfg: dict, meta: dict) -> None:
    logger.text("config/yaml", fenced(yaml.safe_dump(cfg, sort_keys=False)))
    logger.text("config/meta", fenced(json.dumps(meta, indent=2, ensure_ascii=False)))


def log_predictions(logger: TBLogger, model, val_dir: Path, cfg: dict, imgsz: int, step: int) -> None:
    n = cfg["predict_examples"]["count"]
    sources = [str(p) for p in list_images(val_dir)[:n]]
    if not sources:
        return
    results = model.predict(source=sources, imgsz=imgsz, conf=cfg["predict_examples"]["conf"], verbose=False)
    for i, r in enumerate(results):
        logger.image_array(f"predictions/val_{i}", r.plot()[..., ::-1], step)  # BGR -> RGB


def run(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config), args)
    data_yaml = Path(args.data)
    ds = inspect_dataset(data_yaml)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)

    git = git_info()
    prefix = "dryrun-" if args.dry_run else ""
    run_name = f"{prefix}{cfg['experiment']['name']}_{timestamp()}_{git['short']}"
    runs_dir = Path(args.runs_dir)
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    meta = collect_meta(cfg, args, ds, run_name)
    (run_dir / "config.snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        logger = TBLogger(run_dir / "tb")
    except RuntimeError as exc:
        if not args.dry_run:
            raise
        logger = None
        print(f"[dry-run] WARNING: {exc}")
    if logger:
        log_setup(logger, cfg, meta)

    print(f"run dir:   {run_dir.as_posix()}")
    print(f"git:       {git['short']} (dirty={git['dirty']})")
    print(f"dataset:   {meta['dataset']['images']} images, sha256={meta['dataset']['fingerprint_sha256'][:12]}")
    print(f"model:     {cfg['model']}  train args: {cfg['train']}")

    if args.dry_run:
        if logger:
            logger.close()
        print("[dry-run] config and dataset are valid; training skipped.")
        print(f"[dry-run] view logs: tensorboard --logdir {runs_dir.as_posix()}")
        return 0

    from ultralytics import YOLO  # imported lazily so dry-run works without the heavy stack

    model = YOLO(cfg["model"])
    for event, fn in make_ultralytics_callbacks(logger).items():
        model.add_callback(event, fn)

    train_args = dict(cfg["train"])
    train_args.update(
        data=str(data_yaml.resolve()), seed=seed,
        project=str(runs_dir.resolve()), name=run_name, exist_ok=True,
    )
    try:
        model.train(**train_args)
        save_dir = run_dir
        epochs = train_args["epochs"]
        logger.log_run_images(save_dir, epochs)
        log_predictions(logger, model, ds["splits"]["val"]["dir"], cfg, train_args["imgsz"], epochs)

        if "test" in ds["splits"]:  # best.pt is loaded into `model` after training
            m = model.val(
                data=str(data_yaml.resolve()), split="test", imgsz=train_args["imgsz"],
                batch=train_args["batch"], device=train_args["device"],
                project=str(run_dir.resolve()), name="test_eval", exist_ok=True, plots=True,
            )
            logger.scalars(
                {"test/precision": m.box.mp, "test/recall": m.box.mr,
                 "test/mAP50": m.box.map50, "test/mAP50-95": m.box.map},
                epochs,
            )
            logger.log_run_images(run_dir / "test_eval", epochs)
    finally:
        logger.close()
    print(f"done. checkpoints: {(run_dir / 'weights').as_posix()}")
    print(f"view logs: tensorboard --logdir {runs_dir.as_posix()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="path to dataset.yaml")
    ap.add_argument("--dry-run", action="store_true", help="validate config/dataset, create run dir, skip training")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device")
    ap.add_argument("--name")
    ap.add_argument("--seed", type=int)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
