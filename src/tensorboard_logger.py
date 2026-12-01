"""TensorBoard logging for Ultralytics YOLO runs (local SummaryWriter, no server/account)."""
from __future__ import annotations

import math
from pathlib import Path

# Ultralytics metric keys -> stable TensorBoard tags.
METRIC_TAGS = {
    "metrics/precision(B)": "val/precision",
    "metrics/recall(B)": "val/recall",
    "metrics/mAP50(B)": "val/mAP50",
    "metrics/mAP50-95(B)": "val/mAP50-95",
}
# Files Ultralytics writes into the run dir; logged as images at the end of training.
ARTIFACT_PATTERNS = [
    ("confusion_matrix", "confusion_matrix*.png", 2),
    ("curves", "results.png", 1),
    ("curves", "*_curve.png", 4),
    ("val_labels", "val_batch*_labels.jpg", 2),
    ("val_predictions", "val_batch*_pred.jpg", 2),
]


def _make_writer(log_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        try:
            from tensorboardX import SummaryWriter  # type: ignore
        except ImportError as exc:
            raise RuntimeError("TensorBoard logging needs `tensorboard` and `torch` (see requirements.txt)") from exc
    return SummaryWriter(log_dir=str(log_dir))


class TBLogger:
    def __init__(self, log_dir: str | Path, writer=None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = writer if writer is not None else _make_writer(self.log_dir)

    def scalars(self, values: dict, step: int) -> None:
        for tag, v in values.items():
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                self.writer.add_scalar(tag, v, step)

    def text(self, tag: str, text: str, step: int = 0) -> None:
        self.writer.add_text(tag, text, step)

    def image_array(self, tag: str, array, step: int = 0) -> None:
        """array: HxWx3 uint8 (RGB)."""
        self.writer.add_image(tag, array, step, dataformats="HWC")

    def image_file(self, tag: str, path: str | Path, step: int = 0) -> None:
        import numpy as np
        from PIL import Image

        with Image.open(path) as im:
            self.image_array(tag, np.asarray(im.convert("RGB")), step)

    def log_run_images(self, save_dir: str | Path, step: int) -> list[str]:
        """Log confusion matrix, curves and validation prediction grids found in save_dir."""
        logged: list[str] = []
        for group, pattern, limit in ARTIFACT_PATTERNS:
            for f in sorted(Path(save_dir).glob(pattern))[:limit]:
                self.image_file(f"{group}/{f.stem}", f, step)
                logged.append(f.name)
        return logged

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()


def make_ultralytics_callbacks(logger: TBLogger) -> dict:
    """Callbacks to register with `model.add_callback(event, fn)`."""

    def on_train_epoch_end(trainer) -> None:
        try:
            items = trainer.label_loss_items(trainer.tloss, prefix="train")
        except Exception:  # noqa: BLE001 - never break training because of logging
            return
        logger.scalars(items, trainer.epoch + 1)

    def on_fit_epoch_end(trainer) -> None:
        metrics = {METRIC_TAGS.get(k, k): v for k, v in trainer.metrics.items()}
        logger.scalars(metrics, trainer.epoch + 1)  # includes val losses and lr/pg*

    return {"on_train_epoch_end": on_train_epoch_end, "on_fit_epoch_end": on_fit_epoch_end}
