"""Train and evaluate a matched stock/enhanced pair. See BENCHMARK.md."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from yolov8_head import EnhancedDetectHead, patch_yolov8_detection_head


class EnhancedTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        # Initializing the extra CPU layers must not advance the training RNG.
        with torch.random.fork_rng(devices=[]):
            return patch_yolov8_detection_head(model)


def smoke_data(root: Path) -> Path:
    """Use separate generated images and known (non-teacher) boxes for each split."""
    for split, count in (("train", 4), ("val", 2)):
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for i in range(count):
            x, y = 16 + 8 * i, 20 if split == "train" else 40
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.circle(image, (x, y), 8, (0, 200, 0), -1)
            if not cv2.imwrite(str(images / f"{i}.png"), image):
                raise OSError(f"Could not write image {split}/{i}")
            (labels / f"{i}.txt").write_text(f"0 {x / 64} {y / 64} 0.25 0.25\n")
    data = root / "smoke.yaml"
    data.write_text(
        f"path: {json.dumps(root.as_posix())}\ntrain: images/train\nval: images/val\nnames: [green_apple]\n"
    )
    return data


@torch.inference_mode()
def latency(model, size: int, warmup: int, repeats: int) -> dict:
    """Measure a single forward on an already resident FP32 input, excluding NMS."""
    model.eval().float()
    device = next(model.parameters()).device
    image = torch.zeros((1, 3, size, size), device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        model(image)
    sync()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        model(image)
        sync()
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": statistics.median(durations),
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or platform.machine(),
        "warmup": warmup,
        "repeats": repeats,
        "method": "Batch 1 FP32 forward only, resident zeros, perf_counter_ns, CUDA synchronized per call",
    }


def run_pair(args) -> None:
    root = args.output.resolve()
    if not args.smoke and not args.data.is_file():
        raise FileNotFoundError(args.data)
    root.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        data = smoke_data(root / "synthetic")
        args.labels = "Synthetic circles with exact generated boxes (smoke test only)"
        args.model, args.epochs, args.size, args.batch, args.device = (
            "yolov8n.yaml",
            1,
            64,
            2,
            "cpu",
        )
    else:
        data = args.data.resolve(strict=True)
    shared = {
        "data": str(data),
        "imgsz": args.size,
        "batch": args.batch,
        "device": args.device,
        "workers": 0,
        "seed": args.seed,
        "deterministic": True,
        "project": str(root),
        "plots": False,
        "half": False,
        "exist_ok": False,
    }
    training = {
        "epochs": args.epochs,
        "patience": 0,
        "amp": False,
        "optimizer": "SGD",
        "hsv_h": 0.0,
        "hsv_s": 0.15,
        "hsv_v": 0.20,
        "fliplr": 0.50,
        "flipud": 0.0,
        "degrees": 5.0,
        "translate": 0.05,
        "scale": 0.20,
        "mosaic": 0.10,
        "erasing": 0.10,
    }
    evaluation = {"split": "val", "conf": 0.001, "iou": 0.7, "max_det": 300}
    settings = {
        "model": args.model,
        "labels": args.labels,
        "smoke": args.smoke,
        "common": shared,
        "training": training,
        "evaluation": evaluation,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "platform": platform.platform(),
    }
    (root / "settings.json").write_text(json.dumps(settings, indent=2))
    reports = {}
    for name, trainer in (("stock", DetectionTrainer), ("enhanced", EnhancedTrainer)):
        torch.manual_seed(args.seed)
        model = YOLO(args.model)
        model.train(trainer=trainer, name=name, **shared, **training)
        checkpoint = Path(model.trainer.best)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        best = YOLO(str(checkpoint))
        del model
        if isinstance(best.model.model[-1], EnhancedDetectHead) != (name == "enhanced"):
            raise RuntimeError(f"Wrong detection head in {checkpoint}")
        params = sum(p.numel() for p in best.model.parameters())
        metrics = best.val(name=f"{name}_val", **shared, **evaluation)
        precision, recall = float(metrics.box.mp), float(metrics.box.mr)
        record = {
            "variant": name,
            "settings": settings,
            "checkpoint": str(checkpoint),
            "parameters": params,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0,
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "latency": latency(best.model, args.size, args.warmup, args.repeats),
        }
        reports[name] = record
        del best, metrics
        (root / f"{name}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
    (root / "comparison.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for this pair"
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument(
        "--labels",
        help="Origin of the validation labels, e.g. teacher name and version",
    )
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0", help="cpu or one CUDA index")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if not args.smoke and not (args.data and args.labels):
        parser.error("full runs require --data and --labels")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("choose cpu or one CUDA device index")
    if (
        min(args.epochs, args.size, args.batch, args.warmup, args.repeats) < 1
        or args.size % 32
    ):
        parser.error("use positive settings and a resolution divisible by 32")
    run_pair(args)
