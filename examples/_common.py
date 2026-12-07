"""Shared by the inference examples: command line, frame source (RealSense D405 by default) and display."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from itaca_model_train.camera import Frame, iter_frames
from itaca_model_train.inference import Detection


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--source", default="d405",
                   help="d405 (live RealSense, default), a .bag recording, an image or a folder of images")
    p.add_argument("--intrinsics", help="camera.json (fx, fy, cx, cy) for image sources; pose estimation needs it")
    p.add_argument("--save", type=Path, help="write the annotated frames to this folder")
    p.add_argument("--no-show", action="store_true", help="do not open a window (headless)")
    return p


def frames(args: argparse.Namespace) -> Iterator[Frame]:
    return iter_frames(args.source, args.intrinsics)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = image.copy()
    for d in detections:
        x, y, w, h = (int(v) for v in d.bbox)
        cv2.rectangle(out, (x, y), (x + w, y + h), (2, 68, 250), 2)
        cv2.putText(out, f"{d.name or d.obj_id} {d.score:.2f}", (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (2, 68, 250), 1, cv2.LINE_AA)
    return out


def run(args: argparse.Namespace, process: Callable[[Frame], np.ndarray]) -> None:
    """Annotate every frame with ``process``; show and/or save the result. Press q to quit."""
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    for frame in frames(args):
        annotated = process(frame)
        if args.save:
            cv2.imwrite(str(args.save / f"{frame.frame_number:06d}.png"), annotated)
        if not args.no_show:
            cv2.imshow("itaca", annotated)
            if cv2.waitKey(1 if args.source == "d405" else 0) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
