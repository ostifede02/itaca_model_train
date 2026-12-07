"""Camera input for inference: Intel RealSense (D405 by default), ``.bag`` recordings, or image files.

* colour (BGR) and depth aligned to the colour image;
* camera matrix and distortion read from the device (or the ``.bag`` file);
* optional depth post-processing (spatial, temporal, hole filling);
* recording to and playback from ``.bag`` files;
* a warning when the measured distance is outside the D405 working range (7-50 cm).

``pyrealsense2`` is imported when a camera is created, not when this module is imported.
:func:`iter_frames` gives the same :class:`Frame` objects for every source.

Example::

    with RealSenseCamera(width=640, height=480, fps=30) as cam:
        frame = cam.read()
        results = pipeline(frame.color_bgr, frame.K, frame.depth_mm)
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from itaca_model_train.units import D405_MAX_DEPTH_M, D405_MIN_DEPTH_M, outside_range, realsense_depth_to_mm

log = logging.getLogger(__name__)


@dataclass
class CameraIntrinsics:
    """Pinhole intrinsics of the colour stream (depth is aligned to it)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "none"
    coeffs: list[float] = field(default_factory=lambda: [0.0] * 5)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass
class Frame:
    """One aligned RGB-D frame."""

    color_bgr: np.ndarray  #: (H, W, 3) uint8
    depth_raw: np.ndarray  #: (H, W) uint16, aligned to colour
    depth_mm: np.ndarray  #: (H, W) float64 millimetres, 0 = no measurement
    K: np.ndarray | None  #: (3, 3); None for images without intrinsics
    timestamp_ms: float
    frame_number: int

    def median_depth_m(self, mask: np.ndarray | None = None) -> float:
        """Median valid depth in metres (inside ``mask`` if given); NaN if none."""
        depth = self.depth_mm if mask is None else self.depth_mm[mask.astype(bool)]
        valid = depth[depth > 0]
        return float(np.median(valid) / 1000.0) if valid.size else float("nan")


class RealSenseCamera:
    """Context-managed RealSense pipeline returning aligned :class:`Frame` objects.

    Args:
        width, height, fps: stream settings (applied to colour and depth).
        serial: select a device by serial number.
        record_to: record the session to this ``.bag`` file.
        playback_from: read frames from this ``.bag`` file instead of a device.
        realtime: for playback, drop frames to keep real time (False = every frame).
        repeat: for playback, loop the file.
        spatial_filter, temporal_filter, hole_filling: depth post-processing.
        min_depth_m, max_depth_m: working range for :meth:`check_range` (D405 by default).
    """

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30, serial: str | None = None,
                 record_to: str | Path | None = None, playback_from: str | Path | None = None,
                 realtime: bool = False, repeat: bool = False, spatial_filter: bool = True,
                 temporal_filter: bool = True, hole_filling: bool = False,
                 min_depth_m: float = D405_MIN_DEPTH_M, max_depth_m: float = D405_MAX_DEPTH_M) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as error:
            raise ImportError("RealSenseCamera needs pyrealsense2: pip install pyrealsense2") from error
        if record_to and playback_from:
            raise ValueError("record_to and playback_from are exclusive")
        self._rs = rs
        self.width, self.height, self.fps = width, height, fps
        self.serial = serial
        self.record_to = Path(record_to) if record_to else None
        self.playback_from = Path(playback_from) if playback_from else None
        self.realtime, self.repeat = realtime, repeat
        self.min_depth_m, self.max_depth_m = min_depth_m, max_depth_m
        self._filters = []
        if spatial_filter or temporal_filter:
            self._filters.append(rs.disparity_transform(True))
            if spatial_filter:
                self._filters.append(rs.spatial_filter())
            if temporal_filter:
                self._filters.append(rs.temporal_filter())
            self._filters.append(rs.disparity_transform(False))
        if hole_filling:
            self._filters.append(rs.hole_filling_filter())
        self._pipeline = None
        self._align = None
        self.intrinsics: CameraIntrinsics | None = None
        self.depth_units_m: float = 0.001
        self._warned_range = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> RealSenseCamera:
        rs = self._rs
        config = rs.config()
        if self.playback_from is not None:
            if not self.playback_from.exists():
                raise FileNotFoundError(self.playback_from)
            config.enable_device_from_file(str(self.playback_from), repeat_playback=self.repeat)
        else:
            if self.serial:
                config.enable_device(self.serial)
            config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            if self.record_to is not None:
                self.record_to.parent.mkdir(parents=True, exist_ok=True)
                config.enable_record_to_file(str(self.record_to))
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(config)
        device = profile.get_device()
        if self.playback_from is not None:
            device.as_playback().set_real_time(self.realtime)
        self.depth_units_m = float(device.first_depth_sensor().get_depth_scale())
        self._align = rs.align(rs.stream.color)
        color = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = CameraIntrinsics(color.width, color.height, color.fx, color.fy, color.ppx, color.ppy,
                                           str(color.model), list(color.coeffs))
        if any(abs(c) > 1e-9 for c in color.coeffs):
            log.info("colour stream has distortion %s %s; poses use the pinhole model", color.model, color.coeffs)
        log.info("RealSense %s started: %dx%d, depth unit %.6f m", device.get_info(rs.camera_info.name),
                 color.width, color.height, self.depth_units_m)
        return self

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def __enter__(self) -> RealSenseCamera:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def K(self) -> np.ndarray:
        if self.intrinsics is None:
            raise RuntimeError("camera not started")
        return self.intrinsics.K

    # ------------------------------------------------------------------ frames
    def read(self, timeout_ms: int = 5000) -> Frame | None:
        """Next aligned frame; None at the end of a (non-repeating) playback file."""
        if self._pipeline is None:
            raise RuntimeError("camera not started (use start() or a with-block)")
        if self.playback_from is not None:
            ok, frames = self._pipeline.try_wait_for_frames(timeout_ms)
            if not ok:
                return None
        else:
            frames = self._pipeline.wait_for_frames(timeout_ms)
        frames = self._align.process(frames)
        depth = frames.get_depth_frame()
        color = frames.get_color_frame()
        if not depth or not color:
            return None
        for f in self._filters:
            depth = f.process(depth)
        depth_raw = np.asanyarray(depth.get_data()).copy()
        color_bgr = np.asanyarray(color.get_data()).copy()
        if color.get_profile().format() == self._rs.format.rgb8:  # bag files may store RGB
            color_bgr = color_bgr[:, :, ::-1].copy()
        return Frame(color_bgr, depth_raw, realsense_depth_to_mm(depth_raw, self.depth_units_m), self.K,
                     float(frames.get_timestamp()), int(frames.get_frame_number()))

    def frames(self):
        """Iterate over frames until the playback ends (or forever for a live camera)."""
        while True:
            frame = self.read()
            if frame is None:
                if self.playback_from is not None:
                    return
                continue
            yield frame

    def check_range(self, distance_m: float) -> bool:
        """Warn (once) if ``distance_m`` is outside the working range; return True if inside."""
        if np.isnan(distance_m):
            return True
        if outside_range(distance_m, self.min_depth_m, self.max_depth_m):
            if not self._warned_range:
                warnings.warn(f"object at {distance_m * 100:.1f} cm is outside the camera working range "
                              f"({self.min_depth_m * 100:.0f}-{self.max_depth_m * 100:.0f} cm); "
                              "depth and pose may be unreliable", stacklevel=2)
                self._warned_range = True
            return False
        return True


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _load_intrinsics(path: str | Path) -> np.ndarray:
    """Camera matrix from a BOP ``camera.json`` (``fx, fy, cx, cy``) or a ``scene_camera.json`` entry (``cam_K``)."""
    data = json.loads(Path(path).read_text())
    if "cam_K" in data:
        return np.asarray(data["cam_K"], dtype=np.float64).reshape(3, 3)
    return np.array([[data["fx"], 0.0, data["cx"]], [0.0, data["fy"], data["cy"]], [0.0, 0.0, 1.0]])


def iter_frames(source: str = "d405", intrinsics: str | Path | None = None, width: int = 640, height: int = 480,
                fps: int = 30):
    """Frames from ``"d405"`` (a live RealSense camera), a ``.bag`` recording, an image, or a folder of images.

    Images have no depth; their camera matrix comes from ``intrinsics`` (a BOP ``camera.json``), which pose
    estimation needs. Yields :class:`Frame` objects (``depth_mm`` is all zeros for images).
    """
    path = Path(source)
    if source == "d405" or path.suffix == ".bag":
        with RealSenseCamera(width, height, fps, playback_from=path if path.suffix == ".bag" else None) as cam:
            yield from cam.frames()
        return
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if path.is_dir() else [path]
    K = _load_intrinsics(intrinsics) if intrinsics else None
    for number, file in enumerate(files):
        import cv2

        image = cv2.imread(str(file))
        if image is None:
            raise FileNotFoundError(f"cannot read image {file}")
        zeros = np.zeros(image.shape[:2], np.uint16)
        yield Frame(image, zeros, zeros.astype(np.float64), K, 0.0, number)
