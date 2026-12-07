"""6D pose estimation: a detector (exported yolo26 or fcos run) + an exported zebra_pose run.

With the RealSense D405 (default) the camera matrix comes from the device and the aligned depth can
refine the poses (--icp). Image sources need --intrinsics (a BOP camera.json).

    python examples/infer_zebra_pose.py runs/zebra_pose/export runs/fcos/export            # D405 live
    python examples/infer_zebra_pose.py runs/zebra_pose/export runs/yolo26/export --icp     # with depth ICP
    python examples/infer_zebra_pose.py runs/zebra_pose/export runs/fcos/export \\
        --source scene/rgb --intrinsics dataset/camera.json --save out/ --no-show
"""

import numpy as np

from _common import parser, run
from itaca_model_train.camera import Frame
from itaca_model_train.inference import load_detector
from itaca_model_train.models.zebra_pose.draw import draw_results
from itaca_model_train.models.zebra_pose.inference.pipeline import PosePipeline


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.add_argument("pose_export", help="export folder of a zebra_pose run")
    p.add_argument("detector_export", help="export folder of a yolo26 or fcos run")
    p.add_argument("--score", type=float, default=0.3, help="minimum detection score")
    p.add_argument("--all", action="store_true", help="every detection instead of the best one per object")
    p.add_argument("--icp", action="store_true", help="refine with the depth image (RealSense sources)")
    args = p.parse_args()
    pipeline = PosePipeline.from_export(args.pose_export, load_detector(args.detector_export, args.score),
                                        max_instances_per_object=None if args.all else 1, use_icp=args.icp)

    def process(frame: Frame) -> np.ndarray:
        if frame.K is None:
            raise SystemExit("image sources need --intrinsics (camera matrix) for pose estimation")
        depth = frame.depth_mm if args.icp and frame.depth_mm.any() else None
        poses = pipeline(frame.color_bgr, frame.K, depth)
        for pose in poses:  # R (3x3, model to camera), t in metres, T = 4x4 transform
            x, y, z = pose.t
            print(f"frame {frame.frame_number}: {pose.name} score {pose.score:.2f} "
                  f"t = ({x:.3f}, {y:.3f}, {z:.3f}) m{' (ICP)' if pose.refined else ''}")
        return draw_results(frame.color_bgr, poses, frame.K, pipeline)

    run(args, process)


if __name__ == "__main__":
    main()
