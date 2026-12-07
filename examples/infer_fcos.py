"""Object detection with an exported fcos run (ONNX Runtime; the graph includes resizing and NMS).

    itaca-train export runs/fcos                                     # once: writes runs/fcos/export/
    python examples/infer_fcos.py runs/fcos/export                   # live from a RealSense D405
    python examples/infer_fcos.py runs/fcos/export --source image.png --save out/ --no-show
"""

from _common import draw_detections, parser, run
from itaca_model_train.inference import FcosDetector


def main() -> None:
    p = parser(__doc__.splitlines()[0])
    p.add_argument("export_dir", help="export folder of a fcos run")
    p.add_argument("--score", type=float, default=0.3, help="minimum score")
    args = p.parse_args()
    detector = FcosDetector(args.export_dir, score_threshold=args.score)

    def process(frame):
        detections = detector.detect(frame.color_bgr)  # [Detection(obj_id, score, bbox=[x, y, w, h], name)]
        for d in detections:
            print(f"frame {frame.frame_number}: {d.name} (id {d.obj_id}) score {d.score:.2f} box {d.bbox.tolist()}")
        return draw_detections(frame.color_bgr, detections)

    run(args, process)


if __name__ == "__main__":
    main()
