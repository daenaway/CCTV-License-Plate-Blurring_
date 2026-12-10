"""Blur detected license plates in a video or run a synthetic demo."""

import argparse
import json
from pathlib import Path

from pipeline import process_video

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--demo", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/videos/blurred.avi")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/best.pt")
    parser.add_argument("--repo", type=Path, default=ROOT / "yolov7")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--kernel", type=int, default=15)
    parser.add_argument("--img-size", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.scale <= 1:
        parser.error("--scale must be in (0, 1]")
    if args.kernel < 3 or args.kernel % 2 == 0:
        parser.error("--kernel must be odd and >= 3")
    if args.img_size < 1 or not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error("Image size must be positive and thresholds must be in [0, 1]")

    source = args.source
    if args.demo:
        from tempfile import TemporaryDirectory

        from demo import create_demo

        # Known boxes let the demo exercise the video pipeline without weights.
        with TemporaryDirectory() as directory:
            source, labels = create_demo(Path(directory))

            def detect_demo_plates(gray_frame, frame_index):
                height, width = gray_frame.shape
                return [(left * width, top * height, right * width, bottom * height)
                        for left, top, right, bottom in labels[frame_index]]

            result = process_video(source, args.output, detect_demo_plates, args.scale, args.kernel)
    else:
        from detector import YOLOv7Detector

        detector = YOLOv7Detector(args.repo, args.weights, args.device,
                                  args.img_size, args.conf, args.iou)
        result = process_video(source, args.output, detector, args.scale, args.kernel)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
