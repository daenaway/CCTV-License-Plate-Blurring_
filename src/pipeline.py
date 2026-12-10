import math
from pathlib import Path
import cv2


def preprocess(frame, scale=0.5):
    if not 0 < scale <= 1:
        raise ValueError('scale must be in (0, 1]')
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def restore(box, small_shape, original_shape):
    """Map a detection back to the full frame, rounding outwards before cropping."""
    small_height, small_width = small_shape[:2]
    height, width = original_shape[:2]
    x1, y1, x2, y2 = box
    return (
        max(0, min(width, math.floor(x1 * width / small_width))),
        max(0, min(height, math.floor(y1 * height / small_height))),
        max(0, min(width, math.ceil(x2 * width / small_width))),
        max(0, min(height, math.ceil(y2 * height / small_height))),
    )


def blur(frame, boxes, kernel=15):
    if kernel < 3 or kernel % 2 == 0:
        raise ValueError('kernel must be odd and >=3')
    result = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = restore(box, frame.shape, frame.shape)
        if x2 > x1 and y2 > y1:
            region = result[y1:y2, x1:x2]
            result[y1:y2, x1:x2] = cv2.GaussianBlur(region, (kernel, kernel), 0)
    return result


def process_video(source, output, detector, scale=0.5, kernel=15):
    if not 0 < scale <= 1:
        raise ValueError('scale must be in (0, 1]')
    if kernel < 3 or kernel % 2 == 0:
        raise ValueError('kernel must be odd and >=3')
    output = Path(output)
    if Path(source).resolve() == output.resolve():
        raise ValueError('Output must differ from input')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    capture = cv2.VideoCapture(str(source))
    writer = None
    frame_count = detection_count = 0
    try:
        if not capture.isOpened():
            raise RuntimeError('Cannot open input video')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = preprocess(frame, scale)
            boxes = [restore(box, gray.shape, frame.shape) for box in detector(gray, frame_count)]
            if writer is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                codec = 'MJPG' if output.suffix.lower() == '.avi' else 'mp4v'
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError('Cannot open video writer')
            writer.write(blur(frame, boxes, kernel))
            frame_count += 1
            detection_count += len(boxes)
        if not frame_count:
            raise RuntimeError('No readable frames')
        return {'frames': frame_count, 'detections': detection_count, 'fps': fps}
    finally:
        capture.release()
        if writer is not None:
            writer.release()
