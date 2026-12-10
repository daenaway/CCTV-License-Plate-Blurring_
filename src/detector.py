from pathlib import Path
import sys
import cv2
import numpy as np

class YOLOv7Detector:
    def __init__(self, repo, weights, device='cpu', size=960, conf=0.5, iou=0.5):
        repo = Path(repo).resolve()
        weights = Path(weights).resolve()
        if not (repo / 'models/experimental.py').is_file():
            raise FileNotFoundError(f'Official YOLOv7 checkout was not found at {repo}')
        if not weights.is_file():
            raise FileNotFoundError(f'Provide trusted custom license plate weights at {weights}')
        sys.path.insert(0, str(repo))
        import torch
        from models.experimental import attempt_load
        from utils.general import non_max_suppression, scale_coords, check_img_size
        from utils.datasets import letterbox
        from utils.torch_utils import select_device

        self.torch = torch
        self.device = select_device(device)
        self.model = attempt_load(str(weights), map_location=self.device).eval()
        self.stride = int(self.model.stride.max())
        self.size = check_img_size(size, s=self.stride)
        self.nms = non_max_suppression
        self.scale_coords = scale_coords
        self.letterbox = letterbox
        self.confidence_threshold = conf
        self.iou_threshold = iou

    def __call__(self, gray_frame, _frame_index):
        image = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
        padded = self.letterbox(image, self.size, stride=self.stride)[0]
        # YOLOv7 expects RGB in channel-first form, scaled to [0, 1].
        rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
        tensor = self.torch.from_numpy(rgb_chw).to(self.device).float().unsqueeze(0) / 255
        with self.torch.inference_mode():
            detections = self.nms(self.model(tensor)[0], self.confidence_threshold,
                                  self.iou_threshold, classes=[0])[0]
            if len(detections):
                detections[:, :4] = self.scale_coords(tensor.shape[2:], detections[:, :4], image.shape)
            return detections[:, :4].cpu().tolist()
