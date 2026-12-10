import tempfile
import unittest
from pathlib import Path
import cv2
from demo import create_demo
from pipeline import process_video
from dataset import validate_labels


class IntegrationTest(unittest.TestCase):
    def test_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, labels = create_demo(folder)
            def detector(gray, index):
                h, w = gray.shape
                return [[x*w, y*h, X*w, Y*h] for x, y, X, Y in labels[index]]
            output = folder/'result.avi'
            result = process_video(source, output, detector)
            self.assertEqual(result['frames'], 45)
            cap = cv2.VideoCapture(str(output))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 45)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 640)
            cap.release()
            with self.assertRaises(FileExistsError):
                process_video(source, output, detector)

    def test_edge_labels_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'label.txt'
            path.write_text('0 0.99 0.5 0.1 0.2')
            row = validate_labels(path)[0]
            self.assertAlmostEqual(row[1]+row[3]/2, 1)
            path.write_text('0 nan 0.5 0.1 0.2')
            with self.assertRaises(ValueError):
                validate_labels(path)
