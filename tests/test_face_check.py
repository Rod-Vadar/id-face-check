import unittest
from unittest.mock import Mock, patch

import face_check


class CameraTests(unittest.TestCase):
    @patch("face_check.cv.VideoCapture")
    def test_failed_open_releases_camera(self, video_capture):
        capture = video_capture.return_value
        capture.isOpened.return_value = False
        camera = face_check.Camera()

        self.assertFalse(camera.open())
        capture.release.assert_called_once()
        self.assertIsNone(camera.capture)

    def test_failed_read_returns_none(self):
        camera = face_check.Camera()
        camera.capture = Mock()
        camera.capture.read.return_value = (False, None)

        self.assertIsNone(camera.read())


class FaceEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = face_check.FaceEngine.__new__(face_check.FaceEngine)
        self.engine.face_detector = Mock()
        self.frame = Mock()
        self.frame.shape = (480, 640, 3)

    def test_rejects_zero_or_multiple_faces(self):
        for faces in (None, ["first", "second"]):
            with self.subTest(faces=faces):
                self.engine.face_detector.detect.return_value = (1, faces)
                self.assertIsNone(self.engine.detect_face(self.frame))

    def test_returns_the_only_detected_face(self):
        self.engine.face_detector.detect.return_value = (1, ["face"])

        self.assertEqual(self.engine.detect_face(self.frame), "face")
        self.engine.face_detector.setInputSize.assert_called_once_with((640, 480))


if __name__ == "__main__":
    unittest.main()
