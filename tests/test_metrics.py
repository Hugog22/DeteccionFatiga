import unittest

import cv2
import numpy as np

import metrics

W, H = 1280, 720


def _eye_landmarks(width, height, eye_w=60.0, eye_h=12.0):
    """Landmarks normalizados con ojos de tamaño conocido en píxeles."""
    lm = np.zeros((478, 3))

    def put(i, x, y):
        lm[i] = (x / width, y / height, 0.0)

    for idx, cx in ((metrics.LEFT_EYE_IDX, 400), (metrics.RIGHT_EYE_IDX, 250)):
        cy = 200
        put(idx["outer"], cx - eye_w / 2, cy)
        put(idx["inner"], cx + eye_w / 2, cy)
        for top, bot, dx in (("top1", "bottom1", -10), ("top2", "bottom2", 10)):
            put(idx[top], cx + dx, cy - eye_h / 2)
            put(idx[bot], cx + dx, cy + eye_h / 2)
    return lm


def _pose_landmarks(pitch_down_deg, yaw_deg):
    """Proyecta el modelo 3D con una rotación conocida (convenio cámara)."""
    rot = (cv2.Rodrigues(np.array([0.0, np.radians(yaw_deg), 0.0]))[0]
           @ cv2.Rodrigues(np.array([np.radians(-pitch_down_deg), 0.0, 0.0]))[0])
    k = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1.0]])
    pts, _ = cv2.projectPoints(metrics.FACE_3D_MODEL, cv2.Rodrigues(rot)[0],
                               np.array([0.0, 0.0, 3000.0]), k, None)
    pts = pts.reshape(-1, 2)
    lm = np.zeros((478, 3))
    for i, idx in enumerate(metrics.FACE_2D_LANDMARK_IDX):
        lm[idx, :2] = (pts[i, 0] / W, pts[i, 1] / H)
    return lm


class TestEAR(unittest.TestCase):
    def test_ear_matches_pixel_geometry(self):
        _, _, ear = metrics.compute_both_ears(_eye_landmarks(W, H), W, H)
        self.assertAlmostEqual(ear, 12.0 / 60.0, places=6)

    def test_ear_independent_of_aspect_ratio(self):
        values = [metrics.compute_both_ears(_eye_landmarks(w, h), w, h)[2]
                  for w, h in ((1280, 720), (640, 480), (720, 1280))]
        for v in values:
            self.assertAlmostEqual(v, values[0], places=6)

    def test_degenerate_eye_returns_zero(self):
        lm = np.zeros((478, 3))
        self.assertEqual(metrics.compute_ear(lm, metrics.LEFT_EYE_IDX, W, H), 0.0)


class TestPerclos(unittest.TestCase):
    def test_constant_rate(self):
        tr = metrics.PerclosTracker(window_seconds=10, ear_threshold=0.2)
        for i in range(300):  # 10 s a 30 fps, 1 de cada 4 frames cerrado
            tr.update(0.1 if i % 4 == 0 else 0.3, i / 30.0)
        self.assertAlmostEqual(tr.value, 25.0, delta=1.0)

    def test_time_weighted_with_variable_fps(self):
        tr = metrics.PerclosTracker(window_seconds=10, ear_threshold=0.2)
        t = 0.0
        # 1 s cerrado muestreado a 5 fps, 1 s abierto a 50 fps
        for _ in range(5):
            tr.update(0.1, t); t += 0.2
        for _ in range(50):
            tr.update(0.3, t); t += 0.02
        tr.update(0.3, t)
        self.assertAlmostEqual(tr.value, 50.0, delta=2.0)

    def test_window_purges_old_samples(self):
        tr = metrics.PerclosTracker(window_seconds=5, ear_threshold=0.2)
        for i in range(150):  # 5 s cerrados
            tr.update(0.1, i / 30.0)
        for i in range(150, 450):  # 10 s abiertos
            tr.update(0.3, i / 30.0)
        self.assertEqual(tr.value, 0.0)

    def test_coverage_and_gaps(self):
        tr = metrics.PerclosTracker(window_seconds=10, ear_threshold=0.2)
        self.assertEqual(tr.coverage, 0.0)
        for i in range(31):
            tr.update(0.3, i / 30.0)
        self.assertAlmostEqual(tr.coverage, 0.1, places=3)
        tr.update(0.3, 6.0)  # hueco de ~5 s sin cara: no cuenta
        self.assertAlmostEqual(tr.coverage, 0.1, places=3)


class TestHeadPose(unittest.TestCase):
    def test_frontal_is_zero(self):
        pitch, yaw, roll = metrics.compute_head_pose(_pose_landmarks(0, 0), W, H)
        for v in (pitch, yaw, roll):
            self.assertAlmostEqual(v, 0.0, delta=0.5)

    def test_head_down_is_positive_pitch(self):
        for down in (10, 25, 40):
            pitch, yaw, _ = metrics.compute_head_pose(_pose_landmarks(down, 0), W, H)
            self.assertAlmostEqual(pitch, down, delta=1.0)
            self.assertAlmostEqual(yaw, 0.0, delta=1.0)

    def test_head_up_is_negative_pitch(self):
        pitch, _, _ = metrics.compute_head_pose(_pose_landmarks(-15, 0), W, H)
        self.assertAlmostEqual(pitch, -15, delta=1.0)

    def test_yaw(self):
        for turn in (-35, 20):
            pitch, yaw, _ = metrics.compute_head_pose(_pose_landmarks(0, turn), W, H)
            self.assertAlmostEqual(yaw, turn, delta=1.0)
            self.assertAlmostEqual(pitch, 0.0, delta=1.0)

    def test_model_left_right_matches_mediapipe(self):
        # 33 / 61 (lado izquierdo de la imagen) deben tener x negativa en el modelo
        idx = metrics.FACE_2D_LANDMARK_IDX
        model = dict(zip(idx, metrics.FACE_3D_MODEL))
        self.assertLess(model[33][0], 0)
        self.assertLess(model[61][0], 0)
        self.assertGreater(model[263][0], 0)
        self.assertGreater(model[291][0], 0)


if __name__ == "__main__":
    unittest.main()
