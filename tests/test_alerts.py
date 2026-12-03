import unittest

import alerts
from alerts import AlertManager


def mgr(**kw):
    kw.setdefault("sound_enabled", False)
    return AlertManager(**kw)


def run(am, seconds, fps=30, t0=0.0, **metrics):
    vals = dict(ear_avg=0.3, perclos=0.0, perclos_coverage=1.0, pitch=0.0, yaw=0.0)
    vals.update(metrics)
    out = None
    n = int(seconds * fps)
    for i in range(n + 1):
        out = am.evaluate(t0 + i / fps, **vals)
    return out, t0 + n / fps


class TestAlertManager(unittest.TestCase):
    def test_normal_driving_no_alerts(self):
        out, _ = run(mgr(), 5)
        self.assertEqual(out["alerts"], [])

    def test_blink_does_not_alert(self):
        out, _ = run(mgr(), 0.4, ear_avg=0.1)
        self.assertNotIn(alerts.ALERT_EYES_CLOSED, out["alerts"])

    def test_prolonged_closure_alerts(self):
        out, _ = run(mgr(eyes_closed_seconds=1.3), 1.5, ear_avg=0.1)
        self.assertIn(alerts.ALERT_EYES_CLOSED, out["alerts"])

    def test_closure_time_is_fps_independent(self):
        for fps in (10, 30, 60):
            out, _ = run(mgr(eyes_closed_seconds=1.3), 1.0, fps=fps, ear_avg=0.1)
            self.assertNotIn(alerts.ALERT_EYES_CLOSED, out["alerts"], fps)
            out, _ = run(mgr(eyes_closed_seconds=1.3), 1.5, fps=fps, ear_avg=0.1)
            self.assertIn(alerts.ALERT_EYES_CLOSED, out["alerts"], fps)

    def test_head_down_alerts_head_up_does_not(self):
        out, _ = run(mgr(), 2, pitch=30.0)
        self.assertIn(alerts.ALERT_HEAD_DOWN, out["alerts"])
        out, _ = run(mgr(), 2, pitch=-30.0)
        self.assertEqual(out["alerts"], [])

    def test_mirror_check_is_not_nodding(self):
        out, _ = run(mgr(head_yaw_seconds=2.0), 1.0, yaw=45.0)
        self.assertEqual(out["alerts"], [])
        out, _ = run(mgr(head_yaw_seconds=2.0), 2.5, yaw=-45.0)
        self.assertEqual(out["alerts"], [alerts.ALERT_DISTRACTED])

    def test_pose_unavailable(self):
        out, _ = run(mgr(), 2, pitch=None, yaw=None)
        self.assertEqual(out["alerts"], [])

    def test_perclos_requires_coverage(self):
        out, _ = run(mgr(), 0.1, perclos=90.0, perclos_coverage=0.05)
        self.assertEqual(out["alerts"], [])
        out, _ = run(mgr(), 0.1, perclos=90.0, perclos_coverage=0.9)
        self.assertEqual(len(out["alerts"]), 1)

    def test_face_lost_alerts_and_resets(self):
        am = mgr(face_lost_seconds=2.0)
        _, t = run(am, 1.0, ear_avg=0.1)
        self.assertEqual(am.evaluate_no_face(t + 0.1), [])
        self.assertEqual(am.evaluate_no_face(t + 2.5), [alerts.ALERT_NO_FACE])
        # Al reaparecer la cara, el contador de ojos cerrados empieza de cero
        out = am.evaluate(t + 2.6, 0.1, 0.0, 1.0, 0.0, 0.0)
        self.assertEqual(out["alerts"], [])

    def test_alert_texts_are_ascii(self):
        for text in (alerts.ALERT_EYES_CLOSED, alerts.ALERT_PERCLOS, alerts.ALERT_HEAD_DOWN,
                     alerts.ALERT_DISTRACTED, alerts.ALERT_NO_FACE):
            text.encode("ascii")

    def test_sound_cooldown(self):
        calls = []
        original = alerts.play_alert_sound
        alerts.play_alert_sound = lambda: calls.append(1)
        try:
            am = mgr(sound_enabled=True, cooldown_seconds=3.0, eyes_closed_seconds=0.5)
            run(am, 5.0, ear_avg=0.1)
        finally:
            alerts.play_alert_sound = original
        self.assertEqual(len(calls), 2)  # t=0.5 y t=3.5


if __name__ == "__main__":
    unittest.main()
