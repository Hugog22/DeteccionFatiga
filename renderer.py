"""
Módulo de renderizado: dibuja métricas y alertas sobre el frame de vídeo.

Nota: cv2.putText solo dibuja ASCII; no uses emojis ni acentos en los textos.
"""

import cv2


# Colores (BGR)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
CYAN = (255, 255, 0)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_landmarks_eyes(frame, landmarks_px, left_idx, right_idx):
    """Dibuja los puntos de los ojos sobre el frame."""
    for eye_idx in (left_idx, right_idx):
        for idx in eye_idx.values():
            x, y = landmarks_px[idx]
            cv2.circle(frame, (int(x), int(y)), 2, CYAN, -1)


def draw_metrics_hud(frame, ear_left, ear_right, ear_avg, perclos, pose,
                     ear_threshold, perclos_threshold, perclos_coverage=1.0):
    """
    Dibuja el panel de métricas en la esquina superior izquierda.
    `pose` es (pitch, yaw, roll) o None si no se pudo estimar.
    """
    # Fondo semitransparente solo en la región del HUD
    x0, y0_box, x1, y1_box = 10, 10, 400, 150
    roi = frame[y0_box:y1_box, x0:x1]
    if roi.size:
        dark = roi.copy()
        dark[:] = BLACK
        cv2.addWeighted(dark, 0.6, roi, 0.4, 0, roi)

    ear_color = GREEN if ear_avg >= ear_threshold else RED

    y0 = 35
    dy = 25
    cv2.putText(frame, f"EAR L: {ear_left:.3f}  R: {ear_right:.3f}",
                (20, y0), FONT, 0.55, WHITE, 1)

    cv2.putText(frame, f"EAR AVG: {ear_avg:.3f}",
                (20, y0 + dy), FONT, 0.6, ear_color, 2)

    perclos_color = (GREEN if perclos < perclos_threshold * 0.75
                     else YELLOW if perclos < perclos_threshold else RED)
    label = f"PERCLOS: {perclos:.1f}%"
    if perclos_coverage < 1.0:
        label += f"  (ventana {perclos_coverage * 100:.0f}%)"
    cv2.putText(frame, label, (20, y0 + 2 * dy), FONT, 0.6, perclos_color, 2)

    if pose is not None:
        pitch, yaw, roll = pose
        pose_text = f"Pitch: {pitch:.1f}  Yaw: {yaw:.1f}  Roll: {roll:.1f}"
    else:
        pose_text = "Pose: n/d"
    cv2.putText(frame, pose_text, (20, y0 + 3 * dy), FONT, 0.5, WHITE, 1)

    # Barra visual de PERCLOS
    bar_x, bar_y, bar_w, bar_h = 20, y0 + 4 * dy - 10, 300, 15
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), WHITE, 1)
    fill_w = int(bar_w * min(max(perclos, 0.0) / 100.0, 1.0))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), perclos_color, -1)
    # Marca del umbral
    thr_x = bar_x + int(bar_w * min(perclos_threshold / 100.0, 1.0))
    cv2.line(frame, (thr_x, bar_y - 3), (thr_x, bar_y + bar_h + 3), RED, 2)


def draw_alerts(frame, alerts):
    """Dibuja alertas prominentes en la parte inferior de la pantalla."""
    if not alerts:
        return

    h, w = frame.shape[:2]

    # Marco rojo en los bordes
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 8)

    for i, alert_text in enumerate(alerts):
        y_pos = h - 50 - i * 40
        # Sombra
        cv2.putText(frame, alert_text, (52, y_pos + 2), FONT, 0.9, BLACK, 3)
        # Texto
        cv2.putText(frame, alert_text, (50, y_pos), FONT, 0.9, RED, 2)


def draw_face_not_found(frame):
    """Muestra mensaje centrado cuando no se detecta cara."""
    h, w = frame.shape[:2]
    text = "No se detecta rostro"
    (tw, th), _ = cv2.getTextSize(text, FONT, 1.0, 2)
    cv2.putText(frame, text, ((w - tw) // 2, (h + th) // 2), FONT, 1.0, YELLOW, 2)


def draw_fps(frame, fps):
    h, w = frame.shape[:2]
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 130, 30), FONT, 0.6, GREEN, 2)
