"""
Módulo de métricas geométricas: EAR, PERCLOS, Head Pose.

Las funciones reciben landmarks normalizados (array Nx3 con x, y en 0-1)
tal y como los devuelve MediaPipe, junto con el tamaño del frame cuando
hace falta convertirlos a píxeles.
"""

from collections import deque

import cv2
import numpy as np


# ============================================================
# Índices de landmarks de MediaPipe Face Landmarker (478 puntos)
# ============================================================

# Ojo izquierdo (desde la perspectiva de la persona)
LEFT_EYE_IDX = {
    "outer": 263,   # comisura externa
    "inner": 362,   # comisura interna
    "top1": 386,    # párpado superior
    "top2": 385,
    "bottom1": 374, # párpado inferior
    "bottom2": 380,
}

# Ojo derecho
RIGHT_EYE_IDX = {
    "outer": 33,
    "inner": 133,
    "top1": 159,
    "top2": 158,
    "bottom1": 145,
    "bottom2": 153,
}

# Modelo 3D genérico de cara (unidades arbitrarias, ~mm) expresado en el
# sistema de coordenadas de cámara de OpenCV: X a la derecha de la imagen,
# Y hacia ABAJO y Z alejándose de la cámara. Usar este convenio hace que una
# cara mirando de frente a la cámara produzca una rotación ~identidad y, por
# tanto, ángulos ~0 en lugar de ~180°.
FACE_3D_MODEL = np.array([
    (0.0, 0.0, 0.0),            # Punta de la nariz
    (0.0, 330.0, 65.0),         # Barbilla
    (-225.0, -170.0, 135.0),    # Comisura externa del ojo (lado izquierdo de la imagen)
    (225.0, -170.0, 135.0),     # Comisura externa del ojo (lado derecho de la imagen)
    (-150.0, 150.0, 125.0),     # Comisura de la boca (lado izquierdo de la imagen)
    (150.0, 150.0, 125.0),      # Comisura de la boca (lado derecho de la imagen)
], dtype=np.float64)

# Índices de MediaPipe correspondientes, en el mismo orden que FACE_3D_MODEL.
# 33 / 61 están en el lado izquierdo de la imagen (lado derecho de la persona)
# y 263 / 291 en el lado derecho de la imagen.
FACE_2D_LANDMARK_IDX = [1, 152, 33, 263, 61, 291]


# ============================================================
# EAR (Eye Aspect Ratio)
# ============================================================

def _to_pixels(points, frame_width, frame_height):
    """Convierte puntos normalizados (..., >=2) a píxeles 2D (float)."""
    pts = np.asarray(points, dtype=np.float64)[..., :2].copy()
    pts[..., 0] *= frame_width
    pts[..., 1] *= frame_height
    return pts


def compute_ear(landmarks, eye_idx, frame_width, frame_height):
    """
    Calcula el Eye Aspect Ratio para un ojo.

    EAR = (|P2-P6| + |P3-P5|) / (2 * |P1-P4|)

    Donde P1-P4 es la distancia horizontal (comisuras)
    y P2-P6, P3-P5 son las distancias verticales (párpados).

    Las distancias se calculan en píxeles: en coordenadas normalizadas X e Y
    están escaladas de forma distinta (ancho vs alto del frame) y el EAR
    dependería de la relación de aspecto de la cámara.
    """
    keys = ("outer", "inner", "top1", "top2", "bottom1", "bottom2")
    p_outer, p_inner, p_top1, p_top2, p_bot1, p_bot2 = _to_pixels(
        [landmarks[eye_idx[k]] for k in keys], frame_width, frame_height
    )

    vert1 = np.linalg.norm(p_top1 - p_bot1)
    vert2 = np.linalg.norm(p_top2 - p_bot2)
    horiz = np.linalg.norm(p_outer - p_inner)

    if horiz < 1e-6:
        return 0.0

    return float((vert1 + vert2) / (2.0 * horiz))


def compute_both_ears(landmarks, frame_width, frame_height):
    """Devuelve (ear_left, ear_right, ear_avg)."""
    ear_left = compute_ear(landmarks, LEFT_EYE_IDX, frame_width, frame_height)
    ear_right = compute_ear(landmarks, RIGHT_EYE_IDX, frame_width, frame_height)
    ear_avg = (ear_left + ear_right) / 2.0
    return ear_left, ear_right, ear_avg


# ============================================================
# PERCLOS
# ============================================================

class PerclosTracker:
    """
    Mantiene una ventana deslizante de registros (timestamp, ojo_cerrado)
    y calcula el % de tiempo con ojos cerrados (PERCLOS).

    Cada muestra se pondera por el tiempo transcurrido hasta la siguiente,
    de modo que el resultado no se sesga si los FPS varían.
    """

    def __init__(self, window_seconds=60.0, ear_threshold=0.21, max_gap_seconds=0.5):
        self.window_seconds = float(window_seconds)
        self.ear_threshold = ear_threshold
        # Huecos mayores que este valor (p. ej. cara no detectada) no se
        # cuentan como tiempo observado.
        self.max_gap_seconds = max_gap_seconds
        # deque de tuplas (timestamp, is_closed: bool)
        self._buffer = deque()

    def reset(self):
        self._buffer.clear()

    def update(self, ear_avg, timestamp):
        """Registra un nuevo frame (timestamp en segundos). Devuelve PERCLOS (0-100%)."""
        is_closed = ear_avg < self.ear_threshold
        self._buffer.append((timestamp, is_closed))

        # Purgar entradas fuera de la ventana temporal
        cutoff = timestamp - self.window_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

        return self.value

    def _durations(self):
        """Itera (duración, cerrado) para cada muestra excepto la última."""
        items = list(self._buffer)
        for (t0, closed), (t1, _) in zip(items, items[1:]):
            dt = t1 - t0
            if 0 < dt <= self.max_gap_seconds:
                yield dt, closed

    @property
    def value(self):
        total = 0.0
        closed_time = 0.0
        for dt, closed in self._durations():
            total += dt
            if closed:
                closed_time += dt
        if total <= 0:
            return 0.0
        return closed_time / total * 100.0

    @property
    def coverage(self):
        """Fracción (0-1) de la ventana para la que hay datos observados."""
        total = sum(dt for dt, _ in self._durations())
        return min(total / self.window_seconds, 1.0) if self.window_seconds > 0 else 1.0


# ============================================================
# Head Pose Estimation (Pitch / Yaw / Roll)
# ============================================================

def compute_head_pose(landmarks, frame_width, frame_height):
    """
    Estima la orientación de la cabeza usando solvePnP.

    Devuelve (pitch, yaw, roll) en grados, o None si no se pudo estimar.
    - pitch positivo = cabeza inclinada hacia abajo (cabeceo)
    - yaw: giro lateral; 0 = mirando a la cámara (el signo indica el lado)
    - roll: inclinación lateral de la cabeza
    """
    image_points = _to_pixels(
        [landmarks[idx] for idx in FACE_2D_LANDMARK_IDX], frame_width, frame_height
    )

    # Parámetros intrínsecos aproximados de la cámara
    focal_length = float(frame_width)
    center = (frame_width / 2.0, frame_height / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))  # Sin distorsión

    success, rotation_vec, _ = cv2.solvePnP(
        FACE_3D_MODEL,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return None

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    angles = cv2.RQDecomp3x3(rotation_mat)[0]

    # En el sistema de cámara (Y abajo), bajar la barbilla es una rotación
    # negativa alrededor de X: se invierte para que "abajo" sea positivo.
    pitch = -float(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    return pitch, yaw, roll
