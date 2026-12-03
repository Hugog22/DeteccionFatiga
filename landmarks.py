"""
Módulo de extracción de landmarks faciales con MediaPipe FaceLandmarker (API Tasks).
Devuelve landmarks normalizados y utilidades para convertirlos a píxeles.
"""

import os

import numpy as np
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# Ruta al modelo (relativa al directorio de este archivo)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


class FaceMeshDetector:
    """Detecta face mesh usando FaceLandmarker de MediaPipe Tasks y devuelve landmarks normalizados."""

    def __init__(self, max_faces=1, min_detection_conf=0.5, min_tracking_conf=0.5,
                 model_path=MODEL_PATH):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"No se encuentra el modelo de MediaPipe en '{model_path}'.\n"
                f"Descárgalo desde {MODEL_URL} y colócalo junto a landmarks.py."
            )

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path,
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_conf,
            min_face_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
            output_facial_transformation_matrixes=False,
            output_face_blendshapes=False,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def process(self, frame_rgb, timestamp_s):
        """
        Procesa un frame RGB (numpy array HxWx3, uint8) con su marca de tiempo
        en segundos. Devuelve lista de arrays de landmarks (Nx3, coordenadas
        normalizadas 0-1) o lista vacía si no se detectó cara.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # En modo VIDEO MediaPipe usa el tiempo real entre frames para el
        # tracking y exige timestamps (ms) estrictamente crecientes.
        timestamp_ms = max(int(round(timestamp_s * 1000)), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return []

        return [
            np.array([(lm.x, lm.y, lm.z) for lm in face_lm_list], dtype=np.float64)
            for face_lm_list in result.face_landmarks
        ]

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def landmarks_to_pixel(landmarks, frame_width, frame_height):
    """
    Convierte landmarks normalizados (0-1) a coordenadas de píxel.
    Retorna array Nx2 (x_px, y_px) de enteros.
    """
    pixel_coords = landmarks[:, :2].copy()
    pixel_coords[:, 0] *= frame_width
    pixel_coords[:, 1] *= frame_height
    return np.round(pixel_coords).astype(int)
