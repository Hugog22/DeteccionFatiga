"""
Módulo de captura de vídeo.
Encapsula OpenCV VideoCapture para facilitar reutilización y limpieza.
"""

import time

import cv2


class VideoCapture:
    """
    Wrapper sobre cv2.VideoCapture con configuración de resolución.

    `source` puede ser un índice de cámara (int) o la ruta a un archivo.
    Cada frame leído lleva una marca de tiempo en segundos:
      - webcam: reloj monótono del sistema;
      - archivo: tiempo del vídeo (índice de frame / FPS), de modo que las
        métricas temporales son correctas aunque el procesado vaya más
        rápido o más lento que el tiempo real.
    """

    def __init__(self, source=0, width=1280, height=720):
        self.is_file = not isinstance(source, int)
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            if self.is_file:
                raise RuntimeError(f"No se pudo abrir el archivo de vídeo: {source}")
            raise RuntimeError(f"No se pudo abrir la cámara (índice {source})")

        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # FPS declarado por la fuente (fallback a 30)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0

        self._frame_index = 0

    def read(self):
        """Devuelve (success, frame, timestamp_s). El frame es BGR de OpenCV."""
        success, frame = self.cap.read()
        if self.is_file:
            timestamp = self._frame_index / self.fps
        else:
            timestamp = time.monotonic()
        if success:
            self._frame_index += 1
        return success, frame, timestamp

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
