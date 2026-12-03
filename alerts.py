"""
Módulo de alertas: evalúa las métricas y dispara alertas visuales/sonoras.

Todas las condiciones se evalúan en segundos (no en frames), de modo que el
comportamiento no cambia con los FPS reales de la cámara o del procesamiento.
"""

import os
import platform
import shutil
import subprocess
import threading

# Textos en ASCII: las fuentes Hershey de cv2.putText no pueden dibujar
# emojis ni caracteres acentuados (aparecerían como "???").
ALERT_EYES_CLOSED = "OJOS CERRADOS - DESPIERTA!"
ALERT_PERCLOS = "PERCLOS ALTO ({:.0f}%) - SOMNOLENCIA"
ALERT_HEAD_DOWN = "CABECEO DETECTADO - ATENCION!"
ALERT_DISTRACTED = "MIRADA FUERA DE LA CARRETERA"
ALERT_NO_FACE = "ROSTRO NO DETECTADO"


class SustainedCondition:
    """Indica si una condición booleana se mantiene durante al menos N segundos."""

    def __init__(self, min_seconds):
        self.min_seconds = min_seconds
        self._since = None

    def update(self, active, timestamp):
        if not active:
            self._since = None
            return False
        if self._since is None:
            self._since = timestamp
        return timestamp - self._since >= self.min_seconds

    def reset(self):
        self._since = None

    def duration(self, timestamp):
        return 0.0 if self._since is None else timestamp - self._since


class AlertManager:
    """
    Evalúa métricas frame a frame y decide cuándo disparar alertas.
    Exige que cada condición se mantenga un tiempo mínimo para evitar
    falsos positivos (p. ej. un parpadeo normal).
    """

    def __init__(
        self,
        ear_threshold=0.21,
        eyes_closed_seconds=1.3,
        perclos_threshold=40.0,
        perclos_min_coverage=0.5,
        head_pitch_threshold=20.0,
        head_down_seconds=1.0,
        head_yaw_threshold=30.0,
        head_yaw_seconds=2.0,
        face_lost_seconds=2.0,
        sound_enabled=True,
        cooldown_seconds=3.0,
    ):
        self.ear_threshold = ear_threshold
        self.perclos_threshold = perclos_threshold
        self.perclos_min_coverage = perclos_min_coverage
        self.head_pitch_threshold = head_pitch_threshold
        self.head_yaw_threshold = head_yaw_threshold
        self.sound_enabled = sound_enabled
        self.cooldown_seconds = cooldown_seconds

        self._eyes_closed = SustainedCondition(eyes_closed_seconds)
        self._head_down = SustainedCondition(head_down_seconds)
        self._distracted = SustainedCondition(head_yaw_seconds)
        self._face_lost = SustainedCondition(face_lost_seconds)
        self._last_sound_time = None

    def evaluate(self, timestamp, ear_avg, perclos, perclos_coverage, pitch, yaw):
        """
        Evalúa las métricas de un frame con cara detectada.

        timestamp: segundos (monótono). pitch / yaw pueden ser None si la
        pose no se pudo estimar en este frame.

        Devuelve un dict con:
          - alerts: lista de strings con las alertas activas
          - ear_closed: bool, si EAR está por debajo del umbral
          - eyes_closed_seconds: float, tiempo continuo con ojos cerrados
          - head_alert: bool, si la cabeza está fuera de rango en este frame
        """
        alerts = []
        self._face_lost.reset()

        # --- EAR: cierre prolongado ---
        ear_closed = ear_avg < self.ear_threshold
        if self._eyes_closed.update(ear_closed, timestamp):
            alerts.append(ALERT_EYES_CLOSED)

        # --- PERCLOS (solo cuando la ventana tiene datos suficientes) ---
        if perclos_coverage >= self.perclos_min_coverage and perclos > self.perclos_threshold:
            alerts.append(ALERT_PERCLOS.format(perclos))

        # --- Head pose ---
        head_down = pitch is not None and pitch > self.head_pitch_threshold
        distracted = yaw is not None and abs(yaw) > self.head_yaw_threshold

        if self._head_down.update(head_down, timestamp):
            alerts.append(ALERT_HEAD_DOWN)
        if self._distracted.update(distracted, timestamp):
            alerts.append(ALERT_DISTRACTED)

        self._maybe_beep(alerts, timestamp)

        return {
            "alerts": alerts,
            "ear_closed": ear_closed,
            "eyes_closed_seconds": self._eyes_closed.duration(timestamp),
            "head_alert": head_down or distracted,
        }

    def evaluate_no_face(self, timestamp):
        """
        Evalúa un frame sin cara detectada. Que la cara desaparezca durante
        varios segundos (cabeza caída, conductor fuera de cuadro) también es
        motivo de alerta. Devuelve la lista de alertas activas.
        """
        self._eyes_closed.reset()
        self._head_down.reset()
        self._distracted.reset()

        alerts = []
        if self._face_lost.update(True, timestamp):
            alerts.append(ALERT_NO_FACE)
        self._maybe_beep(alerts, timestamp)
        return alerts

    def _maybe_beep(self, alerts, timestamp):
        if not alerts or not self.sound_enabled:
            return
        if (self._last_sound_time is not None
                and timestamp - self._last_sound_time < self.cooldown_seconds):
            return
        self._last_sound_time = timestamp
        play_alert_sound()


_MAC_SOUND = "/System/Library/Sounds/Sosumi.aiff"
_LINUX_SOUND = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"


def play_alert_sound():
    """Reproduce un sonido de alerta sin bloquear el bucle principal."""
    try:
        system = platform.system()
        if system == "Darwin" and shutil.which("afplay") and os.path.exists(_MAC_SOUND):
            _spawn(["afplay", _MAC_SOUND])
        elif system == "Linux" and shutil.which("paplay") and os.path.exists(_LINUX_SOUND):
            _spawn(["paplay", _LINUX_SOUND])
        elif system == "Windows":
            import winsound
            # winsound.Beep bloquea; se ejecuta en un hilo aparte
            threading.Thread(target=winsound.Beep, args=(1000, 500), daemon=True).start()
        else:
            print("\a", end="", flush=True)  # campana del terminal como último recurso
    except Exception:
        pass  # Un fallo de audio nunca debe detener la detección


def _spawn(cmd):
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
