"""
Configuración centralizada de umbrales y parámetros del sistema.
Ajusta estos valores según tu cámara y condiciones de iluminación.

Los tiempos se expresan en segundos para que el comportamiento no dependa
de los FPS reales de la cámara.
"""

# === Cámara ===
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
# Lecturas fallidas consecutivas de la webcam antes de abortar
CAMERA_MAX_READ_FAILURES = 30

# === MediaPipe Face Landmarker ===
MAX_NUM_FACES = 1
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# === EAR (Eye Aspect Ratio) ===
# Umbral por debajo del cual se considera que el ojo está cerrado.
# El EAR se calcula en píxeles, así que no depende de la resolución.
# Valores típicos: 0.18 - 0.25. Ajustar experimentalmente.
EAR_THRESHOLD = 0.21

# Tiempo continuo con EAR bajo para considerar "cierre prolongado"
# (un parpadeo normal dura ~0.1-0.4 s).
EYES_CLOSED_ALERT_SECONDS = 1.3

# === PERCLOS ===
# Ventana temporal en segundos para calcular PERCLOS
PERCLOS_WINDOW_SECONDS = 60

# Umbral de PERCLOS (%) para disparar alerta.
PERCLOS_THRESHOLD = 40.0

# Fracción mínima de la ventana con datos antes de evaluar PERCLOS
# (evita alertas al arrancar, cuando un solo parpadeo pesa demasiado).
PERCLOS_MIN_COVERAGE = 0.5

# === Pose de cabeza (Head Pose) ===
# Pitch (cabeceo) en grados: positivo = cabeza inclinada hacia abajo.
# Si la cámara está muy por debajo o por encima de la cara, el pitch en
# reposo no será 0: ajusta este umbral en consecuencia.
HEAD_PITCH_THRESHOLD = 20.0
HEAD_DOWN_ALERT_SECONDS = 1.0

# Yaw (giro lateral) en grados, valor absoluto. Mirar los retrovisores es
# normal, por eso se exige que el giro se mantenga más tiempo.
HEAD_YAW_THRESHOLD = 30.0
HEAD_YAW_ALERT_SECONDS = 2.0

# === Rostro no detectado ===
# Si no se detecta cara durante este tiempo se emite una alerta.
FACE_LOST_ALERT_SECONDS = 2.0

# === Alertas ===
# Activar alerta sonora
SOUND_ALERT_ENABLED = True

# Cooldown entre alertas sonoras en segundos (evitar spam)
ALERT_COOLDOWN_SECONDS = 3.0
