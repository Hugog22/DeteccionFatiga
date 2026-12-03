#!/usr/bin/env python3
"""
main.py — Sistema de Detección de Fatiga al Volante

Ejecuta el pipeline completo:
  Webcam → Face Landmarker → Métricas (EAR, PERCLOS, Head Pose) → Alertas

Uso:
  python main.py                            # webcam en vivo
  python main.py --camera 1                 # otra webcam
  python main.py --video ruta/al/video.mp4  # desde archivo de vídeo
  python main.py --video v.mp4 --no-display # procesado sin ventana

Controles:
  q / ESC  → Salir
  s        → Guardar screenshot
"""

import argparse
import sys
import time
from contextlib import ExitStack

import cv2

import config
from capture import VideoCapture
from landmarks import FaceMeshDetector, landmarks_to_pixel
from metrics import (
    compute_both_ears,
    compute_head_pose,
    PerclosTracker,
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
)
from alerts import AlertManager
from renderer import (
    draw_landmarks_eyes,
    draw_metrics_hud,
    draw_alerts,
    draw_face_not_found,
    draw_fps,
)

WINDOW_NAME = "Deteccion de Fatiga"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Detección de Fatiga al Volante")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=str, default=None,
                        help="Ruta a vídeo (si no se especifica, usa webcam)")
    source.add_argument("--camera", type=int, default=config.CAMERA_INDEX,
                        help=f"Índice de la webcam (por defecto {config.CAMERA_INDEX})")
    parser.add_argument("--no-sound", action="store_true",
                        help="Desactivar alertas sonoras")
    parser.add_argument("--no-display", action="store_true",
                        help="No abrir ventana; las alertas se imprimen por consola")
    return parser.parse_args(argv)


def build_alert_manager(sound_enabled):
    return AlertManager(
        ear_threshold=config.EAR_THRESHOLD,
        eyes_closed_seconds=config.EYES_CLOSED_ALERT_SECONDS,
        perclos_threshold=config.PERCLOS_THRESHOLD,
        perclos_min_coverage=config.PERCLOS_MIN_COVERAGE,
        head_pitch_threshold=config.HEAD_PITCH_THRESHOLD,
        head_down_seconds=config.HEAD_DOWN_ALERT_SECONDS,
        head_yaw_threshold=config.HEAD_YAW_THRESHOLD,
        head_yaw_seconds=config.HEAD_YAW_ALERT_SECONDS,
        face_lost_seconds=config.FACE_LOST_ALERT_SECONDS,
        sound_enabled=sound_enabled,
        cooldown_seconds=config.ALERT_COOLDOWN_SECONDS,
    )


def process_frame(frame, timestamp, detector, perclos_tracker, alert_manager):
    """Procesa un frame (lo anota in situ) y devuelve la lista de alertas activas."""
    h, w = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = detector.process(frame_rgb, timestamp)

    if not faces:
        alerts = alert_manager.evaluate_no_face(timestamp)
        draw_face_not_found(frame)
        draw_alerts(frame, alerts)
        return alerts

    landmarks = faces[0]  # Primera cara detectada

    # --- Métricas ---
    ear_left, ear_right, ear_avg = compute_both_ears(landmarks, w, h)
    perclos = perclos_tracker.update(ear_avg, timestamp)
    coverage = perclos_tracker.coverage
    pose = compute_head_pose(landmarks, w, h)
    pitch, yaw = (pose[0], pose[1]) if pose is not None else (None, None)

    # --- Alertas ---
    result = alert_manager.evaluate(timestamp, ear_avg, perclos, coverage, pitch, yaw)

    # --- Renderizado ---
    landmarks_px = landmarks_to_pixel(landmarks, w, h)
    draw_landmarks_eyes(frame, landmarks_px, LEFT_EYE_IDX, RIGHT_EYE_IDX)
    draw_metrics_hud(frame, ear_left, ear_right, ear_avg, perclos, pose,
                     ear_threshold=config.EAR_THRESHOLD,
                     perclos_threshold=config.PERCLOS_THRESHOLD,
                     perclos_coverage=coverage)
    draw_alerts(frame, result["alerts"])
    return result["alerts"]


def run(args):
    source = args.video if args.video else args.camera
    display = not args.no_display

    with ExitStack() as stack:
        cam = stack.enter_context(
            VideoCapture(source, config.CAMERA_WIDTH, config.CAMERA_HEIGHT))
        detector = stack.enter_context(FaceMeshDetector(
            max_faces=config.MAX_NUM_FACES,
            min_detection_conf=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_conf=config.MIN_TRACKING_CONFIDENCE,
        ))
        if display:
            stack.callback(cv2.destroyAllWindows)

        perclos_tracker = PerclosTracker(
            window_seconds=config.PERCLOS_WINDOW_SECONDS,
            ear_threshold=config.EAR_THRESHOLD,
        )
        alert_manager = build_alert_manager(
            config.SOUND_ALERT_ENABLED and not args.no_sound)

        fps_counter = 0
        fps_display = 0.0
        fps_timer = time.monotonic()
        read_failures = 0
        last_printed_alerts = []

        print("[INFO] Sistema de detección de fatiga iniciado.")
        if display:
            print("[INFO] Pulsa 'q' o ESC para salir, 's' para screenshot.")

        while True:
            success, frame, timestamp = cam.read()
            if not success:
                if cam.is_file:
                    print("[INFO] Fin del vídeo.")
                    break
                read_failures += 1
                if read_failures >= config.CAMERA_MAX_READ_FAILURES:
                    print("[ERROR] La cámara ha dejado de enviar imágenes.", file=sys.stderr)
                    return 1
                time.sleep(0.05)
                continue
            read_failures = 0

            alerts = process_frame(frame, timestamp, detector,
                                   perclos_tracker, alert_manager)

            if alerts != last_printed_alerts:
                if alerts:
                    print(f"[ALERTA] t={timestamp:.1f}s: " + " | ".join(alerts))
                last_printed_alerts = alerts

            # --- FPS ---
            fps_counter += 1
            elapsed = time.monotonic() - fps_timer
            if elapsed >= 1.0:
                fps_display = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.monotonic()

            if not display:
                continue

            draw_fps(frame, fps_display)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q o ESC
                break
            if key == ord("s"):
                filename = f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.png"
                if cv2.imwrite(filename, frame):
                    print(f"[INFO] Screenshot guardado: {filename}")
                else:
                    print(f"[ERROR] No se pudo guardar {filename}", file=sys.stderr)
            # Cerrar con el botón de la ventana
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

    print("[INFO] Sistema cerrado.")
    return 0


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Interrumpido por el usuario.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
