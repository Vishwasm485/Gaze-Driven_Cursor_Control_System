import pygame
import cv2
import mediapipe as mp
import numpy as np
import os
import sys
import subprocess
import math
import time
import subprocess


def resource_path(relative):
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, relative)
    return os.path.join(os.path.dirname(__file__), "..", relative)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = resource_path("assets")
AUDIO_FILE = os.path.join(ASSETS_DIR, "main.wav")
GAZE_APP = os.path.join(BASE_DIR, "realtime_cursor.py")

WIDTH, HEIGHT = 1280, 720
PREVIEW_X, PREVIEW_Y = 80, 130
PREVIEW_W, PREVIEW_H = 820, 460

BG = (8, 12, 20)
CYAN = (0, 255, 255)
GREEN = (0, 220, 150)
WHITE = (240, 240, 240)
DARK = (30, 30, 30)

pygame.init()
pygame.mixer.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("GAZE-DRIVEN CURSOR CONTROL SYSTEM")
clock = pygame.time.Clock()

audio_playing = False
if os.path.exists(AUDIO_FILE):
    pygame.mixer.music.load(AUDIO_FILE)
    pygame.mixer.music.set_volume(0.7)
    pygame.mixer.music.play()
    audio_playing = True

cap = cv2.VideoCapture(1)
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

FONT_BIG = pygame.font.SysFont("segoeui", 28, bold=True)
FONT = pygame.font.SysFont("segoeui", 18)
FONT_BTN = pygame.font.SysFont("segoeui", 22, bold=True)
FONT_HUD = pygame.font.SysFont("consolas", 15)

BTN_RECT = pygame.Rect(480, 620, 320, 55)

def draw_button(text, hover=False):
    color = (0, 200, 140) if hover else (0, 160, 110)
    pygame.draw.rect(screen, color, BTN_RECT, border_radius=10)
    label = FONT_BTN.render(text, True, WHITE)
    screen.blit(label, label.get_rect(center=BTN_RECT.center))

def draw_rules():
    pygame.draw.rect(screen, (235, 235, 235), (930, 130, 300, 460), border_radius=8)
    screen.blit(FONT_BIG.render("System Rules", True, (0, 0, 0)), (1005, 150))
    rules = [
        "• Keep face centered",
        "• Avoid sudden movement",
        "• Maintain eye contact",
        "• Blink to click",
        "• Long blink hides preview",
        "• Complete full scan",
        "• Start system after scan"
    ]
    y = 220
    for r in rules:
        screen.blit(FONT.render(r, True, DARK), (950, y))
        y += 42

PHASE_SCAN = 0
PHASE_READY = 1
ui_phase = PHASE_SCAN

scan_progress = 0.0
SCAN_SPEED = 0.003
pulse_phase = 0.0

running = True
while running:
    clock.tick(30)
    mouse_pos = pygame.mouse.get_pos()

    if audio_playing and not pygame.mixer.music.get_busy():
        audio_playing = False

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if (
            event.type == pygame.MOUSEBUTTONDOWN
            and ui_phase == PHASE_READY
            and BTN_RECT.collidepoint(mouse_pos)
        ):
            cap.release()
            pygame.quit()
            subprocess.Popen([sys.executable, GAZE_APP], cwd=BASE_DIR)
            sys.exit()

    screen.fill(BG)

    screen.blit(FONT_BIG.render("GAZE-DRIVEN CURSOR CONTROL SYSTEM", True, CYAN), (360, 30))
    screen.blit(FONT.render("Biometric Facial Scan", True, WHITE), (470, 80))

    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)
        h, w, _ = frame.shape

        if res.multi_face_landmarks:
            scan_progress = min(1.0, scan_progress + SCAN_SPEED)
            pulse_phase += 0.05
            cutoff_y = int(scan_progress * h)
            face = res.multi_face_landmarks[0]

            for i, lm in enumerate(face.landmark):
                x = int(lm.x * w)
                y = int(lm.y * h)
                if y <= cutoff_y:
                    r = int(1 + 0.6 * math.sin(pulse_phase + i * 0.03))
                    cv2.circle(frame, (x, y), r, (0, 255, 255), -1)

            cv2.line(frame, (0, cutoff_y), (w, cutoff_y), (0, 255, 200), 3)
        else:
            scan_progress = 0.0

        frame = cv2.resize(frame, (PREVIEW_W, PREVIEW_H))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = np.rot90(frame)
        surface = pygame.surfarray.make_surface(frame)

        pygame.draw.rect(
            screen, CYAN,
            (PREVIEW_X - 2, PREVIEW_Y - 2, PREVIEW_W + 4, PREVIEW_H + 4), 2
        )
        screen.blit(surface, (PREVIEW_X, PREVIEW_Y))

    draw_rules()

    screen.blit(
        FONT_HUD.render("PHASE: VERIFYING BIOMETRICS", True, CYAN),
        (PREVIEW_X, PREVIEW_Y - 25)
    )

    if scan_progress >= 1.0:
        ui_phase = PHASE_READY

    if ui_phase == PHASE_READY:
        draw_button("▶ START SYSTEM", BTN_RECT.collidepoint(mouse_pos))

    pygame.display.flip()

cap.release()
pygame.quit()
