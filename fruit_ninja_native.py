import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import random
import os
import urllib.request
import ssl
import time

# --- CONFIGURATION ---
WIDTH, HEIGHT = 1280, 720
SMOOTHING = 0.6  # 0 to 1, higher = smoother but more lag
GAME_LIVES = 3
FRUIT_SPAWN_RATE = 0.05
# Inversion Settings - Flip these if tracking is backwards
INVERT_X = True 
INVERT_Y = True
MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HAND_MODEL_PATH = "hand_landmarker.task"
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Iris landmarks indices
LEFT_IRIS = [468]
RIGHT_IRIS = [473]

def download_model():
    models = [
        (MODEL_PATH, MODEL_URL),
        (HAND_MODEL_PATH, HAND_MODEL_URL)
    ]
    for path, url in models:
        if not os.path.exists(path):
            print(f"Downloading MediaPipe model to {path}...")
            # Create unverified context to bypass macOS SSL certificate issues
            context = ssl._create_unverified_context()
            with urllib.request.urlopen(url, context=context) as response, open(path, 'wb') as out_file:
                out_file.write(response.read())
            print(f"Download complete: {path}")

class Fruit:
    def __init__(self):
        self.x = random.randint(100, WIDTH - 100)
        self.y = HEIGHT + 50
        self.radius = 40
        self.vx = random.uniform(-4, 4)
        self.vy = random.uniform(-18, -22)
        self.gravity = 0.6
        self.type = random.choice(['apple', 'orange', 'watermelon', 'bomb'])
        self.is_sliced = False
        self.active = True
        self.setup_style()

    def setup_style(self):
        if self.type == 'apple':
            self.color = (50, 50, 200) # BGR
            self.highlight = (100, 100, 255)
        elif self.type == 'orange':
            self.color = (0, 128, 255)
            self.highlight = (100, 180, 255)
        elif self.type == 'watermelon':
            self.color = (50, 150, 50)
            self.highlight = (100, 200, 100)
        else: # bomb
            self.color = (30, 30, 30)
            self.highlight = (80, 80, 80)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += self.gravity
        if self.y > HEIGHT + 100:
            self.active = False
            return False
        return True

    def draw(self, frame):
        if not self.is_sliced:
            cx, cy = int(self.x), int(self.y)
            r = self.radius
            
            if self.type == 'apple':
                # Drawing an apple shape (slightly heart-like)
                # Two main circles for the "cheeks"
                cv2.circle(frame, (cx - int(r*0.2), cy), int(r*0.8), self.color, -1)
                cv2.circle(frame, (cx + int(r*0.2), cy), int(r*0.8), self.color, -1)
                # Stem
                cv2.line(frame, (cx, cy - int(r*0.8)), (cx, cy - int(r*1.2)), (20, 50, 80), 3)
                # Leaf
                cv2.ellipse(frame, (cx + int(r*0.3), cy - int(r*1.1)), (int(r*0.3), int(r*0.15)), 45, 0, 360, (50, 150, 50), -1)
                # Highlight
                cv2.circle(frame, (cx - int(r*0.3), cy - int(r*0.3)), int(r*0.2), self.highlight, -1)
            
            elif self.type == 'orange':
                # Circle with textured dots
                cv2.circle(frame, (cx, cy), r, self.color, -1)
                # Pockmarks
                for i in range(5):
                    ang = i * 72
                    px = cx + int(r * 0.6 * np.cos(np.radians(ang)))
                    py = cy + int(r * 0.6 * np.sin(np.radians(ang)))
                    cv2.circle(frame, (px, py), 2, self.highlight, -1)
                # Highlight
                cv2.circle(frame, (cx - int(r*0.3), cy - int(r*0.3)), int(r*0.2), self.highlight, -1)

            elif self.type == 'watermelon':
                # Oval shape
                cv2.ellipse(frame, (cx, cy), (int(r*1.3), r), 0, 0, 360, self.color, -1)
                # Stripes
                for i in range(-2, 3):
                    sx = cx + i * int(r*0.4)
                    cv2.ellipse(frame, (sx, cy), (int(r*0.1), r), 0, 0, 360, (20, 80, 20), 2)
                # Highlight
                cv2.ellipse(frame, (cx - int(r*0.4), cy - int(r*0.3)), (int(r*0.3), int(r*0.1)), 0, 0, 360, self.highlight, -1)

            elif self.type == 'bomb':
                # Black sphere
                cv2.circle(frame, (cx, cy), r, self.color, -1)
                # Fuse
                cv2.line(frame, (cx, cy - r), (cx + int(r*0.5), cy - int(r*1.3)), (100, 100, 100), 2)
                # Spark
                if time.time() % 0.2 > 0.1:
                    cv2.circle(frame, (cx + int(r*0.5), cy - int(r*1.3)), 5, (0, 165, 255), -1)
                # X mark 
                cv2.line(frame, (cx-int(r*0.4), cy-int(r*0.4)), (cx+int(r*0.4), cy+int(r*0.4)), (0, 0, 255), 3)
                cv2.line(frame, (cx+int(r*0.4), cy-int(r*0.4)), (cx-int(r*0.4), cy+int(r*0.4)), (0, 0, 255), 3)

            # Generic highlight for all
            cv2.circle(frame, (int(self.x), int(self.y)), self.radius, (255, 255, 255), 1)

class Button:
    def __init__(self, x, y, w, h, text, dwell_time=1.5):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.text = text
        self.dwell_time = dwell_time
        self.dwell_start = None
        self.activated = False

    def is_hovered(self, cursor_x, cursor_y):
        return self.x < cursor_x < self.x + self.w and self.y < cursor_y < self.y + self.h

    def update(self, gaze_pt, mouse_pt, mouse_clicked=False):
        gaze_hover = self.is_hovered(gaze_pt[0], gaze_pt[1])
        mouse_hover = self.is_hovered(mouse_pt[0], mouse_pt[1])
        
        # Click works from either pointer if hovered
        if mouse_clicked and (gaze_hover or mouse_hover):
            self.activated = True
        
        # Dwell logic (only from gaze for now to prevent accidental clicks)
        if gaze_hover:
            if self.dwell_start is None:
                self.dwell_start = time.time()
            elif time.time() - self.dwell_start >= self.dwell_time:
                self.activated = True
        else:
            self.dwell_start = None
            
        return self.activated

    def draw(self, frame):
        color = (0, 255, 0) if self.dwell_start else (150, 150, 150)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), color, 2)
        cv2.rectangle(frame, (self.x+2, self.y+2), (self.x + self.w-2, self.y + self.h-2), (0,0,0), -1)
        
        if self.dwell_start:
            progress = min(1.0, (time.time() - self.dwell_start) / self.dwell_time)
            cv2.rectangle(frame, (self.x, self.y + self.h - 5), 
                          (self.x + int(self.w * progress), self.y + self.h), (0, 255, 0), -1)
            
        cv2.putText(frame, self.text, (self.x + 15, self.y + 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

class Game:
    def __init__(self):
        download_model()
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        
        cv2.namedWindow('Fruit Ninja Native')
        cv2.setMouseCallback('Fruit Ninja Native', self.mouse_callback)
        
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # Hand Landmarker
        hand_base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
        hand_options = vision.HandLandmarkerOptions(
            base_options=hand_base_options,
            num_hands=1,
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)
        
        self.high_score = 0
        self.mouse_clicked = False
        self.mouse_pos = (0, 0)
        self.show_high_scores = False
        self.input_mode = 'EYE' # 'EYE' or 'HAND'
        
        self.reset_game_state()

    def mouse_callback(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_clicked = True

    def reset_game_state(self):
        self.cursor_x, self.cursor_y = WIDTH // 2, HEIGHT // 2
        self.target_x, self.target_y = WIDTH // 2, HEIGHT // 2
        self.fruits = []
        self.score = 0
        self.lives = GAME_LIVES
        self.game_over = False
        self.died_by_bomb = False
        self.trail = []
        self.miss_notif_time = 0
        self.restart_btn = Button(WIDTH//2 - 120, HEIGHT//2 + 50, 240, 60, "RESTART (DWL/CLICK)")
        self.score_btn = Button(40, 100, 180, 50, "SHOW BEST", dwell_time=1.0)
        self.mode_btn = Button(WIDTH - 220, 40, 180, 50, f"MODE: {self.input_mode}", dwell_time=1.0)

    def run(self):
        print("Starting Eye Tracking Fruit Ninja...")
        
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success: break
            
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            detection_result = self.detector.detect(mp_image)
            
            eyes_detected = False
            if detection_result.face_landmarks:
                landmarks = detection_result.face_landmarks[0]
                if len(landmarks) >= 478:
                    li, ri = landmarks[468], landmarks[473]
                    nose, forehead, chin = landmarks[1], landmarks[10], landmarks[152]
                    face_w = abs(landmarks[234].x - landmarks[454].x)
                    face_h = abs(forehead.y - chin.y)
                    rel_dx = ( (li.x + ri.x)/2 - nose.x ) / face_w
                    rel_dy = ( (li.y + ri.y)/2 - (nose.y - face_h*0.15) ) / face_h
                    if INVERT_X: rel_dx = -rel_dx
                    if INVERT_Y: rel_dy = -rel_dy
                    self.target_x = WIDTH/2 + (rel_dx * WIDTH * 4.0)
                    self.target_y = HEIGHT/2 + (rel_dy * HEIGHT * 6.0)
                    cv2.circle(frame, (int(li.x*WIDTH), int(li.y*HEIGHT)), 3, (255, 0, 0), -1)
                    cv2.circle(frame, (int(ri.x*WIDTH), int(ri.y*HEIGHT)), 3, (255, 0, 0), -1)
                    eyes_detected = True

            hand_detected = False
            hand_result = self.hand_detector.detect(mp_image)
            if hand_result.hand_landmarks:
                hand_landmarks = hand_result.hand_landmarks[0]
                # Using index finger tip (landmark 8)
                index_tip = hand_landmarks[8]
                # Sensitivity Scaling (1.5x)
                h_target_x = WIDTH/2 + (index_tip.x - 0.5) * WIDTH * 1.5
                h_target_y = HEIGHT/2 + (index_tip.y - 0.5) * HEIGHT * 1.5
                
                if self.input_mode == 'HAND':
                    self.target_x = h_target_x
                    self.target_y = h_target_y
                
                # Hand tracking targets set, removed visual indicator as per user request
                hand_detected = True

            # Use Mouse if eye tracking fails or intentionally used
            cursor_to_use_x, cursor_to_use_y = self.cursor_x, self.cursor_y
            if self.mouse_clicked:
                cursor_to_use_x, cursor_to_use_y = self.mouse_pos

            # Smoothing - Dynamic based on mode
            current_smoothing = 0.4 if self.input_mode == 'HAND' else SMOOTHING
            self.cursor_x += (self.target_x - self.cursor_x) * (1 - current_smoothing)
            self.cursor_y += (self.target_y - self.cursor_y) * (1 - current_smoothing)
            self.cursor_x = np.clip(self.cursor_x, 0, WIDTH)
            self.cursor_y = np.clip(self.cursor_y, 0, HEIGHT)

            # Tip Rendering (Short, sharp trail)
            self.trail.append((int(self.cursor_x), int(self.cursor_y)))
            if len(self.trail) > 3: self.trail.pop(0) # Only 3 points for a "tip" feel
            
            if len(self.trail) > 1:
                # Draw a very short, sharp line
                cv2.line(frame, self.trail[0], self.trail[-1], (255, 255, 255), 2)
                # Outer glow
                cv2.line(frame, self.trail[0], self.trail[-1], (0, 220, 255), 6)
            
            # The "Tip" point
            cv2.circle(frame, (int(self.cursor_x), int(self.cursor_y)), 4, (255, 255, 255), -1)
            cv2.circle(frame, (int(self.cursor_x), int(self.cursor_y)), 8, (0, 220, 255), 1)

            if not self.game_over:
                self.score_btn.draw(frame)
                if self.score_btn.update((self.cursor_x, self.cursor_y), self.mouse_pos, self.mouse_clicked):
                    self.show_high_scores = not self.show_high_scores
                    self.score_btn.activated = False # Reset for toggle
                
                self.mode_btn.text = f"MODE: {self.input_mode}"
                self.mode_btn.draw(frame)
                if self.mode_btn.update((self.cursor_x, self.cursor_y), self.mouse_pos, self.mouse_clicked):
                    self.input_mode = 'HAND' if self.input_mode == 'EYE' else 'EYE'
                    self.mode_btn.activated = False # Reset for toggle
                
                if self.show_high_scores:
                    cv2.rectangle(frame, (40, 160), (250, 210), (0,0,0), -1)
                    cv2.putText(frame, f"BEST: {self.high_score}", (50, 195), 
                                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)

                if random.random() < FRUIT_SPAWN_RATE:
                    self.fruits.append(Fruit())
                for fruit in self.fruits[:]:
                    if not fruit.update():
                        # MISS DOES NOT REDUCE LIVES ANYMORE
                        if not fruit.is_sliced and fruit.type != 'bomb': 
                            self.miss_notif_time = time.time()
                        self.fruits.remove(fruit)
                        continue
                    
                    if not fruit.is_sliced:
                        distance = np.sqrt((fruit.x - self.cursor_x)**2 + (fruit.y - self.cursor_y)**2)
                        hit_radius = 25 if fruit.type == 'bomb' else fruit.radius
                        if distance < hit_radius:
                            fruit.is_sliced = True
                            if fruit.type == 'bomb': 
                                self.lives = 0 # Visual indicator
                                self.game_over = True
                                self.died_by_bomb = True
                            else: 
                                self.score += 1
                    fruit.draw(frame)
                
                if self.lives <= 0: 
                    self.game_over = True
                    if self.score > self.high_score: self.high_score = self.score
                
                if time.time() - self.miss_notif_time < 0.5:
                    cv2.putText(frame, "MISS!", (WIDTH//2 - 50, 200), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0,0,255), 3)
            else:
                # Game Over UI - Only for Bomb
                cv2.putText(frame, "EXPLOSION! BOMB HIT", (WIDTH//2 - 200, HEIGHT//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                
                self.restart_btn.draw(frame)
                if self.restart_btn.update((self.cursor_x, self.cursor_y), self.mouse_pos, self.mouse_clicked):
                    self.reset_game_state()

            # HUD
            cv2.putText(frame, f"SCORE: {self.score}", (40, 60), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
            # Lives display removed as misses don't end game
            
            if self.game_over:
                cv2.putText(frame, "GAME OVER", (WIDTH//2-150, HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 4)

            cv2.imshow('Fruit Ninja Native', frame)
            
            self.mouse_clicked = False # Reset click
            key = cv2.waitKey(1) & 0xFF
            if key == 27: break
            if key == ord('r'): self.reset_game_state()

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    game = Game()
    game.run()
