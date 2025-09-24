"""
Dual-Mode Sign ↔ Voice Translator
----------------------------------
Features (MVP):
1) Sign → Text → Speech (real-time via webcam)
   - Uses MediaPipe Hands to get 21 hand landmarks
   - Simple rule-based + KNN gesture classifier (few demo gestures)
   - Text overlay + pyttsx3 voice output
   - Optional command hooks (open browser, volume up, etc.)

2) Voice → Sign (animated avatar placeholder)
   - Uses SpeechRecognition (microphone) to capture phrases
   - Maps common phrases to simple animated GIF/PNG sequences (assets)
   - Shows them in an OpenCV window as a looping animation

Notes:
- Real ASL/ISL is complex. This MVP uses a tiny demo vocabulary.
- Replace/extend rules and add a trained model for better accuracy.

Quick Start:
------------
1) Install deps (Python 3.10+ recommended):
   pip install opencv-python mediapipe pyttsx3 SpeechRecognition pyaudio numpy scikit-learn pillow
   # If PyAudio fails on Windows, use prebuilt wheels or: pip install pipwin && pipwin install pyaudio

2) Prepare assets for Voice→Sign:
   ./assets/signs/HELLO/*.png       # frames of the sign animation (frame_000.png, frame_001.png ...)
   ./assets/signs/THANK_YOU/*.png
   ./assets/signs/YES/*.png
   ./assets/signs/NO/*.png
   (Or use a single PNG if you don't have sequences yet)

3) Run:
   python dual_mode_translator.py

Controls:
---------
- In the OpenCV window:
  * Press 'q' to quit
  * Press 'v' to toggle Voice→Sign listening
  * Press 's' to toggle Sign→Voice mode
  * Press 'c' to toggle executing command hooks for certain gestures

Extend:
-------
- Add real sign dataset + train a classifier on landmark vectors.
- Swap pyttsx3 with gTTS if you prefer (requires internet).
- Add multilingual TTS using edge-tts or other local voices.
"""

import os
import sys
import time
import threading
from collections import deque
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

# === Optional imports guarded with friendly errors ===
try:
    import mediapipe as mp
except Exception as e:
    mp = None
    print("[WARN] mediapipe not available:", e)

try:
    import pyttsx3
except Exception as e:
    pyttsx3 = None
    print("[WARN] pyttsx3 not available (TTS disabled):", e)

try:
    import speech_recognition as sr
except Exception as e:
    sr = None
    print("[WARN] SpeechRecognition not available (Voice→Sign disabled):", e)

try:
    from PIL import Image
except Exception as e:
    Image = None
    print("[WARN] Pillow not available (animated PNG/GIF support limited):", e)

try:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
except Exception as e:
    KNeighborsClassifier = None
    StandardScaler = None
    print("[WARN] scikit-learn not available (KNN demo disabled):", e)


# ------------------------------ Utility ------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def draw_text(img, text, org=(10, 30), scale=1.0, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(img, text, (org[0]+1, org[1]+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness, cv2.LINE_AA)


# ------------------------------ TTS ------------------------------
class Talker:
    def __init__(self, rate: int = 175):
        self.engine = None
        if pyttsx3 is not None:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', rate)
            except Exception as e:
                print("[WARN] pyttsx3 init failed:", e)
        self._lock = threading.Lock()

    def say(self, text: str):
        if not text or self.engine is None:
            return
        def _speak():
            with self._lock:
                self.engine.say(text)
                self.engine.runAndWait()
        threading.Thread(target=_speak, daemon=True).start()


# ------------------------------ MediaPipe Hands Wrapper ------------------------------
class HandTracker:
    def __init__(self, max_num_hands=1, detection_conf=0.6, tracking_conf=0.6):
        if mp is None:
            raise RuntimeError("MediaPipe is required for HandTracker.")
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False,
                                         max_num_hands=max_num_hands,
                                         min_detection_confidence=detection_conf,
                                         min_tracking_confidence=tracking_conf)
        self.drawer = mp.solutions.drawing_utils
        self.drawer_styles = mp.solutions.drawing_styles

    def process(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        return results

    def draw(self, frame_bgr, landmarks):
        self.drawer.draw_landmarks(
            frame_bgr,
            landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.drawer_styles.get_default_hand_landmarks_style(),
            self.drawer_styles.get_default_hand_connections_style(),
        )


# ------------------------------ Landmark Features ------------------------------

def landmarks_to_vector(landmarks, frame_shape) -> np.ndarray:
    """Convert 21x(x,y,z) landmarks to a normalized feature vector.
    - Normalize by wrist (index 0)
    - Scale by max distance to make size invariant
    """
    h, w = frame_shape[:2]
    pts = []
    for lm in landmarks.landmark:
        x, y, z = lm.x * w, lm.y * h, lm.z
        pts.append([x, y, z])
    pts = np.array(pts, dtype=np.float32)
    origin = pts[0].copy()  # wrist
    pts[:, :2] -= origin[:2]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1)) + 1e-6
    pts[:, :2] /= scale
    return pts.flatten()


# ------------------------------ Simple Gesture Classifier ------------------------------
class DemoGestureClassifier:
    """A tiny demo classifier. Two modes:
    1) Rule-based for a few static poses (FIST, PALM, THUMBS_UP)
    2) Optional KNN if scikit-learn is available and you add samples
    """
    def __init__(self):
        self.use_knn = False
        self.knn = None
        self.scaler = None
        self.labels: List[str] = []
        if KNeighborsClassifier is not None:
            self.knn = KNeighborsClassifier(n_neighbors=3)
            self.scaler = StandardScaler()
        self.samples: List[np.ndarray] = []
        self.sample_labels: List[str] = []

    def add_sample(self, vec: np.ndarray, label: str):
        self.samples.append(vec)
        self.sample_labels.append(label)

    def train(self):
        if not self.samples or self.knn is None or self.scaler is None:
            print("[INFO] Not enough samples for KNN. Using rule-based only.")
            self.use_knn = False
            return
        X = np.vstack(self.samples)
        y = np.array(self.sample_labels)
        Xs = self.scaler.fit_transform(X)
        self.knn.fit(Xs, y)
        self.use_knn = True
        self.labels = sorted(list(set(y)))
        print(f"[OK] KNN trained on {len(y)} samples, labels={set(y)}")

    # --- Rule-based helpers ---
    @staticmethod
    def _is_fist(pts: np.ndarray) -> bool:
        # Check average distance of fingertips to wrist; small => closed fist
        wrist = pts[0, :2]
        fingertips_idx = [8, 12, 16, 20]  # index, middle, ring, pinky tips
        d = np.mean([np.linalg.norm(pts[i, :2] - wrist) for i in fingertips_idx])
        return d < 0.25

    @staticmethod
    def _is_palm(pts: np.ndarray) -> bool:
        # Fingers extended → larger fingertip distance
        wrist = pts[0, :2]
        fingertips_idx = [8, 12, 16, 20]
        d = np.mean([np.linalg.norm(pts[i, :2] - wrist) for i in fingertips_idx])
        return d > 0.45

    @staticmethod
    def _is_thumbs_up(pts: np.ndarray) -> bool:
        # Thumb tip (4) well above wrist in y (remember y increases downward in images)
        thumb_tip = pts[4, 1]
        wrist_y = pts[0, 1]
        # Also other fingertips relatively close (not fully extended)
        fingertips_idx = [8, 12, 16, 20]
        d = np.mean([np.linalg.norm(pts[i, :2] - pts[0, :2]) for i in fingertips_idx])
        return (thumb_tip < wrist_y - 0.1) and (d < 0.4)

    def predict(self, vec: np.ndarray) -> Tuple[str, float]:
        if self.use_knn and self.knn is not None and self.scaler is not None:
            prob = self.knn.predict_proba(self.scaler.transform(vec.reshape(1, -1)))[0]
            idx = int(np.argmax(prob))
            return self.knn.classes_[idx], float(prob[idx])
        # fallback rule-based
        pts = vec.reshape(-1, 3)
        if self._is_thumbs_up(pts):
            return "THUMBS_UP", 0.9
        if self._is_palm(pts):
            return "PALM", 0.8
        if self._is_fist(pts):
            return "FIST", 0.8
        return "UNKNOWN", 0.2


# ------------------------------ Command Hooks ------------------------------
class CommandCenter:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled

    def trigger(self, label: str):
        if not self.enabled:
            return
        try:
            if label == "THUMBS_UP":
                print("[CMD] THUMBS_UP → say 'Yes' / confirm")
            elif label == "FIST":
                print("[CMD] FIST → toggle mute")
            elif label == "PALM":
                print("[CMD] PALM → pause/play")
        except Exception as e:
            print("[CMD][ERROR]", e)


# ------------------------------ Voice → Sign Player ------------------------------
class SignPlayer:
    """Display animated sign frames for a given phrase key.
       Folder layout: assets/signs/<KEY>/*.png (frame_000.png ...)
    """
    def __init__(self, root="assets/signs", fps=8):
        self.root = root
        self.fps = fps
        self.cache: Dict[str, List[np.ndarray]] = {}
        ensure_dir(self.root)

    def load_sequence(self, key: str) -> List[np.ndarray]:
        key_path = os.path.join(self.root, key)
        if key in self.cache:
            return self.cache[key]
        frames = []
        if os.path.isdir(key_path):
            files = sorted(os.listdir(key_path))
            for f in files:
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    img = cv2.imread(os.path.join(key_path, f))
                    if img is not None:
                        frames.append(img)
        else:
            # fallback: try single image assets/signs/<KEY>.png
            single = key_path + ".png"
            if os.path.exists(single):
                img = cv2.imread(single)
                if img is not None:
                    frames = [img]
        if not frames:
            # last resort: generate placeholder image
            placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(placeholder, f"[{key}]", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            frames = [placeholder]
        self.cache[key] = frames
        return frames

    def play_once(self, key: str, window: str = "Voice→Sign"):
        frames = self.load_sequence(key)
        delay = 1.0 / max(self.fps, 1)
        for frame in frames:
            cv2.imshow(window, frame)
            cv2.waitKey(int(delay * 1000))


# ------------------------------ Voice Listener ------------------------------
class VoiceToSign:
    def __init__(self, sign_player: SignPlayer, phrases_map: Dict[str, str]):
        self.sign_player = sign_player
        self.phrases_map = phrases_map  # spoken phrase → SIGN_KEY
        self.active = False
        self.thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self):
        if sr is None:
            print("[Voice→Sign] SpeechRecognition not available.")
            return
        if self.active:
            return
        self.active = True
        self._stop.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print("[Voice→Sign] Listening started. Say something…")

    def stop(self):
        self._stop.set()
        self.active = False
        print("[Voice→Sign] Listening stopped.")

    def _loop(self):
        recognizer = sr.Recognizer()
        mic = sr.Microphone()
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.6)
        while not self._stop.is_set():
            try:
                with mic as source:
                    audio = recognizer.listen(source, phrase_time_limit=4)
                text = recognizer.recognize_google(audio)  # Requires internet; swap to Vosk for offline
                text_norm = text.strip().upper()
                print(f"[Voice→Sign] Heard: {text_norm}")
                key = self._match_phrase(text_norm)
                if key:
                    self.sign_player.play_once(key)
                else:
                    self.sign_player.play_once("UNKNOWN")
            except Exception as e:
                print("[Voice→Sign][WARN]", e)

    def _match_phrase(self, text: str) -> Optional[str]:
        # Exact or contains match
        if text in self.phrases_map:
            return self.phrases_map[text]
        for k, v in self.phrases_map.items():
            if k in text:
                return v
        return None


# ------------------------------ Sign → Voice Pipeline ------------------------------
class SignToVoice:
    def __init__(self, talker: Talker, cmd_center: CommandCenter):
        if mp is None:
            raise RuntimeError("MediaPipe is required for SignToVoice.")
        self.tracker = HandTracker()
        self.classifier = DemoGestureClassifier()
        self.talker = talker
        self.cmd = cmd_center
        self.enabled = True
        self.last_said = deque(maxlen=1)
        self.cooldown_s = 1.2
        self._last_time = 0.0
        self.label_map = {
            "THUMBS_UP": "YES",
            "PALM": "HELLO",
            "FIST": "STOP",
            "UNKNOWN": ""
        }

    def step(self, frame_bgr) -> Tuple[np.ndarray, Optional[str], float]:
        results = self.tracker.process(frame_bgr)
        label, conf = "NO_HAND", 0.0
        if results.multi_hand_landmarks:
            # Use first hand
            landmarks = results.multi_hand_landmarks[0]
            self.tracker.draw(frame_bgr, landmarks)
            vec = landmarks_to_vector(landmarks, frame_bgr.shape)
            label, conf = self.classifier.predict(vec)
            phrase = self.label_map.get(label, "")
            now = time.time()
            if phrase and (now - self._last_time) > self.cooldown_s:
                # avoid repeating same output rapidly
                if not self.last_said or self.last_said[0] != phrase:
                    self.talker.say(phrase)
                    self.last_said.clear()
                    self.last_said.append(phrase)
                    self.cmd.trigger(label)
                self._last_time = now
        return frame_bgr, label, conf


# ------------------------------ Main App Loop ------------------------------
class DualModeApp:
    def __init__(self):
        self.talker = Talker()
        self.cmd_center = CommandCenter(enabled=False)
        self.sign_to_voice = None
        if mp is not None:
            self.sign_to_voice = SignToVoice(self.talker, self.cmd_center)
        self.sign_player = SignPlayer()
        phrases_map = {
            "HELLO": "HELLO",
            "THANK YOU": "THANK_YOU",
            "YES": "YES",
            "NO": "NO",
            "GOOD MORNING": "GOOD_MORNING",
            "GOOD NIGHT": "GOOD_NIGHT",
        }
        self.voice_to_sign = VoiceToSign(self.sign_player, phrases_map)
        self.voice_active = False
        self.sign_active = True

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Cannot open webcam")
            return
        window = "Dual-Mode Sign ↔ Voice"
        cv2.namedWindow(window)
        print("[INFO] Controls: 'q' quit | 'v' toggle Voice→Sign | 's' toggle Sign→Voice | 'c' toggle command hooks")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            hud_lines = []

            if self.sign_active and self.sign_to_voice is not None:
                frame, label, conf = self.sign_to_voice.step(frame)
                hud_lines.append(f"Sign→Voice: {label} ({conf:.2f})")
            else:
                hud_lines.append("Sign→Voice: OFF")

            hud_lines.append(f"Voice→Sign: {'ON' if self.voice_active else 'OFF'}")
            hud_lines.append(f"Commands: {'ON' if self.cmd_center.enabled else 'OFF'}")
            y = 30
            for line in hud_lines:
                draw_text(frame, line, org=(10, y), scale=0.7)
                y += 26

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('v'):
                self.voice_active = not self.voice_active
                if self.voice_active:
                    self.voice_to_sign.start()
                else:
                    self.voice_to_sign.stop()
            elif key == ord('s'):
                self.sign_active = not self.sign_active
            elif key == ord('c'):
                self.cmd_center.enabled = not self.cmd_center.enabled

        cap.release()
        cv2.destroyAllWindows()
        self.voice_to_sign.stop()


if __name__ == "__main__":
    app = DualModeApp()
    app.run()
