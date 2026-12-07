
import cv2
import mediapipe as mp
import csv
import os
import re
import time
from datetime import datetime

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

DATA_FOLDER = "sign_data"
TARGET_SAMPLES = 120

os.makedirs(DATA_FOLDER, exist_ok=True)

while True:
    sign_name = input("Enter sign name: ").strip().lower()

    if re.fullmatch(r"[a-z][a-z0-9_]*", sign_name):
        break

    print("Enter a valid, non-empty sign name.")

session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

file_path = os.path.join(
    DATA_FOLDER,
    f"{sign_name}__{session}.csv"
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Unable to open webcam.")

count = 0
last_sample = 0
window_name = "Inclusify - Data Collection"

print(f"Collecting samples for: {sign_name}")
print("Press Q or ESC to stop.")

try:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands, open(file_path, "x", newline="") as file:

        writer = csv.writer(file)

        while count < TARGET_SAMPLES:

            ret, frame = cap.read()

            if not ret:
                break

            frame_rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            results = hands.process(frame_rgb)

            if results.multi_hand_landmarks:

                for hand_landmarks in results.multi_hand_landmarks:

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    landmarks = []

                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])

                    now = time.monotonic()

                    if now - last_sample >= 0.15:
                        writer.writerow(landmarks)
                        count += 1
                        last_sample = now

            cv2.putText(
                frame,
                f"Sign: {sign_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Samples: {count}/{TARGET_SAMPLES}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                "Press Q or ESC to exit",
                (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            try:
                if cv2.getWindowProperty(
                    window_name, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print(f"Collected {count} samples.")
print(f"Saved to: {file_path}")
