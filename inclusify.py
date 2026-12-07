from utils import normalize_landmarks
import pickle
import numpy as np
import speech_recognition as sr
import pyttsx3
import cv2
import mediapipe as mp

# Load the trained model and label encoder
def load_model_and_encoder():
    try:
        with open("models/sign_language_model.pkl", "rb") as model_file:
            model = pickle.load(model_file)
        with open("models/label_encoder.pkl", "rb") as encoder_file:
            label_encoder = pickle.load(encoder_file)
        print("✅ Model and Label Encoder Loaded Successfully!")
        return model, label_encoder
    except FileNotFoundError as e:
        raise FileNotFoundError("Error: Model or Label Encoder not found. Ensure the files exist in the 'models/' directory.") from e

# Speech-to-Text Function
def speech_to_text(audio_path):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_path) as source:
        audio = recognizer.record(source)
    try:
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        return "Could not understand audio."
    except sr.RequestError:
        return "Speech Recognition service unavailable."

# Text-to-Speech Function
def text_to_speech(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    return "Speech generated successfully."

# Real-Time Sign Language Detection
def detect_sign_live():
    model, label_encoder = load_model_and_encoder()  # Load model and encoder

    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
    mp_drawing = mp.solutions.drawing_utils

    # Start the webcam feed
    cap = cv2.VideoCapture(0)  # Open webcam (0 is the default camera)
    print("Starting real-time sign language detection. Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame. Exiting...")
            break

        # Convert the frame to RGB for MediaPipe processing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # Process detected hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                features = []
                for lm in hand_landmarks.landmark:
                    features.extend([lm.x, lm.y, lm.z])

                # Predict the sign using the trained model
                features = normalize_landmarks(features).reshape(1, -1)
                predicted_label = model.predict(features)[0]
                sign_name = label_encoder.inverse_transform([predicted_label])[0]

                # Draw hand landmarks on the frame
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Display the detected sign on the frame
                cv2.putText(frame, f"Sign: {sign_name}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

        # Display the live webcam feed
        cv2.imshow("Real-Time Sign Language Recognition", frame)

        # Exit on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
