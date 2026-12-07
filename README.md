
# Inclusify — AI-Powered Assistive Communication System

Inclusify is an AI-powered assistive communication prototype designed to reduce communication barriers through real-time hand gesture recognition, speech-to-text, and text-to-speech technology.

## Features

- Real-time hand gesture recognition
- MediaPipe-based hand landmark detection
- Random Forest classification
- Hand landmark normalization
- Speech-to-Text conversion
- Text-to-Speech conversion
- Flask-based web application
- Custom gesture data collection and model training

## Supported Gestures

| Gesture | Class |
|---|---|
| Open Palm | open_palm |
| Closed Fist | fist |
| Victory | victory |
| Thumbs Up | thumbs_up |
| Point Up | point_up |

## Technology Stack

- Python 3.12
- Flask
- OpenCV
- MediaPipe
- Scikit-learn
- NumPy
- SpeechRecognition
- pyttsx3
- HTML, CSS and JavaScript

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Gesture classes: 5
- Dataset: 1,800 landmark samples
- Recording sessions: 15
- Hand landmarks: 21
- Input features: 63
- Training samples: 1,200
- Testing samples: 600
- Preprocessing: Wrist-relative landmark normalization

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Flask Web Application]
    B --> C[Gesture Recognition]
    B --> D[Speech to Text]
    B --> E[Text to Speech]
    C --> F[Webcam Capture]
    F --> G[MediaPipe Hand Tracking]
    G --> H[Landmark Normalization]
    H --> I[Random Forest Classifier]
    I --> J[Gesture Prediction]
```

## Installation

Clone the repository:

```bash
git clone https://github.com/ketaki889/Inclusify.git
cd Inclusify
```

Create a virtual environment:

```bash
py -3.12 -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Project Screenshots

### Home Page
<img width="862" height="1020" alt="Screenshot 2026-12-07 191222" src="https://github.com/user-attachments/assets/acacdfb9-e7ae-4af9-99c7-9f5c92766f47" />



### Real-Time Gesture Recognition

<img width="802" height="640" alt="Screenshot 2026-12-07 195205" src="https://github.com/user-attachments/assets/9ad1f013-749f-4238-ae75-93f96dc54e9b" />
<img width="802" height="640" alt="Screenshot 2026-12-07 195114" src="https://github.com/user-attachments/assets/a02ab9df-271e-41ed-a3df-d6998fcb02be" />
<img width="802" height="640" alt="Screenshot 2026-12-07 195225" src="https://github.com/user-attachments/assets/7d3e4abb-114c-4975-aab5-f72f0fca3fb7" />
<img width="802" height="640" alt="Screenshot 2026-12-07 195325" src="https://github.com/user-attachments/assets/4ac0bfb1-0228-4227-903e-afe5d540aa74" />



### Model Training and Evaluation

<img width="523" height="300" alt="image" src="https://github.com/user-attachments/assets/e9994188-5c92-4539-bca5-a0999fa73321" />





## Current Limitations

- Supports five static hand gestures.
- Currently supports single-hand recognition.
- Performance may vary with lighting, orientation and unfamiliar users.
- Not yet a complete sign language translation system.
- Training data is excluded from the public repository.

## Future Enhancements

- Indian Sign Language recognition
- Dynamic and two-hand gesture recognition
- Browser-integrated webcam
- Gesture-to-speech conversion
- Prediction confidence scores
- Deep learning-based gesture classification
- Cloud deployment

## Author

**Ketaki Mahadik**

Artificial Intelligence and Data Science Engineering

GitHub: https://github.com/ketaki889
