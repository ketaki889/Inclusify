from flask import Flask, render_template, request, jsonify
from inclusify import speech_to_text, text_to_speech, detect_sign_live
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')  # Render `index.html` template from `templates/`

# Speech-to-Text API
@app.route('/speech-to-text', methods=['POST'])
def stt():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file uploaded'}), 400

    audio_file = request.files['audio']
    audio_path = 'temp_audio.wav'
    audio_file.save(audio_path)

    try:
        text = speech_to_text(audio_path)  # Call speech_to_text function from inclusify.py
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

# Text-to-Speech API
@app.route('/text-to-speech', methods=['POST'])
def tts():
    data = request.get_json()
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    try:
        result = text_to_speech(text)  # Call text_to_speech function from inclusify.py
        return jsonify({'message': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Real-Time Sign Language Recognition API
@app.route('/sign-language-live', methods=['GET'])
def sign_language_live():
    try:
        detect_sign_live()  # Launch the live detection
        return jsonify({'message': 'Real-Time Sign Language Recognition started.'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
