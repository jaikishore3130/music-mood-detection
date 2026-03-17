from transformers import pipeline
import librosa
import numpy as np

# -------------------------------
# 🔥 LOAD BERT MODEL (ONE TIME)
# -------------------------------
emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

# -------------------------------
# 🎯 MAP BERT EMOTIONS → MOODS
# -------------------------------
def map_emotion(label):
    mapping = {
        "joy": "happy",
        "sadness": "sad",
        "anger": "angry",
        "love": "romantic",
        "fear": "sad",
        "surprise": "energetic"
    }
    return mapping.get(label, "relaxed")


# -------------------------------
# 🎤 RAP DETECTION (LYRICS)
# -------------------------------
def is_rap(text):
    rap_keywords = ["yeah", "uh", "yo", "rap", "money", "flow", "beat"]

    text = text.lower()
    score = sum(word in text for word in rap_keywords)

    return score >= 2


# -------------------------------
# 📝 LYRICS PREDICTION (MAIN MODEL)
# -------------------------------
def predict_lyrics(text):
    results = emotion_model(text)

    # Get highest score
    best = max(results[0], key=lambda x: x['score'])

    mood = map_emotion(best['label'])
    confidence = best['score']

    # 🔥 Override if rap detected
    if is_rap(text):
        mood = "rap"

    return mood, confidence, results[0]


# -------------------------------
# 🎵 AUDIO PREDICTION (FALLBACK)
# -------------------------------
def predict_audio(file_path):
    y, sr = librosa.load(file_path, duration=30)

    # tempo extraction (safe for all versions)
    tempo = librosa.beat.tempo(y=y, sr=sr)[0]

    # mood classification
    if tempo < 40:
        mood = "sad"
    elif tempo < 70:
        mood = "relaxed"
    elif tempo < 100:
        mood = "happy"
    elif tempo < 140:
        mood = "energetic"
    else:
        mood = "rap"   # 🔥 very fast = rap

    return mood, tempo