import streamlit as st
import pandas as pd
import time

from prediction_final import predict_audio, predict_lyrics

st.set_page_config(page_title="Music Mood Detector", layout="centered")

st.title("🎧 AI Music Mood Detection System")

# -------------------------------
# 🎨 EMOJIS
# -------------------------------
mood_emojis = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "relaxed": "😌",
    "energetic": "⚡",
    "romantic": "❤️",
    "rap": "🎤"
}

option = st.radio("Choose Input Type:", ["Audio File", "Lyrics Text"])

# -------------------------------
# 🎵 AUDIO INPUT
# -------------------------------
if option == "Audio File":
    file = st.file_uploader("Upload Audio", type=["wav", "mp3"])

    lyrics_input = st.text_area("Optional: Paste Lyrics (for better accuracy)")

    if file:
        with open("temp.wav", "wb") as f:
            f.write(file.read())

        st.audio(file)

        if st.button("Analyze Mood"):
            with st.spinner("Analyzing..."):
                time.sleep(2)

                # 🎵 AUDIO RESULT
                audio_mood, tempo = predict_audio("temp.wav")

                # 📝 LYRICS RESULT (PRIORITY)
                if lyrics_input.strip() != "":
                    mood, confidence, probs = predict_lyrics(lyrics_input)
                    source = "Lyrics (BERT Model)"
                else:
                    mood = audio_mood
                    confidence = None
                    probs = None
                    source = "Audio (Fallback)"

            st.success(f"🎯 Final Mood: {mood} {mood_emojis.get(mood,'')}")
            st.info(f"Prediction Source: {source}")

            # 🎵 Show tempo
            st.write(f"Tempo: {tempo:.2f} BPM")

            # 📊 Show probabilities (lyrics only)
            if probs:
                st.subheader("Confidence Scores")

                df = pd.DataFrame(probs)
                df["score"] = df["score"] * 100

                st.bar_chart(df.set_index("label"))

# -------------------------------
# 📝 LYRICS INPUT
# -------------------------------
if option == "Lyrics Text":
    text = st.text_area("Enter Lyrics")

    if st.button("Analyze Mood"):
        if text.strip() == "":
            st.error("Please enter lyrics!")
        else:
            with st.spinner("Analyzing..."):
                time.sleep(2)
                mood, confidence, probs = predict_lyrics(text)

            st.success(f"Detected Mood: {mood} {mood_emojis.get(mood,'')}")

            st.subheader("Confidence Scores")

            df = pd.DataFrame(probs)
            df["score"] = df["score"] * 100

            st.bar_chart(df.set_index("label"))