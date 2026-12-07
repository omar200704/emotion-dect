import streamlit as st
from deepface import DeepFace
import numpy as np
from PIL import Image

st.title("Human Emotion Detection")

file = st.file_uploader("Upload Face Image", type=["jpg", "png", "jpeg"])

if file:
    img = Image.open(file)
    st.image(img)

    if st.button("Detect Emotion"):
        result = DeepFace.analyze(
            np.array(img),
            actions=["emotion"],
            enforce_detection=False
        )

        emotion = result[0]["dominant_emotion"]
        st.success(f"Detected Emotion: {emotion}")
        st.write("Emotion conf")
        st.bar_chart(result[0]["emotion"])