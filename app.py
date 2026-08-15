
import streamlit as st
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="😊",
    layout="centered"
)


# ============================================================
# LOAD MODEL AND VECTORIZER
# ============================================================

model = joblib.load(
    "best_emotion_model.pkl"
)

vectorizer = joblib.load(
    "best_emotion_vectorizer.pkl"
)


# ============================================================
# EMOTION LABELS
# ============================================================

emotion_names = {
    0: "Sadness 😢",
    1: "Joy 😊",
    2: "Love ❤️",
    3: "Anger 😠",
    4: "Fear 😨",
    5: "Surprise 😲"
}


# ============================================================
# TEXT CLEANING
# ============================================================

import re
import string


def clean_text(text):

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(
        r"\d+",
        "",
        text
    )

    # Keep English letters and spaces
    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# FRONTEND
# ============================================================

st.title("😊 Emotion Classification App")

st.write(
    "Enter a sentence below and the machine learning "
    "model will predict the emotion."
)

st.write(
    "The model uses Natural Language Processing "
    "and Multinomial Naive Bayes."
)


# ============================================================
# TEXT INPUT
# ============================================================

user_text = st.text_area(
    "Enter your text:",
    placeholder="Example: I am feeling very happy today!"
)


# ============================================================
# PREDICT BUTTON
# ============================================================

if st.button(
    "Predict Emotion",
    type="primary"
):

    if user_text.strip() == "":

        st.warning(
            "Please enter some text first."
        )

    else:

        # Clean text
        cleaned = clean_text(
            user_text
        )

        # Convert text into numerical features
        transformed_text = vectorizer.transform(
            [cleaned]
        )

        # Make prediction
        prediction = model.predict(
            transformed_text
        )[0]

        # Get emotion name
        emotion = emotion_names.get(
            int(prediction),
            "Unknown"
        )

        # Display result
        st.success(
            f"Predicted Emotion: {emotion}"
        )

        # Display cleaned text
        st.write(
            "**Cleaned Text:**"
        )

        st.write(cleaned)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Session 29 AIML - Emotion Classification using NLP"
)
