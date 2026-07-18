import streamlit as st
import tensorflow as tf
import numpy as np

from tensorflow import keras
from tensorflow.keras.applications.efficientnet import preprocess_input

from PIL import Image
from food_info import food_info

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="FreshScan AI",
    page_icon="🍎",
    layout="wide"
)

@st.cache_resource
def load_model():
    return keras.models.load_model("models/best_model_v2.keras")

model = load_model()
class_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/processed/train",
    image_size=(224,224),
    batch_size=32,
    shuffle=False
)

class_names = class_dataset.class_names
# -----------------------------
# TITLE
# -----------------------------

st.title("🍎 FreshScan AI")

st.subheader("AI Powered Fruit & Vegetable Freshness Detection")

st.write("---")

st.markdown("""
Welcome to **FreshScan AI**.

Upload any fruit or vegetable image and our AI will detect

- 🍏 Produce Name
- ✅ Fresh / Rotten
- 📈 Confidence
- 🌡 Freshness Score
- 🥗 Nutrition
- 🧊 Storage Advice
- ⚠ Food Safety
- 🤖 AI Explanation
""")

st.write("---")

st.header("📤 Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Please upload an image to begin.")

else:
    left, right = st.columns([1, 1])

    with left:

        st.success("Image Uploaded Successfully!")

        st.image(
        uploaded_file,
        caption="Uploaded Image",
        use_container_width=True
    )

    image = keras.utils.load_img(
        uploaded_file,
        target_size=(224,224)
    )

    image_array = keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    

    prediction = model.predict(image_array)

    predicted_index = np.argmax(prediction)

    confidence = np.max(prediction)

    predicted_class = class_names[predicted_index]

    fruit, condition = predicted_class.rsplit("_", 1)
    # Convert model class names to food_info keys
    fruit_mapping = {
    "bellpepper": "bell_pepper"
    }

    fruit = fruit_mapping.get(fruit, fruit)

    details = food_info[fruit][condition]

    st.write("---")

    # ===========================
    # Prediction Result
    # ===========================

    st.header("🤖 Prediction Result")

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "🍎 Produce",
                fruit.replace("_", " ").title()
            )

            st.metric(
                "📈 Confidence",
                f"{confidence*100:.2f}%"
            )

        with col2:

            if condition == "fresh":
                st.success("🟢 Fresh")
            else:
                st.error("🔴 Rotten")

            st.metric(
                "🌡 Freshness Score",
                f"{details['freshness_score']}/100"
            )

        st.progress(float(confidence))

        if confidence >= 0.90:
            st.success("🟢 Excellent Prediction Confidence")

        elif confidence >= 0.70:
            st.warning("🟡 Good Prediction Confidence")

        else:
            st.error("🔴 Low Prediction Confidence")

            st.info("""
For better prediction:

• Use good lighting

• Keep only one fruit/vegetable

• Capture the whole produce

• Prefer a plain background
""")

    st.write("---")

    # ===========================
    # FreshScan Report
    # ===========================

    st.header("📋 FreshScan Report")

    # ---------------------------
    # Storage Information
    # ---------------------------

    with st.container(border=True):

        st.subheader("📦 Storage Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Storage Advice**")
            st.write(details["storage"])

            st.write("**Storage Location**")
            st.write(details["storage_location"])

        with col2:
            st.write("**Ideal Temperature**")
            st.write(details["ideal_temperature"])

            st.write("**Shelf Life**")
            st.write(details["shelf_life"])

    # ---------------------------
    # Nutrition
    # ---------------------------

    with st.container(border=True):

        st.subheader("🥗 Nutrition")

        for item in details["nutrition"]:
            st.write(f"• {item}")

    # ---------------------------
    # Best Uses
    # ---------------------------

    with st.container(border=True):

        st.subheader("🍽️ Best Uses")

        for item in details["best_use"]:
            st.write(f"• {item}")

    # ---------------------------
    # Food Safety
    # ---------------------------

    with st.container(border=True):

        st.subheader("⚠️ Food Safety")

        if condition == "fresh":
            st.success(details["food_safety"])
        else:
            st.error(details["food_safety"])

    # ---------------------------
    # AI Explanation
    # ---------------------------

    with st.container(border=True):

        st.subheader("🤖 AI Explanation")

        st.info(details["ai_explanation"])