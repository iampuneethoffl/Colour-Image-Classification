
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Colour Image Classification",
    page_icon="🎨",
    layout="centered"
)

# Class names
class_names = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/best_cnn_model.keras"
    )

st.title("🎨 Colour Image Classification")
st.write("Upload an image to predict its category using our CNN model.")

try:
    model = load_model()

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Predict Image"):
            resized_image = image.resize((32, 32))

            image_array = np.array(resized_image)
            image_array = image_array.astype("float32") / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            predictions = model.predict(image_array, verbose=0)

            predicted_index = np.argmax(predictions[0])
            predicted_class = class_names[predicted_index]
            confidence = predictions[0][predicted_index] * 100

            st.success(f"Predicted Class: {predicted_class.title()}")
            st.metric("Confidence", f"{confidence:.2f}%")

            st.subheader("Class Probabilities")

            for i, name in enumerate(class_names):
                st.write(f"{name.title()}: {predictions[0][i] * 100:.2f}%")
                st.progress(float(predictions[0][i]))

except Exception as error:
    st.error(f"Application error: {error}")
