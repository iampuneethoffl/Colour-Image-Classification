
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

# CIFAR-10 class names
class_names = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# Load trained CNN model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_cnn_model.keras")

# Application title
st.title("🎨 Colour Image Classification")
st.write(
    "Upload a colour image and let our CNN model "
    "predict its category."
)

try:
    model = load_model()

    uploaded_file = st.file_uploader(
        "Upload your image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("Predict Image"):

            # Image preprocessing
            resized_image = image.resize((32, 32))

            image_array = np.array(resized_image)
            image_array = image_array.astype("float32") / 255.0
            image_array = np.expand_dims(image_array, axis=0)

            # Model prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )

            predicted_index = np.argmax(predictions[0])
            predicted_class = class_names[predicted_index]
            confidence = predictions[0][predicted_index] * 100

            # Display prediction
            st.success(
                f"Predicted Class: {predicted_class.title()}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            # Display all class probabilities
            st.subheader("Class Probabilities")

            for i, name in enumerate(class_names):
                probability = float(predictions[0][i])

                st.write(
                    f"{name.title()}: {probability * 100:.2f}%"
                )

                st.progress(probability)

except Exception as error:
    st.error(f"Application Error: {error}")
