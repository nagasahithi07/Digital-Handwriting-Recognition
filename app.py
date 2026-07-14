import streamlit as st
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# -----------------------
# Load CNN Model
# -----------------------
model = load_model("digit_cnn.keras")

st.set_page_config(page_title="Digital Handwriting Recognition")

st.title("✍️ Digital Handwriting Recognition")

st.write("Draw a digit (0-9) below and click Predict.")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Predict"):

    if canvas_result.image_data is not None:

        img = Image.fromarray(
            (canvas_result.image_data[:, :, 0]).astype("uint8")
        )

        img = img.resize((28,28))

        img = np.array(img)

        img = img / 255.0

        img = img.reshape(1,28,28,1)

        prediction = model.predict(img)

        digit = np.argmax(prediction)

        confidence = np.max(prediction)*100

        st.success(f"Predicted Digit : {digit}")

        st.info(f"Confidence : {confidence:.2f}%")