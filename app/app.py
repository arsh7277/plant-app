import os
import cv2
import numpy as np
import gradio as gr
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = keras.models.load_model("mobilenet_frozen_final2.keras")
class_names = open("class_names.txt").read().splitlines()

def predict(img):
    img = cv2.resize(img, (224, 224))
    x = np.expand_dims(img.astype("float32"), axis=0)
    x = preprocess_input(x)
    probs = model.predict(x, verbose=0)[0]
    top3 = probs.argsort()[-3:][::-1]
    return {class_names[i]: float(probs[i]) for i in top3}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload a leaf photo"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="Plant Disease Classifier (MobileNetV2)",
)
demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))

