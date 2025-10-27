import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("skin_disease_classifier.h5")

# Correct class names for your model
CLASS_NAMES = ['Actinic Keratoses', 'Basal Cell Carcinoma', 'Benign Keratosis-like Lesions', 
               'Dermatofibroma', 'Melanoma', 'Nevus', 'Vascular Lesions']

# Initialize Tkinter window
root = tk.Tk()
root.title("Skin Disease Classifier")
root.geometry("700x600")

uploaded_img = None

def upload_image():
    global uploaded_img
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return
    
    uploaded_img = Image.open(file_path)
    uploaded_img_resized = uploaded_img.resize((300, 300))
    tk_img = ImageTk.PhotoImage(uploaded_img_resized)
    img_label.config(image=tk_img)
    img_label.image = tk_img
    
    result_label.config(text="")

def predict():
    if uploaded_img is None:
        result_label.config(text="Please upload an image first!")
        return
    
    # Prepare image for model
    img_array = image.img_to_array(uploaded_img.resize((224,224))) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Make prediction
    predictions = model.predict(img_array)
    pred_index = np.argmax(predictions)
    pred_class = CLASS_NAMES[pred_index]
    confidence = np.max(predictions) * 100
    
    result_label.config(text=f"Prediction: {pred_class}\nConfidence: {confidence:.2f}%")

# GUI widgets
upload_btn = Button(root, text="Upload Image", command=upload_image, width=25, bg="lightblue")
upload_btn.pack(pady=20)

img_label = Label(root)
img_label.pack()

predict_btn = Button(root, text="Predict", command=predict, width=25, bg="lightgreen")
predict_btn.pack(pady=20)

result_label = Label(root, text="", font=("Arial", 14))
result_label.pack(pady=20)

root.mainloop()
