import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load your trained model
model = tf.keras.models.load_model("skin_disease_classifier.h5")
class_names = ['TCS', 'NON-TCS']  # replace with your actual class names

# Initialize main window
root = tk.Tk()
root.title("Skin Disease Classifier")
root.geometry("600x500")

# Global variable to hold the image
uploaded_img = None

def upload_image():
    global uploaded_img
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return
    
    # Open, resize, and display image
    uploaded_img = Image.open(file_path)
    uploaded_img_resized = uploaded_img.resize((224, 224))
    tk_img = ImageTk.PhotoImage(uploaded_img_resized)
    img_label.config(image=tk_img)
    img_label.image = tk_img
    
    # Clear previous prediction
    result_label.config(text="")

def predict():
    if uploaded_img is None:
        result_label.config(text="Please upload an image first!")
        return
    
    # Prepare image
    img_array = image.img_to_array(uploaded_img.resize((224,224))) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    predictions = model.predict(img_array)
    pred_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions) * 100
    
    # Display result
    result_label.config(text=f"Prediction: {pred_class}\nConfidence: {confidence:.2f}%")

# GUI widgets
upload_btn = Button(root, text="Upload Image", command=upload_image, width=20, bg="lightblue")
upload_btn.pack(pady=20)

img_label = Label(root)
img_label.pack()

predict_btn = Button(root, text="Predict", command=predict, width=20, bg="lightgreen")
predict_btn.pack(pady=20)

result_label = Label(root, text="", font=("Arial", 14))
result_label.pack(pady=20)

# Run the GUI loop
root.mainloop()
