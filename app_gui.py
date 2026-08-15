import os
import cv2
import numpy as np
import tensorflow as tf
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

from heap_extractor import extract_centre_region, CENTER_RATIO

# ============================================================
# SETTINGS
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), "cement_centre_cnn.tflite")
KERAS_MODEL_PATH = os.path.join(os.path.dirname(__file__), "cement_centre_cnn.keras")
IMG_SIZE = 128

CLASS_NAMES = [
    "Fly_Ash_Cement",
    "GGBS",
    "OPC_53",
    "PPC",
    "White_Cement"
]

# Load Model
interpreter = None
keras_model = None

if os.path.exists(MODEL_PATH):
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        print("TFLite Model loaded successfully.")
    except Exception as e:
        print("Failed to load TFLite model:", e)

if interpreter is None and os.path.exists(KERAS_MODEL_PATH):
    try:
        keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
        print("Keras Model loaded successfully.")
    except Exception as e:
        print("Failed to load Keras model:", e)


def predict_heap(centre_crop):
    test_image = cv2.resize(centre_crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    test_image = test_image.astype(np.float32) / 255.0
    test_image = np.expand_dims(test_image, axis=0)

    if interpreter is not None:
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        interpreter.set_tensor(input_details[0]['index'], test_image)
        interpreter.invoke()
        probabilities = interpreter.get_tensor(output_details[0]['index'])[0]
    elif keras_model is not None:
        prediction = keras_model.predict(test_image, verbose=0)
        probabilities = prediction[0]
    else:
        raise RuntimeError("No trained model loaded!")

    predicted_index = np.argmax(probabilities)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = probabilities[predicted_index] * 100

    return predicted_class, confidence, probabilities


def predict_image():
    file_path = filedialog.askopenfilename(
        title="Select Cement Test Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp")]
    )

    if not file_path:
        return

    try:
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError("Could not read selected image file.")

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Extract centre heap region
        centre_crop, centre_only, final_mask, (cx, cy) = extract_centre_region(image_rgb)

        # Predict
        predicted_class, confidence, probabilities = predict_heap(centre_crop)

        # Display Images
        show_images(image_rgb, centre_crop)

        # Display Results in Box
        result_text.delete("1.0", tk.END)

        result_text.insert(tk.END, "============================================\n")
        result_text.insert(tk.END, "       CEMENT CNN CLASSIFICATION RESULTS    \n")
        result_text.insert(tk.END, "============================================\n\n")

        result_text.insert(tk.END, f"File: {os.path.basename(file_path)}\n")
        result_text.insert(tk.END, f"Heap Centre Coordinates: ({cx}, {cy})\n")
        result_text.insert(tk.END, f"Centre Ratio: {CENTER_RATIO * 100:.0f}%\n\n")

        result_text.insert(tk.END, f"PREDICTED CEMENT TYPE: {predicted_class}\n")
        result_text.insert(tk.END, f"CONFIDENCE SCORE     : {confidence:.2f}%\n\n")

        result_text.insert(tk.END, "ALL CLASS PROBABILITIES:\n")
        result_text.insert(tk.END, "--------------------------------------------\n")

        sorted_indices = np.argsort(probabilities)[::-1]
        for index in sorted_indices:
            name = CLASS_NAMES[index]
            prob = probabilities[index] * 100
            result_text.insert(tk.END, f"{name:<22} {prob:>7.2f}%\n")

        result_text.insert(tk.END, "--------------------------------------------\n")

        if confidence < 60:
            result_text.insert(tk.END, "\n[WARNING] Low confidence prediction.\nEnsure clear lighting and complete heap visibility.\n")
        elif confidence < 80:
            result_text.insert(tk.END, "\n[NOTE] Moderate confidence prediction.\n")
        else:
            result_text.insert(tk.END, "\n[SUCCESS] High model confidence.\n")

    except Exception as e:
        messagebox.showerror("Classification Error", str(e))


def show_images(orig_img, crop_img):
    # Original image preview
    pil_orig = Image.fromarray(orig_img)
    pil_orig.thumbnail((320, 240))
    photo_orig = ImageTk.PhotoImage(pil_orig)
    orig_label.config(image=photo_orig)
    orig_label.image = photo_orig

    # Crop image preview
    pil_crop = Image.fromarray(crop_img)
    pil_crop.thumbnail((200, 200))
    photo_crop = ImageTk.PhotoImage(pil_crop)
    crop_label.config(image=photo_crop)
    crop_label.image = photo_crop


# ============================================================
# TKINTER GUI INITIALIZATION
# ============================================================
root = tk.Tk()
root.title("Cement Type Classifier - Centre Region Analysis")
root.geometry("820x820")
root.configure(bg="#0F172A")

# Title Header
title_frame = tk.Frame(root, bg="#0F172A")
title_frame.pack(pady=15)

title = tk.Label(title_frame, text="CEMENT TYPE CLASSIFICATION", font=("Arial", 20, "bold"), fg="#F8FAFC", bg="#0F172A")
title.pack()

subtitle = tk.Label(title_frame, text="Centre-of-Heap CNN Analysis | TensorFlow Lite & OpenCV", font=("Arial", 10), fg="#94A3B8", bg="#0F172A")
subtitle.pack(pady=3)

# Button
upload_btn = tk.Button(
    root,
    text="UPLOAD CEMENT HEAP IMAGE",
    font=("Arial", 12, "bold"),
    bg="#2563EB",
    fg="#FFFFFF",
    activebackground="#1D4ED8",
    activeforeground="#FFFFFF",
    command=predict_image,
    padx=20,
    pady=8,
    bd=0,
    cursor="hand2"
)
upload_btn.pack(pady=10)

# Images Container
img_frame = tk.Frame(root, bg="#0F172A")
img_frame.pack(pady=10)

orig_subframe = tk.Frame(img_frame, bg="#1E293B", padx=10, pady=10)
orig_subframe.pack(side=tk.LEFT, padx=10)
tk.Label(orig_subframe, text="Original Cement Image", font=("Arial", 9, "bold"), fg="#CBD5E1", bg="#1E293B").pack()
orig_label = tk.Label(orig_subframe, bg="#1E293B")
orig_label.pack(pady=5)

crop_subframe = tk.Frame(img_frame, bg="#1E293B", padx=10, pady=10)
crop_subframe.pack(side=tk.LEFT, padx=10)
tk.Label(crop_subframe, text="Extracted Heap Crop", font=("Arial", 9, "bold"), fg="#CBD5E1", bg="#1E293B").pack()
crop_label = tk.Label(crop_subframe, bg="#1E293B")
crop_label.pack(pady=5)

# Results Box
result_text = tk.Text(
    root,
    width=80,
    height=18,
    font=("Consolas", 10),
    bg="#1E293B",
    fg="#F8FAFC",
    insertbackground="#F8FAFC",
    bd=0,
    padx=15,
    pady=15
)
result_text.pack(padx=20, pady=15)

if __name__ == "__main__":
    root.mainloop()
