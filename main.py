import os
import cv2
import numpy as np
import tensorflow as tf
import flet as ft
from PIL import Image
import io
import base64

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

# Load TFLite Model if available, fallback to Keras
tflite_interpreter = None
keras_model = None

if os.path.exists(MODEL_PATH):
    try:
        tflite_interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        tflite_interpreter.allocate_tensors()
        input_details = tflite_interpreter.get_input_details()
        output_details = tflite_interpreter.get_output_details()
        print("TFLite Model Loaded Successfully")
    except Exception as e:
        print("TFLite load error:", e)

if tflite_interpreter is None and os.path.exists(KERAS_MODEL_PATH):
    try:
        keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
        print("Keras Model Loaded Successfully")
    except Exception as e:
        print("Keras load error:", e)


def predict_heap_crop(centre_crop):
    """Run model inference on the extracted heap crop."""
    test_image = cv2.resize(centre_crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    test_image = test_image.astype(np.float32) / 255.0
    test_image = np.expand_dims(test_image, axis=0)

    if tflite_interpreter is not None:
        input_details = tflite_interpreter.get_input_details()
        output_details = tflite_interpreter.get_output_details()
        tflite_interpreter.set_tensor(input_details[0]['index'], test_image)
        tflite_interpreter.invoke()
        probabilities = tflite_interpreter.get_tensor(output_details[0]['index'])[0]
    elif keras_model is not None:
        prediction = keras_model.predict(test_image, verbose=0)
        probabilities = prediction[0]
    else:
        raise RuntimeError("No model (TFLite or Keras) is loaded!")

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index] * 100)

    return predicted_class, confidence, probabilities


def numpy_to_b64(img_array):
    """Convert RGB NumPy array to base64 string for Flet Image display."""
    pil_img = Image.fromarray(img_array)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def main(page: ft.Page):
    page.title = "Cement Type Classifier"
    page.theme_mode = ft.ThemeMode.DARK
    page.padding = 20
    page.scroll = ft.ScrollMode.AUTO
    page.bgcolor = "#0F172A"

    # UI Header
    header = ft.Column([
        ft.Text("Cement Type Classification", size=26, weight=ft.FontWeight.BOLD, color="#F8FAFC"),
        ft.Text("Centre-of-Heap CNN Analysis", size=14, color="#94A3B8"),
    ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER)

    # Image views
    original_img = ft.Image(src="https://via.placeholder.com/400x300?text=No+Image+Selected", width=320, height=220, fit=ft.ImageFit.CONTAIN)
    crop_img = ft.Image(src="https://via.placeholder.com/200x200?text=Extracted+Heap+Crop", width=180, height=180, fit=ft.ImageFit.CONTAIN)

    # Result Card Components
    predicted_badge = ft.Container(
        content=ft.Text("Awaiting Image", size=18, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
        padding=10,
        bgcolor="#334155",
        border_radius=8,
        alignment=ft.alignment.center
    )

    confidence_text = ft.Text("Confidence: --%", size=16, weight=ft.FontWeight.W_600, color="#38BDF8")
    status_text = ft.Text("Upload a cement image to begin analysis.", size=12, color="#94A3B8")
    center_coords_text = ft.Text("Heap Centre: (--, --)", size=12, color="#CBD5E1")

    # Probabilities Progress Bars
    prob_bars_column = ft.Column(spacing=8)

    def update_probabilities_ui(probabilities):
        prob_bars_column.controls.clear()
        sorted_indices = np.argsort(probabilities)[::-1]
        for index in sorted_indices:
            name = CLASS_NAMES[index]
            prob = float(probabilities[index] * 100)
            is_top = (index == np.argmax(probabilities))
            
            bar_color = "#22C55E" if is_top else "#64748B"
            
            prob_bars_column.controls.append(
                ft.Column([
                    ft.Row([
                        ft.Text(name.replace("_", " "), size=13, weight=ft.FontWeight.W_600 if is_top else ft.FontWeight.NORMAL, color="#F8FAFC" if is_top else "#94A3B8"),
                        ft.Text(f"{prob:.2f}%", size=13, weight=ft.FontWeight.W_600 if is_top else ft.FontWeight.NORMAL, color="#38BDF8" if is_top else "#94A3B8")
                    ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                    ft.ProgressBar(value=prob/100.0, color=bar_color, bgcolor="#1E293B", height=8)
                ], spacing=2)
            )
        page.update()

    def process_file_path(file_path):
        if not file_path or not os.path.exists(file_path):
            return

        try:
            image_bgr = cv2.imread(file_path)
            if image_bgr is None:
                raise ValueError("Could not read image file.")
            
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            # Extract centre heap region
            centre_crop, centre_only, final_mask, (cx, cy) = extract_centre_region(image_rgb)
            
            # Predict
            predicted_class, confidence, probabilities = predict_heap_crop(centre_crop)
            
            # Update UI
            original_img.src_base64 = numpy_to_b64(image_rgb)
            crop_img.src_base64 = numpy_to_b64(centre_crop)
            
            predicted_badge.content.value = predicted_class.replace("_", " ")
            predicted_badge.bgcolor = "#166534" if confidence > 80 else ("#854D0E" if confidence > 60 else "#991B1B")
            
            confidence_text.value = f"Confidence: {confidence:.2f}%"
            center_coords_text.value = f"Heap Centre: ({cx}, {cy}) | Ratio: {int(CENTER_RATIO*100)}%"
            
            if confidence >= 80:
                status_text.value = "High confidence model prediction."
                status_text.color = "#4ADE80"
            elif confidence >= 60:
                status_text.value = "Moderate confidence prediction."
                status_text.color = "#FACC15"
            else:
                status_text.value = "WARNING: Low confidence prediction. Ensure clear lighting & complete heap visibility."
                status_text.color = "#F87171"
                
            update_probabilities_ui(probabilities)
            page.update()

        except Exception as ex:
            status_text.value = f"Error: {str(ex)}"
            status_text.color = "#F87171"
            page.update()

    # File Picker Setup
    def on_file_result(e: ft.FilePickerResultEvent):
        if e.files and len(e.files) > 0:
            process_file_path(e.files[0].path)

    file_picker = ft.FilePicker(on_result=on_file_result)
    page.overlay.append(file_picker)

    upload_btn = ft.ElevatedButton(
        "Select / Capture Cement Image",
        icon=ft.icons.IMAGE_SEARCH,
        style=ft.ButtonStyle(
            bgcolor="#2563EB",
            color="#FFFFFF",
            padding=15,
            shape=ft.RoundedRectangleBorder(radius=8)
        ),
        on_click=lambda _: file_picker.pick_files(
            dialog_title="Select Cement Heap Image",
            allowed_extensions=["jpg", "jpeg", "png", "bmp", "webp"]
        )
    )

    # Layout assembly
    page.add(
        header,
        ft.Divider(height=20, color="transparent"),
        ft.Row([upload_btn], alignment=ft.MainAxisAlignment.CENTER),
        ft.Divider(height=20, color="#334155"),
        
        ft.ResponsiveRow([
            ft.Column([
                ft.Text("Original Image", size=14, weight=ft.FontWeight.W_600, color="#CBD5E1"),
                original_img,
                center_coords_text,
            ], col={"sm": 12, "md": 6}, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            
            ft.Column([
                ft.Text("Extracted Heap Centre Region", size=14, weight=ft.FontWeight.W_600, color="#CBD5E1"),
                crop_img,
            ], col={"sm": 12, "md": 6}, horizontal_alignment=ft.CrossAxisAlignment.CENTER)
        ]),
        
        ft.Divider(height=20, color="#334155"),
        
        ft.Container(
            content=ft.Column([
                ft.Text("CLASSIFICATION RESULT", size=14, weight=ft.FontWeight.BOLD, color="#94A3B8"),
                predicted_badge,
                ft.Row([confidence_text], alignment=ft.MainAxisAlignment.CENTER),
                status_text,
                ft.Divider(height=15, color="#334155"),
                ft.Text("Class Probability Breakdown", size=13, weight=ft.FontWeight.W_600, color="#CBD5E1"),
                prob_bars_column
            ], spacing=10),
            padding=15,
            bgcolor="#1E293B",
            border_radius=12
        )
    )

if __name__ == "__main__":
    ft.app(target=main)
