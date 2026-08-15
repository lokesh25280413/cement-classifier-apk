"""
Kivy / KivyMD Mobile Application for Cement Type Classification
Engineered for compilation to native Android APK using Buildozer.
"""

import os
import cv2
import numpy as np
import tensorflow as tf

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image as KivyImage
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.graphics.texture import Texture
from kivy.core.window import Window
from plyer import filechooser

from heap_extractor import extract_centre_region, CENTER_RATIO

IMG_SIZE = 128
CLASS_NAMES = [
    "Fly_Ash_Cement",
    "GGBS",
    "OPC_53",
    "PPC",
    "White_Cement"
]


class CementClassifierApp(App):
    def build(self):
        self.title = "Cement Classifier"
        Window.clearcolor = (0.06, 0.09, 0.16, 1)

        self.interpreter = None
        self.load_model()

        main_layout = BoxLayout(orientation='vertical', padding=15, spacing=10)

        # Title Label
        title_label = Label(
            text="Cement Type Classifier",
            font_size='22sp',
            bold=True,
            size_hint=(1, 0.08),
            color=(0.97, 0.98, 0.99, 1)
        )
        main_layout.add_widget(title_label)

        # Subtitle
        sub_label = Label(
            text="Centre-of-Heap CNN Analysis",
            font_size='13sp',
            size_hint=(1, 0.04),
            color=(0.58, 0.64, 0.72, 1)
        )
        main_layout.add_widget(sub_label)

        # Image Displays Layout
        img_layout = BoxLayout(orientation='horizontal', spacing=10, size_hint=(1, 0.35))
        
        self.orig_image_widget = KivyImage(size_hint=(0.5, 1))
        self.crop_image_widget = KivyImage(size_hint=(0.5, 1))

        img_layout.add_widget(self.orig_image_widget)
        img_layout.add_widget(self.crop_image_widget)
        main_layout.add_widget(img_layout)

        # File Select Button
        select_btn = Button(
            text="SELECT CEMENT HEAP IMAGE",
            font_size='15sp',
            bold=True,
            size_hint=(1, 0.08),
            background_color=(0.14, 0.38, 0.92, 1)
        )
        select_btn.bind(on_release=self.open_file_chooser)
        main_layout.add_widget(select_btn)

        # Prediction Result Label
        self.result_label = Label(
            text="Select an image to analyze.",
            font_size='16sp',
            bold=True,
            size_hint=(1, 0.1),
            color=(0.22, 0.74, 0.97, 1)
        )
        main_layout.add_widget(self.result_label)

        # Scrollable Detail Logs
        scroll = ScrollView(size_hint=(1, 0.35))
        self.detail_label = Label(
            text="Waiting for input image...",
            font_size='13sp',
            size_hint_y=None,
            color=(0.78, 0.83, 0.88, 1),
            halign='left',
            valign='top'
        )
        self.detail_label.bind(texture_size=self.detail_label.setter('size'))
        scroll.add_widget(self.detail_label)
        main_layout.add_widget(scroll)

        return main_layout

    def load_model(self):
        model_path = os.path.join(os.path.dirname(__file__), "cement_centre_cnn.tflite")
        if os.path.exists(model_path):
            try:
                self.interpreter = tf.lite.Interpreter(model_path=model_path)
                self.interpreter.allocate_tensors()
                print("TFLite Model successfully loaded in Kivy App.")
            except Exception as e:
                print("Error loading TFLite model:", e)

    def open_file_chooser(self, instance):
        try:
            filechooser.open_file(on_selection=self.handle_file_selection)
        except Exception as e:
            print("File chooser exception:", e)

    def handle_file_selection(self, selection):
        if selection and len(selection) > 0:
            file_path = selection[0]
            self.analyze_image(file_path)

    def analyze_image(self, file_path):
        try:
            image_bgr = cv2.imread(file_path)
            if image_bgr is None:
                self.result_label.text = "Could not read selected image."
                return

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            centre_crop, centre_only, final_mask, (cx, cy) = extract_centre_region(image_rgb)

            self.update_kivy_image(self.orig_image_widget, image_rgb)
            self.update_kivy_image(self.crop_image_widget, centre_crop)

            # Model inference
            test_image = cv2.resize(centre_crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            test_image = (test_image.astype(np.float32) / 255.0)
            test_image = np.expand_dims(test_image, axis=0)

            if self.interpreter is not None:
                input_details = self.interpreter.get_input_details()
                output_details = self.interpreter.get_output_details()
                self.interpreter.set_tensor(input_details[0]['index'], test_image)
                self.interpreter.invoke()
                probabilities = self.interpreter.get_tensor(output_details[0]['index'])[0]
            else:
                self.result_label.text = "Error: Model file not loaded."
                return

            pred_index = np.argmax(probabilities)
            pred_class = CLASS_NAMES[pred_index]
            confidence = probabilities[pred_index] * 100

            self.result_label.text = f"Class: {pred_class.replace('_', ' ')} ({confidence:.2f}%)"

            log_text = f"HEAP CENTRE DETAILS:\n"
            log_text += f"Center Coordinates : ({cx}, {cy})\n"
            log_text += f"Center Ratio       : {int(CENTER_RATIO*100)}%\n\n"
            log_text += f"PROBABILITY BREAKDOWN:\n"

            sorted_indices = np.argsort(probabilities)[::-1]
            for idx in sorted_indices:
                name = CLASS_NAMES[idx]
                prob = probabilities[idx] * 100
                log_text += f"• {name:<18} : {prob:>6.2f}%\n"

            self.detail_label.text = log_text

        except Exception as e:
            self.result_label.text = "Extraction / Prediction Error"
            self.detail_label.text = str(e)

    def update_kivy_image(self, kivy_img_widget, numpy_rgb):
        buf = cv2.flip(numpy_rgb, 0).tobytes()
        texture = Texture.create(size=(numpy_rgb.shape[1], numpy_rgb.shape[0]), colorfmt='rgb')
        texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
        kivy_img_widget.texture = texture


if __name__ == "__main__":
    CementClassifierApp().run()
