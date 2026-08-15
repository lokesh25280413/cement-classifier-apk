# Cement Classifier - Android APK Guide

This repository contains everything needed to run, test, and build the **Cement Classifier Android App (`.apk`)**.

---

## 📱 Option 1: Build Android APK via GitHub Cloud (Recommended - 1-Click, Free)

No Android SDK or Linux required on your computer! GitHub Actions will build the `.apk` file for you automatically.

### Steps:
1. Push this folder to a GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Add cement classifier app and build spec"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/cement-classifier-apk.git
   git push -u origin main
   ```
2. Go to your repository on GitHub.com -> Click the **Actions** tab.
3. You will see the **Build Cement Classifier Android APK** workflow running.
4. Once completed (approx. 3-4 minutes), click on the workflow run and scroll to **Artifacts**.
5. Download **`Cement-Classifier-Android-APK`** — inside is your installable `.apk` file!

---

## 💻 Option 2: Build Android APK Locally on Windows (via WSL)

If you have Windows Subsystem for Linux (WSL) enabled:

1. Open WSL terminal (Ubuntu/Debian):
   ```bash
   sudo apt update
   sudo apt install -y git zip unzip openjdk-17-jdk python3-pip autoconf libtool pkg-config zlib1g-dev libffi-dev libssl-dev
   pip install buildozer cython
   ```
2. Navigate to your project directory in WSL:
   ```bash
   cd /mnt/c/Users/lokes/Downloads/cement_apk
   ```
3. Run Buildozer to compile the Android APK:
   ```bash
   buildozer -v android debug
   ```
4. Find your compiled APK file in `bin/cementclassifier-1.0.0-arm64-v8a-debug.apk`!

---

## 🖥️ Option 3: Test on Windows PC Immediately

You can run and test the complete app logic on your PC right now:

### Run Modern Flet Mobile Preview:
```bash
python main.py
```

### Run Modernized Desktop GUI:
```bash
python app_gui.py
```

---

## 📁 Included Files Overview

| File | Purpose |
| :--- | :--- |
| `cement_centre_cnn.tflite` | **Optimized Mobile Model** (4.29 MB) converted from your Keras model. |
| `heap_extractor.py` | **OpenCV Heap Processing Engine** (Otsu threshold, morph cleaning, ellipse ROI crop, centroid). |
| `main.py` | **Cross-Platform Mobile App** built with Flet (responsive UI, crop preview, probability bars). |
| `kivy_main.py` | **Native Android Kivy App** target for Buildozer packaging. |
| `buildozer.spec` | **Android Build Configuration** with required permissions and C/C++ libraries. |
| `.github/workflows/build_apk.yml` | **Automated GitHub Actions Cloud APK Builder**. |
| `app_gui.py` | **Desktop GUI App** for immediate testing on Windows. |
