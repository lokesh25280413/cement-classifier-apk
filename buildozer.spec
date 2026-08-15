[app]

# (str) Title of your application
title = Cement Classifier

# (str) Package name
package.name = cementclassifier

# (str) Package domain (needed for android/ios packaging)
package.domain = org.cement.analysis

# (str) Source code where the main.py lives
source.dir = .

# (list) Source files to include (let empty to include all the files)
source.include_exts = py,png,jpg,tflite,keras,kv,atlas

# (str) Application versioning
version = 1.0.0

# (list) Application requirements
# comma separated e.g. requirements = sqlite3,kivy
requirements = python3,kivy,numpy,opencv,tensorflow-lite,pillow,plyer

# (str) Custom source folders for requirements
# (list) Permissions
permissions = CAMERA,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,INTERNET

# (int) Target Android API, should be at least 33 for modern devices
android.api = 33

# (int) Minimum API your APK will support
android.minapi = 21

# (str) Android NDK version to use
android.ndk = 25b

# (bool) If True, then skip try to update the android sdk content
android.skip_update = False

# (bool) If True, then automatically accept SDK licenses
android.accept_sdk_license = True

# (str) Android entry point
android.entrypoint = org.kivy.android.PythonActivity

# (list) List of Java .jar files to add to the libs so that their classes don't get stripped
# (list) List of Android architectures to build for
android.archs = arm64-v8a, armeabi-v7a

# (bool) Enable AndroidX support
android.enable_androidx = True

[buildozer]

# (int) Log level (0 = error only, 1 = info, 2 = debug (with command output))
log_level = 2

# (int) Display warning if buildozer is run as root (0 = false, 1 = true)
warn_on_root = 1
