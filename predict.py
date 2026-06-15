import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("landmark_detector.keras")

class_names = [
    "EiffelTower",
    "IndiaGate",
    "RedFort",
    "TajMahal"
]

img_path = input("Enter image path: ")

img = image.load_img(img_path, target_size=(224,224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("\nPrediction:", predicted_class)
print(f"Confidence: {confidence:.2f}%")
"""
OUTPUT:
S C:\Users\SIVA\landmark dection> python predict.py
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634206.458160   13036 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634210.059780   13036 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
I0000 00:00:1780634211.363982   13036 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.
Enter image path: C:\Users\SIVA\landmark dection\test_images\EiffelTower\download (9) - Copy.jpg  
1/1 ━━━━━━━━━━━━━━━━━━━━ 1s 534ms/step

Prediction: EiffelTower
Confidence: 100.00%
PS C:\Users\SIVA\landmark dection> python predict.py
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634251.452980   25532 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634258.366493   25532 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
I0000 00:00:1780634261.172416   25532 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.
Enter image path: C:\Users\SIVA\landmark dection\test_images\IndiaGate\download (9).jpg  
1/1 ━━━━━━━━━━━━━━━━━━━━ 1s 517ms/step

Prediction: IndiaGate
Confidence: 99.99%
PS C:\Users\SIVA\landmark dection> python predict.py
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634334.992774    8924 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634341.769089    8924 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
I0000 00:00:1780634343.875264    8924 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.
Enter image path: C:\Users\SIVA\landmark dection\test_images\RedFort\images (4).jpg  
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 264ms/step

Prediction: RedFort
Confidence: 100.00%
PS C:\Users\SIVA\landmark dection> python predict.py
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634359.770874   13404 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780634363.492666   13404 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
I0000 00:00:1780634365.052084   13404 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
WARNING:tensorflow:TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11. Even if CUDA/cuDNN are installed, GPU will not be used. Please use WSL2 or the TensorFlow-DirectML plugin.
Enter image path: C:\Users\SIVA\landmark dection\test_images\TajMahal\download (51) - Copy.jpg  
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 268ms/step

Prediction: TajMahal
Confidence: 100.00%
"""