# =========================
# IMPORT LIBRARIES
# =========================
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# =========================
# CONSTANTS
# =========================
IMG_SIZE = 256

# =========================
# LOAD TRAINED MODEL
# =========================
tomato_model = load_model("tomato_disease_model.h5")

# =========================
# CLASS LABELS
# (Must be same order as training)
# =========================
class_labels = [
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold",
    "Septoria Leaf Spot",
    "Target Spot",
    "Tomato Yellow Leaf Curl Virus"
]

# =========================
# IMAGE PREPROCESSING
# =========================
def preprocess_single_image(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# =========================
# IMAGE PATH (TEST IMAGE)
# =========================
img_path = "test_leaf.jpg"   # <-- keep your test image here

# =========================
# PREDICTION
# =========================
img_data = preprocess_single_image(img_path)
predictions = tomato_model.predict(img_data)

# =========================
# RESULT
# =========================
predicted_index = np.argmax(predictions, axis=-1)[0]
predicted_class = class_labels[predicted_index]
confidence = np.max(predictions) * 100

print("Predicted Class Index :", predicted_index)
print("Predicted Disease    :", predicted_class)
print(f"Confidence           : {confidence:.2f}%")
