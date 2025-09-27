import numpy as np
from tensorflow.keras.preprocessing import image

def load_and_prep_image(img_path, target_size=(224, 224)):
    """Load image and prepare it for model prediction"""
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def predict_image(model, img_path, class_names):
    """Predict class + healing percentage"""
    img_array = load_and_prep_image(img_path)
    preds = model.predict(img_array)[0]
    class_idx = np.argmax(preds)
    class_label = class_names[class_idx]
    confidence = preds[class_idx]

    healing_percent = round(confidence * 100, 2)
    return class_label, healing_percent, preds
