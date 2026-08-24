import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import io
import base64
import h5py
import json

# -------------------- Flask App --------------------
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# -------------------- Settings --------------------
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
IMG_SIZE = (176, 208)
MODEL_PATH = r"Models\efficientnetb5_weighted_final.h5"

class_names = [
    'Mild Impairment',
    'Moderate Impairment',
    'No Impairment',
    'Very Mild Impairment'
]

CLASS_INFO = {
    'No Impairment': {
        'level': 0,
        'color': '#28a745',
        'description': 'No signs of cognitive impairment detected.'
    },
    'Very Mild Impairment': {
        'level': 1,
        'color': '#ffc107',
        'description': 'Very mild cognitive decline detected.'
    },
    'Mild Impairment': {
        'level': 2,
        'color': '#fd7e14',
        'description': 'Mild cognitive impairment detected.'
    },
    'Moderate Impairment': {
        'level': 3,
        'color': '#dc3545',
        'description': 'Moderate cognitive impairment detected.'
    }
}

# -------------------- Load Model --------------------
model = None

def strip_quantization_config(config):
    if isinstance(config, dict):
        config.pop('quantization_config', None)
        for v in config.values():
            strip_quantization_config(v)
    elif isinstance(config, list):
        for item in config:
            strip_quantization_config(item)
    return config

def load_model():
    global model
    if model is None:
        try:
            model = keras.models.load_model(MODEL_PATH, compile=False)
        except Exception:
            with h5py.File(MODEL_PATH, 'r') as f:
                config = json.loads(f.attrs['model_config'].decode())
                config = strip_quantization_config(config)
                model = keras.models.model_from_json(json.dumps(config))
                model.load_weights(MODEL_PATH)

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    return model

# -------------------- Utilities --------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_resized = img.resize((IMG_SIZE[1], IMG_SIZE[0]))
    img_array = np.expand_dims(np.array(img_resized), axis=0)
    return img_array, img


def is_mri_image(img, variance_threshold=15):
    """
    MRI images are mostly grayscale.
    This function rejects colorful non-MRI images.
    """
    img_np = np.array(img)

    if len(img_np.shape) == 3:
        r, g, b = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
        color_variance = (
            np.mean(np.abs(r - g)) +
            np.mean(np.abs(r - b)) +
            np.mean(np.abs(g - b))
        ) / 3
    else:
        color_variance = 0

    return color_variance < variance_threshold


def get_prediction(img_array):
    model = load_model()
    preds = model.predict(img_array, verbose=0)[0]
    idx = np.argmax(preds)
    return (
        class_names[idx],
        float(preds[idx]) * 100,
        {class_names[i]: float(preds[i]) * 100 for i in range(len(class_names))}
    )

# -------------------- Routes --------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file format'}), 400

    try:
        image_bytes = file.read()
        img_array, img = preprocess_image(image_bytes)

        # 🔴 MRI VALIDATION
        if not is_mri_image(img):
            return jsonify({
                'error': 'Uploaded image is not an MRI scan. Please upload a valid brain MRI image.'
            }), 400

        # ✅ Prediction
        predicted_class, confidence, all_probs = get_prediction(img_array)

        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        info = CLASS_INFO[predicted_class]

        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'confidence': round(confidence, 2),
            'level': info['level'],
            'color': info['color'],
            'description': info['description'],
            'all_probabilities': {k: round(v, 2) for k, v in all_probs.items()},
            'image': f'data:image/png;base64,{img_base64}'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/about')
def about():
    return render_template('about.html')


# -------------------- Run App --------------------
if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
