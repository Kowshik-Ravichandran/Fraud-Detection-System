import os
import json
import joblib
import numpy as np
from flask import Flask, render_template, send_from_directory, request, jsonify

app = Flask(__name__)

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Global variables for loaded models
_MODELS = {}

def get_model(name, prefix):
    full_name = f"{prefix}_{name}"
    if full_name not in _MODELS:
        model_path = os.path.join(MODELS_DIR, f"{full_name}.pkl")
        if os.path.exists(model_path):
            _MODELS[full_name] = joblib.load(model_path)
    return _MODELS.get(full_name)

@app.route("/")
def index():
    dataset = request.args.get('dataset', 'creditcard')
    results_file = os.path.join(OUTPUTS_DIR, f"results_{dataset}.json")

    if not os.path.exists(results_file):
        return f"Results not found for dataset '{dataset}'. Please run 'python src/generate_results.py' first."
    
    with open(results_file, "r") as f:
        data = json.load(f)
    
    return render_template("index.html", data=data, current_dataset=dataset)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        req_data = request.json
        features = np.array(req_data["features"]).reshape(1, -1)
        model_name = req_data.get("model", "random_forest")
        dataset_prefix = req_data.get("dataset", "creditcard")
        
        model = get_model(model_name, dataset_prefix)
        if not model:
            return jsonify({"error": f"Model not loaded: {dataset_prefix}_{model_name}"}), 400
            
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0].tolist()
        
        return jsonify({
            "prediction": prediction,
            "label": "Fraud" if prediction == 1 else "Normal",
            "confidence": probabilities[prediction],
            "all_probs": probabilities
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/outputs/<path:filename>")
def serve_outputs(filename):
    return send_from_directory(OUTPUTS_DIR, filename)

if __name__ == "__main__":
    app.run(debug=True, port=5001)
