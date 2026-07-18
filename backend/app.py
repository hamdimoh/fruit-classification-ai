import os
import joblib
import numpy as np
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights
from transformers import CLIPProcessor, CLIPModel

# --- INITIALISIERUNG DER LAUFZEITUMGEBUNG ---
app = Flask(__name__)
CORS(app)  # Middleware für Cross-Origin Resource Sharing (Frontend-Backend-Kommunikation)

print("\n" + "="*60)
print("🚀 SYSTEM START: INTELLIGENT CLIP (PROMPT ENGINEERING)")
print("="*60)

# --- 1. PFAD-KONFIGURATION ---
# Definition absoluter Pfade für Robustheit gegenüber Ausführungskontexten.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.normpath(os.path.join(BASE_DIR, '../models'))

# --- 2. MODELLE & KLASSEN-INITIALISIERUNG ---
loaded_models = {}
class_names = [] 

# SEMANTISCHES MAPPING (PROMPT ENGINEERING)
# Definition von natürlichsprachlichen Deskriptoren für die Zero-Shot-Inferenz.
# Dies optimiert die semantische Einbettung durch das CLIP-Modell.
CLIP_PROMPTS = {
    "apfel_rot": "a photo of a red apple",
    "apfel_gruen": "a photo of a green apple",
    "apfel_golden_delicious": "a photo of a yellow apple",
    "banane": "a photo of a yellow banana",
    "kirsche": "a photo of a cherry",
    "traube": "a photo of grapes",
    "mango": "a photo of a mango",
    "erdbeere": "a photo of a strawberry",
    "pfirsich": "a photo of a peach",
    "orange": "a photo of an orange",
    "kiwi": "a photo of a kiwi fruit",
    "wassermelone": "a photo of a watermelon",
    "granatapfel": "a photo of a pomegranate",
    "grapefruit_rosa": "a photo of a pink grapefruit",
    "grapefruit_weiss": "a photo of a white grapefruit",
    "ananas": "a photo of a pineapple"
    # Erweiterbar für weitere Klassen
}

# Konfiguration der zu ladenden Klassifikatoren (Dateinamen)
model_files = {
    "Logistic Regression": "model_logistic_regression.joblib",
    "SVM": "model_svm.joblib",
    "Random Forest": "model_random_forest.joblib",
    "KNN": "model_knn.joblib",
    "LightGBM": "model_lightgbm.joblib",
    "MLP Neural Net": "model_mlp_neural_net.joblib"
}

print("\n--- Initialisierung der diskriminativen Modelle ---")
for display_name, filename in model_files.items():
    path = os.path.join(MODEL_DIR, filename)
    try:
        # Deserialisierung der Modelle mittels Joblib
        model = joblib.load(path)
        loaded_models[display_name] = model
        # Automatische Extraktion der Klassenlabels aus dem ersten verfügbaren Modell
        if not class_names and hasattr(model, 'classes_'):
            class_names = model.classes_.tolist()
            print(f"ℹ️ Klassen-Taxonomie erkannt: {class_names}")
    except Exception as e:
        print(f"⚠️ Modell '{display_name}' konnte nicht geladen werden: {e}")

# --- 3. BACKBONE-INITIALISIERUNG (FEATURE EXTRACTION) ---
print("\n--- Initialisierung der Deep-Learning Backbones ---")

# A) ResNet50 (Feature Extractor)
# Nutzung vortrainierter ImageNet-Gewichte. Entfernung des Klassifikationskopfes (FC-Layer).
weights = ResNet50_Weights.DEFAULT
resnet_full = resnet50(weights=weights)
resnet_base = torch.nn.Sequential(*(list(resnet_full.children())[:-1]))
resnet_base.eval() # Setzen des Modus auf Evaluation (deaktiviert Dropout/BatchNorm-Updates)
preprocess_resnet = weights.transforms()

# B) CLIP (Multimodal Encoder)
# Lädt Vision-Transformer (ViT) und Text-Encoder für semantisches Matching.
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

# --- 4. KERNFUNKTIONEN FÜR INFERENZ ---

def get_resnet_features(pil_img):
    """
    Extrahiert den 2048-dimensionalen Merkmalsvektor mittels ResNet50.
    Pipeline: Preprocessing -> Forward Pass -> Flatten.
    """
    try:
        img_t = preprocess_resnet(pil_img).unsqueeze(0)
        with torch.no_grad():
            return resnet_base(img_t).flatten().numpy().reshape(1, -1)
    except Exception as e:
        print(f"⚠️ ResNet Feature-Extraktion fehlgeschlagen: {e}")
        return None

def get_smart_clip_prediction(pil_img, classes):
    """
    Führt Zero-Shot-Klassifikation mittels CLIP durch.
    Nutzt 'Prompt Engineering', um Klassennamen in semantische Sätze zu transformieren.
    """
    try:
        # 1. Konstruktion der Prompts (Sätze) für den Text-Encoder
        prompts = [CLIP_PROMPTS.get(name, f"a photo of a {name}") for name in classes]
        
        # 2. Tokenisierung und multimodaler Forward-Pass
        inputs = clip_processor(text=prompts, images=pil_img, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = clip_model(**inputs)
        
        # 3. Berechnung der Wahrscheinlichkeiten (Softmax über Logits)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
        return probs.detach().numpy()
    except Exception as e:
        print(f"CLIP Inferenz-Fehler: {e}")
        return None

def format_prediction(probs, classes):
    """
    Formatiert Rohwahrscheinlichkeiten in eine sortierte JSON-Struktur für das Frontend.
    """
    data = []
    for i, name in enumerate(classes):
        if i < len(probs):
            data.append({"name": name, "value": round(float(probs[i])*100, 2)})
    # Sortierung absteigend nach Konfidenz
    data.sort(key=lambda x: x["value"], reverse=True)
    return data

# --- 5. API-ENDPOINT ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    Haupt-Endpoint für die Inferenz-Pipeline.
    Verarbeitet Bild-Uploads und aggregiert Vorhersagen von ResNet-Modellen und CLIP.
    """
    if 'file' not in request.files: return jsonify({'error': 'No file'}), 400
    
    try:
        file = request.files['file']
        img = Image.open(file).convert("RGB")
        
        # Phase 1: Feature-Extraktion (ResNet)
        feat_resnet = get_resnet_features(img)
        
        response_data = {
            "resnet_models": {},
            "clip_result": []
        }

        # Phase 2: Inferenz der klassischen ML-Modelle (basierend auf ResNet-Features)
        if feat_resnet is not None:
            for name, model in loaded_models.items():
                try:
                    probs = model.predict_proba(feat_resnet)[0]
                    response_data["resnet_models"][name] = format_prediction(probs, class_names)
                except Exception as e:
                    print(f"⚠️ Inferenz mit Modell '{name}' fehlgeschlagen: {e}")

        # Phase 3: CLIP Zero-Shot Inferenz (Semantisch)
        # Nutzt das vortrainierte Wissen des Modells (ohne explizites Feintuning).
        if class_names:
            clip_probs = get_smart_clip_prediction(img, class_names)
            if clip_probs is not None:
                response_data["clip_result"] = format_prediction(clip_probs, class_names)

        return jsonify(response_data)

    except Exception as e:
        print(f"SERVER ERROR: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Start des Flask-Entwicklungsservers
    app.run(debug=True, port=5000)