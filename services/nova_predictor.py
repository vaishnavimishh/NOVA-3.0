
from pathlib import Path

import joblib
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# 1. PROJECT PATHS AND DEVICE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

LR_MODEL_PATH = BASE_DIR / "models" / "phase1_baseline" / "logistic_regression.joblib"
BERT_MODEL_PATH = BASE_DIR / "models" / "distilbert"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# --------------------------------------------------
# 2. LOAD MACHINE LEARNING MODEL
# --------------------------------------------------

print("Loading NOVA Logistic Regression model...")

lr_model = joblib.load(LR_MODEL_PATH)


# --------------------------------------------------
# 3. LOAD DEEP LEARNING MODEL
# --------------------------------------------------

print("Loading NOVA DistilBERT model...")

tokenizer = AutoTokenizer.from_pretrained(str(BERT_MODEL_PATH))

bert_model = AutoModelForSequenceClassification.from_pretrained(
    str(BERT_MODEL_PATH)
)

bert_model.to(DEVICE)
bert_model.eval()

print(f"NOVA models loaded successfully on {DEVICE}!")


# --------------------------------------------------
# 4. LOGISTIC REGRESSION PREDICTION
# --------------------------------------------------

def predict_logistic_regression(text):

    probabilities = lr_model.predict_proba([text])[0]

    scores = {}

    for class_id, probability in zip(lr_model.classes_, probabilities):
        label = "REAL" if int(class_id) == 1 else "FAKE"
        scores[label] = float(probability)

    prediction = max(scores, key=scores.get)

    return {
        "prediction": prediction,
        "scores": scores
    }


# --------------------------------------------------
# 5. DISTILBERT PREDICTION
# --------------------------------------------------

def predict_distilbert(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = bert_model(**inputs)

        probabilities = F.softmax(outputs.logits, dim=1)[0]

    scores = {
        "FAKE": float(probabilities[0].cpu()),
        "REAL": float(probabilities[1].cpu())
    }

    prediction = max(scores, key=scores.get)

    return {
        "prediction": prediction,
        "scores": scores
    }


# --------------------------------------------------
# 6. LOGISTIC REGRESSION EXPLANATION
# --------------------------------------------------

def explain_prediction(text, prediction, top_n=5):

    vectorizer = lr_model.named_steps["tfidf"]
    classifier = lr_model.named_steps["classifier"]

    vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()

    coefficients = classifier.coef_[0]

    contributions = vector.multiply(coefficients).toarray()[0]

    terms = []

    for index in vector.indices:

        contribution = float(contributions[index])

        if contribution == 0:
            continue

        terms.append({
            "term": str(feature_names[index]),
            "contribution": contribution,
            "favours": "REAL" if contribution > 0 else "FAKE"
        })

    if prediction == "REAL":
        terms.sort(
            key=lambda item: item["contribution"],
            reverse=True
        )
    else:
        terms.sort(
            key=lambda item: item["contribution"]
        )

    return terms[:top_n]


# --------------------------------------------------
# 7. MAIN NOVA PREDICTION FUNCTION
# --------------------------------------------------

def predict_headline(text):

    clean_text = text.strip()

    if not clean_text:
        raise ValueError("Please enter a headline to analyze.")

    ml_result = predict_logistic_regression(clean_text)

    dl_result = predict_distilbert(clean_text)

    ml_explanation = explain_prediction(
        clean_text,
        ml_result["prediction"]
    )

    models_agree = (
        ml_result["prediction"] == dl_result["prediction"]
    )

    if models_agree:
        agreement_note = (
            "Both models produced the same classification."
        )
    else:
        agreement_note = (
            "The models disagree. Further evidence and "
            "human verification are recommended."
        )

    return {
        "input_text": clean_text,

        "models": {
            "logistic_regression": {
                **ml_result,
                "explanation": ml_explanation
            },

            "distilbert": dl_result
        },

        "models_agree": models_agree,

        "agreement_note": agreement_note,

        "score_note": (
            "Scores are model outputs, not calibrated "
            "probabilities or proof of factual accuracy."
        ),

        "disclaimer": (
            "NOVA classifies headline patterns. It does not "
            "independently verify whether a news claim is true."
        )
    }
