
from flask import Flask, render_template, request, jsonify
from pathlib import Path
import joblib
import re
import json
import math
import requests

from services.nova_predictor import predict_headline


# --------------------------------------------------
# NOVA CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).parent

app = Flask(__name__)

# Supports image uploads and article text
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MODEL = joblib.load(BASE / "models" / "news_classifier.joblib")

VLM_SERVICE_URL = "http://127.0.0.1:5001/analyze"


# --------------------------------------------------
# TEXT ANALYSIS CONFIGURATION
# --------------------------------------------------

SENSATIONAL = {
    "shocking", "secret", "miracle", "urgent", "guaranteed", "overnight",
    "instantly", "unbelievable", "exposed", "cure", "forever", "everyone",
    "never", "always", "breaking", "share", "forward", "exclusive", "banned",
    "hidden", "proven", "jaw-dropping", "miraculous"
}

ABSOLUTE = {
    "all", "every", "everyone", "never", "always",
    "completely", "guaranteed", "only", "100%"
}

SOURCE_CUES = re.compile(
    r"\b(according to|said|announced|reported|statement|press release|"
    r"spokesperson|ministry|department|officials|researchers|study|"
    r"survey|court filing|police)\b",
    re.I
)

DATE_CUES = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+"
    r"\d{1,2}(?:,\s*\d{4})?)\b",
    re.I
)

URL_CUES = re.compile(r"https?://|www\.", re.I)

NUMBER_CUES = re.compile(r"\b\d+(?:\.\d+)?%?\b")

STOP = set(
    "a an the and or but if then than so because as at by for from "
    "in into of on onto to with without is are was were be been being "
    "this that these those it its we they you your their our he she "
    "them his her not no do does did can could will would should may "
    "might has have had".split()
)


# --------------------------------------------------
# MODEL EXPLAINABILITY
# --------------------------------------------------

def explain_model(cleaned):
    """Return strongest non-zero TF-IDF x coefficient contributions."""

    vectorizer = MODEL.named_steps["tfidf"]
    classifier = MODEL.named_steps["classifier"]

    row = vectorizer.transform([cleaned])

    names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    positive_class = str(classifier.classes_[1])

    contributions = []

    for idx, value in zip(row.indices, row.data):

        term = str(names[idx]).lower()

        # Exclude common stopwords from displayed explanations
        if any(word in STOP for word in term.split()):
            continue

        impact = float(value * coefficients[idx])

        if abs(impact) < 1e-8:
            continue

        favored = (
            positive_class
            if impact > 0
            else str(classifier.classes_[0])
        )

        contributions.append({
            "term": str(names[idx]),
            "class": favored,
            "impact": round(abs(impact), 4),
            "direction": (
                "supports" if impact > 0
                else "pushes away from"
            )
        })

    contributions.sort(
        key=lambda item: item["impact"],
        reverse=True
    )

    return contributions[:8]


# --------------------------------------------------
# MAIN TEXT ANALYSIS
# --------------------------------------------------

def analyze_text(text):

    cleaned = re.sub(r"\s+", " ", text).strip()

    words = re.findall(
        r"\b[\w'-]+\b",
        cleaned.lower()
    )

    sentences = [
        s for s in re.split(r"[.!?]+", cleaned)
        if s.strip()
    ]

    probabilities = MODEL.predict_proba([cleaned])[0]

    classes = [str(c) for c in MODEL.classes_]

    prob_map = {
        c: float(probabilities[i])
        for i, c in enumerate(classes)
    }

    prediction = max(prob_map, key=prob_map.get)

    model_preference = prob_map[prediction]

    # Cautious confidence bands
    if model_preference < 0.60:

        certainty = "Low"

        certainty_note = (
            "The model has only a weak preference between "
            "the two labels. Treat this result as inconclusive."
        )

    elif model_preference < 0.75:

        certainty = "Moderate"

        certainty_note = (
            "The model shows a moderate preference, but its "
            "small training set limits reliability."
        )

    else:

        certainty = "Stronger"

        certainty_note = (
            "The model strongly prefers one label within its "
            "training setup; this is not proof and is not "
            "a calibrated probability."
        )

    signals = explain_model(cleaned)

    sensational_hits = sorted(set(words) & SENSATIONAL)

    absolute_hits = sorted(set(words) & ABSOLUTE)

    exclamations = cleaned.count("!")

    caps_words = re.findall(r"\b[A-Z]{3,}\b", text)

    source_present = bool(SOURCE_CUES.search(cleaned))

    date_present = bool(DATE_CUES.search(cleaned))

    url_present = bool(URL_CUES.search(cleaned))

    numbers = NUMBER_CUES.findall(cleaned)

    flags = []

    if sensational_hits:

        flags.append({
            "title": "Sensational vocabulary",
            "detail": (
                "Attention-grabbing terms found: "
                + ", ".join(sensational_hits[:6])
                + ". This is a style cue, not a factual test."
            ),
            "level": "medium"
        })

    if absolute_hits:

        flags.append({
            "title": "Absolute or sweeping wording",
            "detail": (
                "Broad terms found: "
                + ", ".join(absolute_hits[:6])
                + ". Check whether the claim is supported "
                "and properly qualified."
            ),
            "level": "medium"
        })

    if exclamations >= 2 or caps_words:

        flags.append({
            "title": "Emphatic formatting",
            "detail": (
                f"Found {exclamations} exclamation mark(s) "
                f"and {len(caps_words)} all-caps word(s)."
            ),
            "level": "low"
        })

    if not source_present:

        flags.append({
            "title": "No clear source attribution detected",
            "detail": (
                "The text does not contain common attribution "
                "phrases or named institutional cues. Look for "
                "the original publisher or speaker."
            ),
            "level": "medium"
        })

    if numbers and not source_present:

        flags.append({
            "title": "Check numerical claims",
            "detail": (
                f"Found {len(numbers)} number(s), but no obvious "
                "source attribution. Verify statistics against "
                "the original dataset or report."
            ),
            "level": "medium"
        })

    if not flags:

        flags.append({
            "title": "Few obvious style warnings",
            "detail": (
                "The rule-based checks found few common warning "
                "patterns. This does not establish that the "
                "story is accurate."
            ),
            "level": "low"
        })

    checks = [

        {
            "label": "Source or speaker attribution",
            "status": "Found" if source_present else "Not detected",
            "detail": (
                "A source-like phrase appears in the text."
                if source_present
                else "Find the original publisher, named speaker "
                     "or official statement."
            )
        },

        {
            "label": "Specific publication date",
            "status": "Found" if date_present else "Not detected",
            "detail": (
                "A date pattern appears in the text."
                if date_present
                else "Check when the story was first published "
                     "and whether it is current."
            )
        },

        {
            "label": "External link or reference",
            "status": "Found" if url_present else "Not detected",
            "detail": (
                "A URL appears in the text; it still needs "
                "to be opened and assessed."
                if url_present
                else "Look for a working link to the original "
                     "report, document or dataset."
            )
        },

        {
            "label": "Numbers and statistics",
            "status": (
                f"{len(numbers)} found"
                if numbers else "None detected"
            ),
            "detail": (
                "Cross-check each figure with its original source."
                if numbers
                else "No numerical claims were detected by "
                     "the simple pattern check."
            )
        }

    ]

    word_count = len(words)

    char_count = len(cleaned)

    avg_sentence = round(
        word_count / max(len(sentences), 1),
        1
    )

    unique_ratio = round(
        len(set(words)) / max(word_count, 1),
        2
    )

    reading_minutes = max(
        1,
        math.ceil(word_count / 200)
    )

    return {

        "prediction": prediction,

        "confidence": round(model_preference, 4),

        "certainty": certainty,

        "certainty_note": certainty_note,

        "probabilities": {
            k: round(v, 4)
            for k, v in prob_map.items()
        },

        "word_count": word_count,

        "character_count": char_count,

        "sentence_count": len(sentences),

        "avg_sentence_length": avg_sentence,

        "vocabulary_diversity": unique_ratio,

        "reading_time": f"{reading_minutes} min",

        "signals": signals,

        "flags": flags,

        "checks": checks,

        "disclaimer": (
            "NOVA is an educational text-pattern classifier "
            "trained on a small illustrative dataset. Its model "
            "preference is not a calibrated probability and does "
            "not verify facts, sources, dates, images or events. "
            "Style and source cues are prompts for further "
            "checking, not proof of misinformation."
        )
    }


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# --------------------------------------------------
# MODEL 1: EXISTING TEXT CLASSIFIER
# --------------------------------------------------

@app.route("/api/analyze", methods=["POST"])
def api_analyze():

    data = request.get_json(silent=True) or {}

    text = (data.get("text") or "").strip()

    if len(text) < 15:

        return jsonify({
            "error": "Please enter at least 15 characters for analysis."
        }), 400

    if len(text) > 12000:

        return jsonify({
            "error": "Please keep the article under 12,000 characters."
        }), 400

    return jsonify(analyze_text(text))


# --------------------------------------------------
# MODEL 2: EXISTING LOGISTIC REGRESSION + DISTILBERT
# --------------------------------------------------

@app.route("/api/nova-predict", methods=["POST"])
def api_nova_predict():

    data = request.get_json(silent=True) or {}

    text = (data.get("text") or "").strip()

    if len(text) < 15:

        return jsonify({
            "error": "Please enter at least 15 characters."
        }), 400

    if len(text) > 12000:

        return jsonify({
            "error": "Please keep the headline under 12,000 characters."
        }), 400

    try:

        result = predict_headline(text)

        return jsonify(result)

    except Exception:

        app.logger.exception("NOVA prediction failed")

        return jsonify({
            "error": (
                "Prediction could not be completed. "
                "Please try again."
            )
        }), 500


# --------------------------------------------------
# MODEL 3: INDEPENDENT VISION-LANGUAGE MODEL
# --------------------------------------------------

@app.route("/api/vlm-analyze", methods=["POST"])
def api_vlm_analyze():

    image = request.files.get("image")

    article_text = (
        request.form.get("article_text") or ""
    ).strip()

    if not image or not image.filename:

        return jsonify({
            "error": "Please upload an image."
        }), 400

    if not article_text:

        return jsonify({
            "error": "Please provide article text."
        }), 400

    try:

        response = requests.post(

            VLM_SERVICE_URL,

            files={
                "image": (
                    image.filename,
                    image.stream,
                    image.mimetype or "application/octet-stream"
                )
            },

            data={
                "article_text": article_text
            },

            timeout=300
        )

        try:

            result = response.json()

        except ValueError:

            app.logger.error(
                "NOVA VLM returned a non-JSON response."
            )

            return jsonify({
                "error": "NOVA VLM returned an invalid response."
            }), 502

        return jsonify(result), response.status_code

    except requests.Timeout:

        app.logger.exception("NOVA VLM request timed out.")

        return jsonify({
            "error": "VLM analysis timed out. Please try again."
        }), 504

    except requests.RequestException:

        app.logger.exception(
            "Could not connect to NOVA VLM service."
        )

        return jsonify({
            "error": (
                "NOVA VLM is unavailable. "
                "Please check that its service is running."
            )
        }), 503


# --------------------------------------------------
# RESEARCH METRICS
# --------------------------------------------------

@app.route("/api/metrics")
def api_metrics():

    path = BASE / "models" / "metrics.json"

    if not path.exists():

        return jsonify({
            "error": "Metrics are not available."
        }), 404

    return jsonify(json.loads(path.read_text()))


# --------------------------------------------------
# NOVA HEALTH CHECK
# --------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "model": "loaded",
        "version": "3.0",
    })


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
    host="127.0.0.1",
    debug=True,
    port=5050
)
