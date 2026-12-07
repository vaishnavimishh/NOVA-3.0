
import logging
import os
from pathlib import Path

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError

from mlx_vlm import load, generate, apply_chat_template


# --------------------------------------------------
# NOVA VLM CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MODEL_PATH = os.environ.get(
    "NOVA_VLM_MODEL",
    "LiquidAI/LFM2.5-VL-3B-MLX-6bit"
)

UPLOAD_DIR = Path(__file__).parent / "vlm_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

logging.basicConfig(level=logging.INFO)


# --------------------------------------------------
# LOAD MODEL ONCE
# --------------------------------------------------

print("\nLoading NOVA Vision Language Model...")

model, processor = load(MODEL_PATH)

print("NOVA VLM loaded successfully!\n")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ready",
        "model": "LFM2.5-VL-3B-MLX-6bit"
    })


# --------------------------------------------------
# IMAGE + ARTICLE ANALYSIS
# --------------------------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():

    image_path = None

    try:

        # Validate image upload
        if "image" not in request.files:
            return jsonify({
                "error": "No image uploaded"
            }), 400

        image = request.files["image"]

        if not image.filename:
            return jsonify({
                "error": "Please select an image"
            }), 400

        extension = Path(
            secure_filename(image.filename)
        ).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            return jsonify({
                "error": "Unsupported image format"
            }), 400

        # Validate article text
        article_text = request.form.get(
            "article_text", ""
        ).strip()

        if not article_text:
            return jsonify({
                "error": "Please provide article text"
            }), 400

        # Save temporary image
        image_path = UPLOAD_DIR / "current_analysis"

        image_path = image_path.with_suffix(extension)

        image.save(image_path)

        # Validate actual image contents
        try:
            with Image.open(image_path) as img:
                img.verify()

        except (UnidentifiedImageError, OSError):
            return jsonify({
                "error": "Uploaded file is not a valid image"
            }), 400

        # --------------------------------------------------
        # MULTIMODAL PROMPT
        # --------------------------------------------------

        analysis_instructions = f"""
You are the independent visual analysis component of NOVA,
a research prototype for multimodal misinformation analysis.

ARTICLE TEXT:

{article_text}

Analyze the supplied image in relation to the article.

Return your response using these sections:

1. VISUAL DESCRIPTION:
Describe only what is visibly present in the image.

2. ARTICLE-IMAGE RELATIONSHIP:
Classify the relationship as:
- Contextually consistent
- Potentially mismatched
- Inconclusive

Explain your reasoning.

3. OBSERVATIONS:
List specific visual details supporting your assessment.

4. LIMITATIONS:
Explain what cannot be verified from the image alone.

IMPORTANT RULES:

- Do not assume an image is genuine or manipulated.
- Do not claim that an article is true or false based only on an image.
- Clearly communicate uncertainty.
- Do not invent details that are not visible.
- Distinguish visual observations from contextual assumptions.
"""

        # Image placeholder is required by the model
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": analysis_instructions
                    }
                ]
            }
        ]

        prompt = apply_chat_template(
            processor,
            model.config,
            messages,
            add_generation_prompt=True,
            num_images=1
        )

        # --------------------------------------------------
        # RUN INDEPENDENT VLM INFERENCE
        # --------------------------------------------------

        logging.info("Starting NOVA VLM inference")

        result = generate(
            model,
            processor,
            prompt,
            image=str(image_path),
            max_tokens=350,
            temperature=0.0,
            verbose=False
        )

        logging.info("NOVA VLM inference completed")

        # --------------------------------------------------
        # RESPONSE
        # --------------------------------------------------

        return jsonify({
            "model": "LFM2.5-VL-3B-MLX-6bit",
            "analysis": result.text,
            "generation_tokens": result.generation_tokens,
            "finish_reason": result.finish_reason,
            "status": "success"
        })

    except Exception as error:

        logging.exception("NOVA VLM analysis failed")

        return jsonify({
            "error": "VLM analysis failed",
            "details": str(error)
        }), 500

    finally:

        # Remove temporary uploaded image
        if image_path and image_path.exists():

            try:
                image_path.unlink()

            except OSError:
                logging.warning(
                    "Could not remove temporary image"
                )


# --------------------------------------------------
# START SERVICE
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False,
        threaded=False
    )
