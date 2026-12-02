# NOVA — Multimodal Misinformation Research Platform

NOVA is a student-built, text-only NLP baseline inspired by the research landscape reviewed in Nasser et al. (2025), *A systematic review of multimodal fake news detection on social media using deep learning models*. The review covers multimodal deep-learning research; this application is a smaller educational implementation and must not be described as a reproduction of those systems.

## Run it in VS Code
1. Extract the ZIP and open the `NOVA` folder in VS Code.
2. Open Terminal → New Terminal.
3. Install dependencies: `pip install -r requirements.txt`
4. Start the app: `python app.py`
5. Open `http://127.0.0.1:5000`.

The trained model is included; no retraining is required.

## Implemented features
- Flask web application with a responsive midnight-black and olive interface.
- Text-only news-like content classification using TF-IDF (unigrams and bigrams) + Logistic Regression.
- REAL/FAKE class probability estimates.
- Per-input TF-IDF × Logistic Regression feature contributions (model explainability).
- Cautious low/moderate/strong model-preference bands; scores are explicitly not calibrated probabilities.
- Rule-based observations for sensational wording, absolute claims, source attribution, dates, URLs and numerical claims.
- A human verification checklist showing which evidence cues were or were not detected.
- Input-length validation and clearer uncertainty messaging.
- Text statistics and an evaluation dashboard with accuracy, precision, recall, F1 and a confusion matrix.
- Research context and a roadmap for multimodal extensions.

## Alignment with the research paper
Nasser et al. (2025) review 121 eligible studies selected from 963 records across 2018–2025. The review considers text, images, video, audio and user-profile/social-context features. It reports Transformers and RNNs as the most popular deep-learning approaches, followed by CNNs; Twitter and Weibo are frequently used datasets. Common evaluation measures include accuracy, precision, recall and F-score. The paper also discusses AUC, false-negative rate and cross-entropy loss, and identifies multilingual detection, hybrid models, explainable AI and real-time detection as future directions.

## What this prototype does NOT implement
- It does not process images, videos, audio or social-network/user-profile data.
- It does not implement Transformer, RNN, CNN, GAN or autoencoder architectures.
- It does not train on Twitter, Weibo, FakeNewsNet or other benchmark datasets.
- It does not fact-check claims, verify sources, dates or events.

The included dataset is a small, manually written educational sample. Reported metrics apply only to its held-out test split and should not be generalized to real-world news. A high model score is not proof of truth or deception. The probability output is not calibrated. Source/date/URL checks are simple text-pattern cues only; they do not open links or verify the cited material.

## Research reference
Nasser, M., Arshad, N. I., Ali, A., Alhussian, H., Saeed, F., Da’u, A., & Nafea, I. (2025). A systematic review of multimodal fake news detection on social media using deep learning models. *Results in Engineering, 26*, 104752. https://doi.org/10.1016/j.rineng.2025.104752


## NOVA 3.0 — live evidence investigation

The v3.0 upgrade adds a separate **Search live evidence** workflow while preserving the existing Flask site and the original local NLP classifier.

### What happens when a user investigates a claim

1. The backend extracts a compact keyword query from the submitted text.
2. It searches the GDELT DOC 2.0 news index for related articles from its recent rolling coverage window (approximately three months).
3. If a Google Fact Check Tools API key is configured, it also searches published ClaimReview fact-check records.
4. NOVA displays the article title, publisher domain, date metadata and original URL, plus any published fact-check rating and review link.
5. The system deliberately reports **UNVERIFIED** rather than turning article volume, a missing result, or a text-classifier score into a factual verdict.

### Live source configuration

**GDELT:** No API key is required for the DOC 2.0 article search. It is used for discovery of related coverage, not as a truth database. See the [GDELT DOC API announcement and query operators](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/).

**Google Fact Check Tools (optional):** Create/enable the Fact Check Tools API in a Google Cloud project, create an API key, then set the environment variable before starting Flask:

```bash
export GOOGLE_FACTCHECK_API_KEY="your_api_key_here"
python app.py
```

On Windows PowerShell:
```powershell
$env:GOOGLE_FACTCHECK_API_KEY="your_api_key_here"
python app.py
```

The key is never stored in source code. The Google API searches published fact-checked claims; it does not guarantee that every claim has been reviewed. See [Google Fact Check Tools API](https://developers.google.com/fact-check/tools/api/reference/rest) and [claims.search](https://developers.google.com/fact-check/tools/api/reference/rest/v1alpha1/claims/search).

### Important distinction: live news search is not fact verification

- Multiple articles can repeat the same original report; article count is not independent corroboration.
- Search results may be incomplete, delayed, duplicated, or irrelevant.
- A fact-check rating belongs to the publisher and the exact reviewed claim. It must not automatically be transferred to a merely similar claim.
- No matching result means **no match found**, not “fake”.
- The current live retrieval displays source metadata and links; it does not scrape and semantically verify the full text of every linked article.
- The local TF-IDF classifier is trained on a small illustrative dataset. Do not use its score as a factual verdict for current events.

### Train on a real labelled dataset

The current bundled `data/news_dataset.csv` has only 80 manually authored examples. It is useful for testing the application pipeline, not for real-world claims. Obtain a properly licensed and documented benchmark dataset such as FakeNewsNet (PolitiFact/GossipCop) from its official project source, follow its access and citation conditions, and convert it to:

```csv
text,label
"Article headline and body text",REAL
"Another article headline and body text",FAKE
```

Then run:

```bash
pip install -r requirements-ml.txt
python train.py --data data/your_real_dataset.csv
```

For a defensible experiment, use article IDs/event IDs to avoid the same story leaking across train and test; retain a separate test set; report class balance, precision, recall, F1, ROC-AUC and the confusion matrix. Do not claim benchmark performance until the model has actually been trained and evaluated on the licensed dataset.

### Current implementation status

- Existing Flask UI and local classifier: retained.
- Traditional ML training: Logistic Regression and Linear SVM training script included.
- Live related-news search: implemented using GDELT DOC 2.0.
- Published fact-check search: implemented when the optional Google API key is configured.
- Deep Transformer fine-tuning, image-text semantic consistency, multilingual testing, event-aware evaluation and source-independence analysis: planned next stages, not yet implemented in this build.

This distinction is intentional: NOVA should expose exactly what it has measured or retrieved and avoid presenting an impressive-looking but unsupported “fake/real” verdict.
