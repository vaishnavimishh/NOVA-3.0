# NOVA — Project Report

## Abstract
NOVA is a research-informed educational web application that demonstrates text-based fake-news pattern classification using Natural Language Processing. It uses TF-IDF feature extraction and Logistic Regression to classify news-like text and displays class probabilities, vocabulary associations, writing-style observations and evaluation metrics. The project is positioned as a lightweight text-only baseline within the broader multimodal fake-news detection field reviewed by Nasser et al. (2025). It does not reproduce the multimodal deep-learning systems surveyed in that paper.

## 1. Introduction and research motivation
Online news is shared through multiple modalities. The reference review describes fake-news detection using combinations of news text, images, video, audio and user-profile/social-context information. It reviews research published from 2018 to 2025 and selects 121 studies from 963 records. The review identifies Transformers and RNNs as the most popular deep-learning approaches, followed by CNNs.

## 2. Project objectives
1. Demonstrate a complete supervised NLP text-classification workflow.
2. Convert news-like text into numerical TF-IDF features.
3. Train and evaluate a Logistic Regression baseline.
4. Present model output and simple language observations in a web interface.
5. Relate the baseline to multimodal fake-news detection research and clearly state its limitations.

## 3. Research background
The review distinguishes single-modal and multimodal approaches. It describes textual characteristics such as style-based, linguistic/syntactic and context-structure features. Multimodal combinations include text with images, text with video, audio with video, and user-profile features with news content. The review highlights Twitter and Weibo among frequently used datasets. Common metrics include accuracy, precision, recall and F-score; it also discusses AUC, false-negative rate and cross-entropy loss.

## 4. Proposed and implemented methodology
**Input:** A user submits a headline or article text.

**Preprocessing:** The application normalizes whitespace and the TF-IDF pipeline tokenizes the input.

**Feature extraction:** TF-IDF represents unigrams and bigrams as numerical features.

**Classification:** Logistic Regression estimates the REAL/FAKE class probabilities.

**Presentation:** Flask returns the prediction, class probabilities, per-input TF-IDF × coefficient contributions, rule-based writing-style and source/date/URL/number cues, a human verification checklist, an uncertainty band and text statistics. The Model Insights page displays held-out test metrics and a confusion matrix.

**Important scope statement:** This is a text-only baseline trained on a small manually written illustrative dataset. It is not a multimodal model, does not use the benchmark datasets discussed in the review, and is not a deep-learning reproduction of the reviewed systems.

## 5. System modules
- News Analyzer: accepts text and displays classification output.
- Explainability: displays influential TF-IDF feature contributions for the submitted text.
- Verification Support: displays simple source/date/URL/number pattern checks and suggested human follow-up.
- Uncertainty: labels weak model preferences as inconclusive rather than presenting them as a confident verdict.
- Style Observations: flags a small set of sensational, absolute or emphatic writing patterns.
- Model Insights: displays accuracy, precision, recall, F1 and confusion matrix.
- About/Research: explains the review findings, implemented baseline and future research directions.

## 6. Results and evaluation
Insert the actual values displayed on the Model Insights page. Report accuracy, precision, recall and F1 together, and include the confusion matrix. These values describe only the held-out split from the small illustrative dataset; they are not evidence of real-world detection performance. The reference review cautions that accuracy alone may be insufficient and discusses additional measures such as AUC, false-negative rate and cross-entropy loss.

## 7. Limitations
- The dataset is small, manually written and not a standard public benchmark.
- The system analyses text only; it does not inspect images, video, audio or social context.
- The model is TF-IDF + Logistic Regression, not Transformer/RNN/CNN deep learning.
- Style and evidence cues are heuristics; source/date/URL detection does not verify the referenced material.
- Logistic Regression feature contributions explain the model score for this input, but do not explain whether the underlying claim is factually true.
- The model probability is not calibrated; the certainty band is a cautious display heuristic.
- The app does not verify facts, source credibility, dates or events.
- The model may learn stylistic shortcuts and may not generalize to current, multilingual or unseen news topics.

## 8. Future scope based on the review
1. Add image analysis and text–image consistency checks.
2. Explore video and audio features and cross-modal consistency.
3. Investigate social-context features with privacy safeguards.
4. Compare the baseline with Transformer, RNN/GRU and CNN architectures.
5. Evaluate on suitable public datasets such as Twitter, Weibo and FakeNewsNet, subject to dataset access and licensing.
6. Add explainable AI, multilingual/cross-lingual evaluation and real-time processing.

## 9. Conclusion
NOVA provides a working educational demonstration of supervised NLP text classification and an interface for inspecting its outputs. The research review shows that the wider field is multimodal and increasingly uses deep-learning architectures. NOVA is therefore best presented as a transparent text-only baseline and a foundation for future multimodal extensions, not as a complete multimodal fake-news detector.

## Reference
Nasser, M., Arshad, N. I., Ali, A., Alhussian, H., Saeed, F., Da’u, A., & Nafea, I. (2025). A systematic review of multimodal fake news detection on social media using deep learning models. *Results in Engineering, 26*, 104752. https://doi.org/10.1016/j.rineng.2025.104752
