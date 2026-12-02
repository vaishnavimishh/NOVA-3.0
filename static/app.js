
const $ = (id) => document.getElementById(id);

const samples = {
    real: "The city council approved a public transport improvement plan after a scheduled meeting on Tuesday. The proposal includes new bus routes, updated service timings and a public consultation period. Officials said the final budget will be published after the review.",
    fake: "SHOCKING SECRET DISCOVERY! Scientists confirm one miracle drink cures EVERY disease overnight. This guaranteed treatment has been hidden from everyone. SHARE THIS URGENT message with all your friends before it is deleted forever!!!"
};

const input = $("newsInput");

input.addEventListener("input", () => {
    $("charCount").textContent = `${input.value.length.toLocaleString()} characters`;
});

// SAMPLE HEADLINES
document.querySelectorAll(".sample-chip").forEach(btn => {
    btn.addEventListener("click", () => {
        input.value = samples[btn.dataset.sample];
        input.dispatchEvent(new Event("input"));
    });
});

// NAVIGATION
document.querySelectorAll(".nav-link").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".nav-link").forEach(n => n.classList.remove("active"));
        btn.classList.add("active");

        document.querySelectorAll(".view").forEach(v => v.classList.remove("active-view"));

        const name = btn.dataset.view;
        $(`${name}View`).classList.add("active-view");
        $("crumb").textContent = btn.textContent.trim();

        if (name === "insights") loadMetrics();

        $("sidebar").classList.remove("open");
    });
});

$("mobileMenu").addEventListener("click", () => {
    $("sidebar").classList.toggle("open");
});

$("themeToggle").addEventListener("click", () => {
    document.body.classList.toggle("dark");
});

function percent(n) {
    return `${(n * 100).toFixed(1)}%`;
}

// EXISTING WEBSITE ANALYSIS DISPLAY
function renderResult(d) {
    $("emptyState").classList.add("hidden");
    $("resultsPanel").classList.remove("hidden");
    $("resultHint").textContent = "Latest analysis";

    const fake = d.prediction === "FAKE";
    const uncertain = d.certainty === "Low";

    $("predictionCard").style.borderColor = uncertain
        ? "#b69b5d"
        : (fake ? "#9a6658" : "#789574");

    $("predictionLabel").textContent = uncertain
        ? "Inconclusive model preference"
        : (fake ? "Potentially misleading language pattern" : "Resembles REAL training examples");

    $("predictionTitle").textContent = uncertain
        ? "Review with additional sources"
        : (fake ? "Review this claim carefully" : "No strong misleading pattern detected");

    $("predictionCopy").textContent = uncertain
        ? "The model does not show a clear preference. Do not rely on this label."
        : (fake
            ? "The model found language patterns associated with its FAKE examples."
            : "The model found language patterns associated with its REAL examples.");

    $("confidenceValue").textContent = percent(d.confidence);

    const ringColor = uncertain
        ? "#b69b5d"
        : (fake ? "#b87562" : "#7f9f7b");

    $("confidenceRing").style.background =
        `conic-gradient(${ringColor} ${d.confidence * 360}deg,#35402f 0deg)`;

    $("realBar").style.width = percent(d.probabilities.REAL);
    $("fakeBar").style.width = percent(d.probabilities.FAKE);

    $("realPct").textContent = percent(d.probabilities.REAL);
    $("fakePct").textContent = percent(d.probabilities.FAKE);

    $("wordCount").textContent = d.word_count;
    $("sentenceCount").textContent = d.sentence_count;
    $("readingTime").textContent = d.reading_time;
    $("vocabDiversity").textContent = percent(d.vocabulary_diversity);

    $("certaintyLabel").textContent =
        `${d.certainty} · ${d.confidence >= 0.75 ? "model preference" : "review recommended"}`;

    $("certaintyNote").textContent = d.certainty_note;

    const signals = $("signalsList");
    signals.innerHTML = "";

    if (!d.signals.length) {
        signals.innerHTML =
            '<div class="signal-row"><span class="signal-term">No influential vocabulary matches</span><span class="signal-badge">Neutral</span></div>';
    }

    d.signals.forEach(s => {
        const row = document.createElement("div");
        row.className = "signal-row";

        const term = document.createElement("span");
        term.className = "signal-term";
        term.textContent = s.term;

        const badge = document.createElement("span");
        badge.className = "signal-badge " + (s.class === "FAKE" ? "fake" : "");
        badge.textContent = `${s.class} · ${s.impact.toFixed(3)}`;

        row.append(term, badge);
        signals.append(row);
    });

    const flags = $("flagsList");
    flags.innerHTML = "";

    d.flags.forEach(f => {
        const row = document.createElement("div");
        row.className = "flag-row";

        const dot = document.createElement("i");
        dot.className = "flag-dot";
        dot.style.background = f.level === "medium" ? "#b69b5d" : "#7f9f7b";

        const text = document.createElement("div");

        const b = document.createElement("b");
        b.textContent = f.title;

        const small = document.createElement("small");
        small.textContent = f.detail;

        text.append(b, small);
        row.append(dot, text);
        flags.append(row);
    });

    const checks = $("checksList");
    checks.innerHTML = "";

    d.checks.forEach(c => {
        const row = document.createElement("div");
        row.className = "check-row";

        const head = document.createElement("div");
        head.className = "check-head";

        const label = document.createElement("b");
        label.textContent = c.label;

        const status = document.createElement("span");
        status.className = "check-status " +
            (c.status === "Found" || c.status.includes("found") ? "found" : "missing");
        status.textContent = c.status;

        head.append(label, status);

        const detail = document.createElement("small");
        detail.textContent = c.detail;

        row.append(head, detail);
        checks.append(row);
    });

    $("disclaimer").querySelector("p").textContent = d.disclaimer;
}

// NOVA 3.0: ML AND DEEP LEARNING MODEL COMPARISON
function renderModelComparison(data) {
    const ml = data.models.logistic_regression;
    const bert = data.models.distilbert;

    function updateModelCard(prefix, model) {
        const prediction = $(`${prefix}Prediction`);
        const label = model.prediction;

        prediction.textContent = `Prediction: ${label}`;
        prediction.className = `model-prediction prediction-${label.toLowerCase()}`;

        const scores = [
            { label: "FAKE", value: model.scores.FAKE, id: `${prefix}FakeScore` },
            { label: "REAL", value: model.scores.REAL, id: `${prefix}RealScore` }
        ];

        scores.forEach(score => {
            const valueElement = $(score.id);
            valueElement.textContent = percent(score.value);

            const row = valueElement.closest(".model-score");

            if (!row) return;

            row.classList.remove("score-fake", "score-real");
            row.classList.add(
                score.label === "FAKE" ? "score-fake" : "score-real"
            );

            let track = row.querySelector(".model-score-track");

            if (!track) {
                track = document.createElement("div");
                track.className = "model-score-track";

                const fill = document.createElement("span");
                fill.className = "model-score-fill";

                track.append(fill);
                row.append(track);
            }

            const fill = track.querySelector(".model-score-fill");

            fill.style.width =
                `${Math.max(0, Math.min(100, score.value * 100))}%`;
        });
    }

    updateModelCard("lr", ml);
    updateModelCard("bert", bert);

    const agreement = $("modelAgreement");

    agreement.classList.remove(
        "agreement-match",
        "agreement-conflict"
    );

    if (data.models_agree) {
        agreement.classList.add("agreement-match");

        agreement.textContent =
            `Both models agree: ${ml.prediction}. This is a model output, not verification.`;
    } else {
        agreement.classList.add("agreement-conflict");

        agreement.textContent =
            `Models disagree: Logistic Regression predicts ${ml.prediction}, while DistilBERT predicts ${bert.prediction}. Review additional evidence.`;
    }
}

// ANALYZE STORY: EXISTING ANALYSIS + NOVA 3.0 MODELS
$("analyzeBtn").addEventListener("click", async () => {
    const text = input.value.trim();
    $("errorMsg").textContent = "";

    if (text.length < 15) {
        $("errorMsg").textContent =
            "Please enter at least 15 characters to analyze.";
        return;
    }

    const btn = $("analyzeBtn");
    btn.disabled = true;
    btn.innerHTML = 'Analyzing <span>✳</span>';

    try {
        const res = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.error || "Analysis failed.");
        }

        renderResult(data);

        $("modelAgreement").textContent =
            "Running Machine Learning and Deep Learning models…";

        try {
            const novaRes = await fetch("/api/nova-predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text })
            });

            const novaData = await novaRes.json();

            if (!novaRes.ok) {
                throw new Error(novaData.error || "Model comparison failed.");
            }

            renderModelComparison(novaData);

        } catch (modelError) {
            $("modelAgreement").textContent =
                `Model comparison unavailable: ${modelError.message}`;
        }

        document.querySelector(".section-title")
            .scrollIntoView({ behavior: "smooth", block: "start" });

    } catch (e) {
        $("errorMsg").textContent = e.message;

    } finally {
        btn.disabled = false;
        btn.innerHTML = 'Analyze story <span>↗</span>';
    }
});

// INSIGHTS AND METRICS
let chart;

async function loadMetrics() {
    try {
        const r = await fetch("/api/metrics");
        const m = await r.json();

        if (!r.ok) throw new Error(m.error);

        const cards = [
            ["ACCURACY", m.accuracy, "Overall"],
            ["PRECISION", m.precision, "FAKE class"],
            ["RECALL", m.recall, "FAKE class"],
            ["F1 SCORE", m.f1, "FAKE class"]
        ];

        $("metricCards").innerHTML = cards.map(c =>
            `<div class="metric-tile"><span>${c[0]}</span><b>${percent(c[1])}</b><small>${c[2]}</small></div>`
        ).join("");

        const labels = ["FAKE", "REAL"];
        const matrix = [[0, 0], [0, 0]];

        m.y_true.forEach((y, i) => {
            const yi = labels.indexOf(y);
            const pi = labels.indexOf(m.y_pred[i]);

            if (yi >= 0 && pi >= 0) {
                matrix[yi][pi]++;
            }
        });

        const ctx = $("matrixChart").getContext("2d");

        if (chart) chart.destroy();

        chart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: ["Actual FAKE", "Actual REAL"],
                datasets: [
                    {
                        label: "Predicted FAKE",
                        data: [matrix[0][0], matrix[1][0]],
                        backgroundColor: "#8aa989",
                        borderRadius: 5
                    },
                    {
                        label: "Predicted REAL",
                        data: [matrix[0][1], matrix[1][1]],
                        backgroundColor: "#d2dfcb",
                        borderRadius: 5
                    }
                ]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: {
                        labels: {
                            font: { family: "DM Sans", size: 10 },
                            boxWidth: 10
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { font: { family: "DM Sans", size: 10 } }
                    },
                    y: {
                        beginAtZero: true,
                        ticks: {
                            precision: 0,
                            font: { family: "DM Sans", size: 10 }
                        },
                        grid: { color: "#edf0eb" }
                    }
                }
            }
        });

    } catch (e) {
        $("metricCards").innerHTML = `<p>${e.message}</p>`;
    }
}

// LIVE EVIDENCE SEARCH HELPERS
function safeLink(url) {
    try {
        const u = new URL(url);

        return (u.protocol === "https:" || u.protocol === "http:")
            ? u.href
            : null;

    } catch (_) {
        return null;
    }
}

function appendEvidenceItem(container, title, meta, url, extra) {
    const card = document.createElement("article");
    card.className = "evidence-item";

    const h = document.createElement("b");
    h.textContent = title || "Untitled source";
    card.append(h);

    const m = document.createElement("small");
    m.textContent = meta || "Source metadata unavailable";
    card.append(m);

    if (extra) {
        const e = document.createElement("p");
        e.textContent = extra;
        card.append(e);
    }

    const href = safeLink(url);

    if (href) {
        const a = document.createElement("a");
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = "Open original source ↗";
        card.append(a);
    }

    container.append(card);
}

// INVESTIGATE STORY: LIVE EVIDENCE
$("investigateBtn").addEventListener("click", async () => {
    const text = input.value.trim();
    const status = $("evidenceStatus");
    const results = $("evidenceResults");

    $("emptyState").classList.add("hidden");
    $("resultsPanel").classList.remove("hidden");
    $("resultHint").textContent = "Live evidence search";

    if (text.length < 20) {
        $("errorMsg").textContent =
            "Enter at least 20 characters before searching live evidence.";
        return;
    }

    $("errorMsg").textContent = "";
    results.replaceChildren();

    status.textContent =
        "Searching current news coverage and published fact-check records…";

    const btn = $("investigateBtn");
    btn.disabled = true;
    btn.textContent = "Searching…";

    try {
        const res = await fetch("/api/investigate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.error || "Evidence search failed.");
        }

        const summary = document.createElement("p");
        summary.className = "evidence-verdict";
        summary.textContent = data.assessment || "UNVERIFIED";
        results.append(summary);

        const news = data.news_search || {};

        const newsHead = document.createElement("h4");
        newsHead.textContent =
            `Related news coverage (${news.article_count || 0})`;
        results.append(newsHead);

        (news.articles || []).forEach(a => {
            appendEvidenceItem(
                results,
                a.title,
                `${a.domain || "Unknown domain"} · ${a.published_at || "Date not supplied"} · ${a.language || "Language unknown"}`,
                a.url
            );
        });

        if (news.error) {
            const e = document.createElement("p");
            e.textContent = news.error;
            results.append(e);
        }

        const fc = data.published_fact_checks || {};

        const fcHead = document.createElement("h4");
        fcHead.textContent =
            `Published fact-check matches (${fc.claim_count || 0})`;
        results.append(fcHead);

        (fc.claims || []).forEach(c => {
            (c.reviews || []).forEach(r => {
                appendEvidenceItem(
                    results,
                    r.title,
                    `${r.publisher} · ${r.review_date || "Date not supplied"} · Rating: ${r.rating}`,
                    r.url,
                    `Matched claim: ${c.text || "Not supplied"}`
                );
            });
        });

        if (!fc.available && !fc.error) {
            const e = document.createElement("p");
            e.textContent =
                fc.reason || "Published fact-check lookup is not configured.";
            results.append(e);
        }

        (data.limitations || []).forEach(t => {
            const e = document.createElement("p");
            e.className = "evidence-limit";
            e.textContent = "• " + t;
            results.append(e);
        });

        status.textContent =
            `Search completed · Query: ${data.search_query || "—"} · News source: ${news.provider || "GDELT"}`;

    } catch (e) {
        status.textContent = e.message;

    } finally {
        btn.disabled = false;
        btn.innerHTML = 'Search live evidence <span>⌕</span>';
    }
});

// NOVA 3.0: SCREENSHOT UPLOAD AND BROWSER-BASED OCR
(() => {
    const fileInput = $("screenshotInput");
    const dropzone = $("uploadDropzone");
    const browseButton = $("browseScreenshot");
    const previewPanel = $("uploadPreview");
    const previewImage = $("screenshotPreview");
    const fileName = $("screenshotName");
    const fileSize = $("screenshotSize");
    const ocrStatus = $("ocrStatus");
    const progressPanel = $("ocrProgress");
    const progressFill = $("ocrProgressFill");
    const progressText = $("ocrProgressText");
    const uploadError = $("uploadError");
    const removeButton = $("removeScreenshot");

    if (!fileInput || !dropzone) return;

    const MAX_FILE_SIZE = 5 * 1024 * 1024;
    const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/webp"];

    let previewUrl = null;
    let processing = false;

    function showUploadError(message) {
        if (uploadError) {
            uploadError.textContent = message;
        }
    }

    function setProgress(value, message) {
        const safeValue = Math.max(0, Math.min(100, value));

        if (progressFill) {
            progressFill.style.width = `${safeValue}%`;
        }

        if (progressText) {
            progressText.textContent = message;
        }
    }

    function clearPreviewUrl() {
        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }
    }

    function resetUpload() {
        if (processing) return;

        fileInput.value = "";
        clearPreviewUrl();

        if (previewImage) previewImage.removeAttribute("src");
        if (previewPanel) previewPanel.classList.add("hidden");
        if (progressPanel) progressPanel.classList.add("hidden");
        if (dropzone) dropzone.classList.remove("hidden", "drag-active");
        if (ocrStatus) ocrStatus.textContent = "Waiting for OCR";
        if (progressFill) progressFill.style.width = "0%";

        showUploadError("");
    }

    function formatFileSize(bytes) {
        return bytes < 1024 * 1024
            ? `${(bytes / 1024).toFixed(0)} KB`
            : `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    async function handleScreenshot(file) {
        showUploadError("");

        if (!file) return;

        if (!ALLOWED_TYPES.includes(file.type)) {
            showUploadError("Please choose a PNG, JPG, JPEG or WEBP image.");
            fileInput.value = "";
            return;
        }

        if (file.size > MAX_FILE_SIZE) {
            showUploadError("This image is larger than 5 MB. Please choose a smaller screenshot.");
            fileInput.value = "";
            return;
        }

        clearPreviewUrl();
        previewUrl = URL.createObjectURL(file);

        if (previewImage) previewImage.src = previewUrl;
        if (fileName) fileName.textContent = file.name;
        if (fileSize) fileSize.textContent = formatFileSize(file.size);
        if (previewPanel) previewPanel.classList.remove("hidden");
        if (dropzone) dropzone.classList.add("hidden");
        if (progressPanel) progressPanel.classList.remove("hidden");
        if (ocrStatus) ocrStatus.textContent = "Preparing text extraction…";

        if (!window.Tesseract || typeof window.Tesseract.recognize !== "function") {
            if (ocrStatus) ocrStatus.textContent = "OCR unavailable";

            showUploadError(
                "The OCR engine could not load. Check your internet connection and refresh the page."
            );

            return;
        }

        processing = true;

        if (removeButton) removeButton.disabled = true;
        if (browseButton) browseButton.disabled = true;

        setProgress(2, "Starting OCR…");

        try {
            const result = await window.Tesseract.recognize(file, "eng", {
                logger: (message) => {
                    if (message.status === "recognizing text") {
                        const progress = (message.progress || 0) * 100;

                        setProgress(
                            progress,
                            `Extracting text… ${Math.round(progress)}%`
                        );
                    } else if (message.status) {
                        setProgress(5, `${message.status}…`);
                    }
                }
            });

            const extractedText = (result && result.data && result.data.text
                ? result.data.text
                : "").trim();

            if (extractedText.length < 15) {
                if (ocrStatus) ocrStatus.textContent = "No readable text found";

                setProgress(
                    100,
                    "OCR finished, but there was not enough readable text."
                );

                showUploadError(
                    "NOVA couldn't extract enough readable text. Try a clearer screenshot with larger, sharper text."
                );

                return;
            }

            const MAX_TEXT_LENGTH = 12000;
            const wasTruncated = extractedText.length > MAX_TEXT_LENGTH;

            input.value = extractedText.slice(0, MAX_TEXT_LENGTH);
            input.dispatchEvent(new Event("input", { bubbles: true }));

            if (ocrStatus) {
                ocrStatus.textContent = "Text extracted successfully";
            }

            setProgress(
                100,
                "Text extracted. Review or edit it below, then click Analyze story."
            );

            if (wasTruncated) {
                showUploadError(
                    "The extracted text was longer than 12,000 characters, so it was shortened to fit the analysis limit."
                );
            }

            input.scrollIntoView({
                behavior: "smooth",
                block: "center"
            });

            input.focus({ preventScroll: true });

        } catch (error) {
            console.error("NOVA screenshot OCR error:", error);

            if (ocrStatus) {
                ocrStatus.textContent = "Text extraction failed";
            }

            showUploadError(
                "Text extraction failed. Try another image or refresh the page and try again."
            );

            setProgress(0, "OCR could not complete.");

        } finally {
            processing = false;

            if (removeButton) removeButton.disabled = false;
            if (browseButton) browseButton.disabled = false;
        }
    }

    if (browseButton) {
        browseButton.addEventListener("click", (event) => {
            event.stopPropagation();
            fileInput.click();
        });
    }

    dropzone.addEventListener("click", (event) => {
        if (event.target.closest("button")) return;
        fileInput.click();
    });

    dropzone.addEventListener("keydown", (event) => {
        if (event.target !== dropzone) return;

        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            fileInput.click();
        }
    });

    fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        handleScreenshot(file);
    });

    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            event.stopPropagation();
            dropzone.classList.add("drag-active");
        });
    });

    ["dragleave", "dragend"].forEach(eventName => {
        dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            event.stopPropagation();

            if (!dropzone.contains(event.relatedTarget)) {
                dropzone.classList.remove("drag-active");
            }
        });
    });

    dropzone.addEventListener("drop", (event) => {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.remove("drag-active");

        const file = event.dataTransfer && event.dataTransfer.files
            ? event.dataTransfer.files[0]
            : null;

        if (file) {
            handleScreenshot(file);
        }
    });

    if (removeButton) {
        removeButton.addEventListener("click", resetUpload);
    }
})();
