
import json
import csv
from pathlib import Path
from datetime import datetime

# NOVA research result files
RESULT_FILES = {
    "ML Baseline": "models/phase1_baseline/metrics.json",
    "Cross-Source ML": "models/cross_source/cross_source_metrics.json",
    "Domain Shift": "models/domain_shift/investigation.json",
    "Source Identification": "models/source_bias/source_identification.json",
    "Label-Source Bias": "models/source_bias/label_source_bias.json",
    "DistilBERT": "models/distilbert/metrics.json",
    "Strict Cross-Source DistilBERT": (
        "models/distilbert_strict_cross_source/strict_cross_source_results.json"
    ),
}

OUTPUT_DIR = Path("research")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_results():
    """Load all available experiment results."""
    results = {}

    for name, filename in RESULT_FILES.items():
        path = Path(filename)

        if path.exists():
            with open(path, "r", encoding="utf-8") as file:
                results[name] = json.load(file)
            print(f"[OK] Loaded {name}")
        else:
            print(f"[WARNING] Missing file: {filename}")

    return results


def flatten_metrics(data, prefix=""):
    """Extract numeric values from nested experiment results."""
    rows = []

    if isinstance(data, dict):
        for key, value in data.items():
            new_prefix = f"{prefix}.{key}" if prefix else key
            rows.extend(flatten_metrics(value, new_prefix))

    elif isinstance(data, list):
        for index, value in enumerate(data):
            new_prefix = f"{prefix}[{index}]"
            rows.extend(flatten_metrics(value, new_prefix))

    elif isinstance(data, (int, float)) and not isinstance(data, bool):
        rows.append({
            "metric": prefix,
            "value": data
        })

    return rows


def csv_to_markdown(file_path, title, max_rows=30):
    """Convert a CSV file into a Markdown table."""
    path = Path(file_path)

    if not path.exists():
        return f"### {title}\n\n_Data file not found: {file_path}_\n"

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        columns = reader.fieldnames

    if not rows or not columns:
        return f"### {title}\n\n_No data available._\n"

    output = [f"### {title}", ""]
    output.append("| " + " | ".join(columns) + " |")
    output.append("| " + " | ".join(["---"] * len(columns)) + " |")

    for row in rows[:max_rows]:
        values = [str(row.get(column, "")) for column in columns]
        output.append("| " + " | ".join(values) + " |")

    output.append("")
    return "\n".join(output)


def generate_markdown(results):
    """Create the complete NOVA research report."""
    report = []

    report.append("# NOVA – Research Experiment Summary")
    report.append("")
    report.append(
        f"**Generated:** {datetime.now().strftime('%d %B %Y, %H:%M')}"
    )
    report.append("")

    # 1. Project Overview
    report.append("## 1. Project Overview")
    report.append("")
    report.append(
        "NOVA is an AI-based misinformation detection research project "
        "that investigates the classification of news headlines as FAKE "
        "or REAL using traditional Machine Learning and Deep Learning."
    )
    report.append("")

    # 2. Dataset Overview
    report.append("## 2. Dataset Overview")
    report.append("")
    report.append("| Dataset detail | Value |")
    report.append("|---|---:|")
    report.append("| Original records loaded | 23,193 |")
    report.append("| Conflicting headlines excluded | 369 |")
    report.append("| Final records | 21,585 |")
    report.append("| REAL headlines | 16,390 (75.93%) |")
    report.append("| FAKE headlines | 5,195 (24.07%) |")
    report.append("| GossipCop records | 20,609 |")
    report.append("| PolitiFact records | 976 |")
    report.append("")
    report.append(
        "**Dataset limitation:** The available dataset contains headlines "
        "and metadata, not complete news article text. Therefore, these "
        "experiments evaluate headline classification."
    )
    report.append("")

    # 3. Experiment Results
    report.append("## 3. Experiment Results")
    report.append("")

    for name, data in results.items():
        report.append(f"### {name}")
        report.append("")
        report.append("```json")
        report.append(json.dumps(data, indent=2, ensure_ascii=False))
        report.append("```")
        report.append("")

    # 4. Explainability and Error Analysis
    report.append("## 4. Explainability and Error Analysis")
    report.append("")

    report.append(csv_to_markdown(
        "research/explainability/source_error_analysis.csv",
        "Source-wise Model Performance"
    ))

    report.append(csv_to_markdown(
        "research/error_analysis/error_analysis_summary.csv",
        "Error Pattern Summary"
    ))

    report.append(csv_to_markdown(
        "research/error_analysis/source_error_patterns.csv",
        "Errors by Source"
    ))

    report.append("")

    # 5. Topic-Based Performance Analysis
    report.append("## 5. Topic-Based Performance Analysis")
    report.append("")

    report.append(csv_to_markdown(
        "research/topic_analysis/topic_performance.csv",
        "Performance by News Topic"
    ))

    report.append(csv_to_markdown(
        "research/topic_analysis/topic_source_distribution.csv",
        "Source Distribution by Topic"
    ))

    report.append(
        "**Methodology note:** Topics were assigned using predefined "
        "keyword rules. These are exploratory topic labels, not labels "
        "generated by a trained topic-classification model."
    )
    report.append("")


    # 6. Research Visualizations
    report.append("## 6. Research Visualizations")
    report.append("")

    report.append("### Model Performance Comparison")
    report.append("")
    report.append("![Model Performance Comparison](figures/01_model_comparison.png)")
    report.append("")

    report.append("### Strict Cross-Source Evaluation")
    report.append("")
    report.append("![Strict Cross-Source Results](figures/02_strict_cross_source.png)")
    report.append("")

    report.append("### DistilBERT Confusion Matrix")
    report.append("")
    report.append("![Confusion Matrix](figures/03_confusion_matrix.png)")
    report.append("")

    report.append("### Topic-Based Accuracy")
    report.append("")
    report.append("![Topic Accuracy](figures/04_topic_accuracy.png)")
    report.append("")

    report.append("### Prediction Error Distribution")
    report.append("")
    report.append("![Error Distribution](figures/05_error_distribution.png)")
    report.append("")

    report.append(
        "**Interpretation note:** The model comparison is descriptive "
        "because the models used different training-set sizes. Topic "
        "categories were assigned using predefined keyword rules."
    )
    report.append("")

    # 7. Key Research Findings
    report.append("## 7. Key Research Findings")
    report.append("")
    report.append(
        "1. The traditional ML baseline achieved useful results on "
        "the mixed-source random test split."
    )
    report.append(
        "2. DistilBERT achieved an accuracy of 85.27%, macro F1 of "
        "80.40%, and ROC-AUC of 89.11% on its reported test split."
    )
    report.append(
        "3. Within-source evaluation was substantially stronger than "
        "strict cross-source evaluation."
    )
    report.append(
        "4. Strict cross-source DistilBERT experiments showed weak "
        "transfer between GossipCop and PolitiFact."
    )
    report.append(
        "5. Source identification was highly accurate, suggesting "
        "that the two datasets have distinguishable writing or "
        "distribution characteristics."
    )
    report.append(
        "6. The source-label association was statistically significant, "
        "but Cramér's V was 0.0978, indicating a relatively weak "
        "association."
    )
    report.append("")

    # 8. Research Limitations
    report.append("## 8. Research Limitations")
    report.append("")
    report.append("- The dataset contains headlines rather than full articles.")
    report.append("- The two sources have substantially different dataset sizes.")
    report.append("- The label distribution is imbalanced.")
    report.append("- Cross-source generalisation remains a major challenge.")
    report.append(
        "- A headline classifier cannot independently establish whether "
        "a news claim is factually true."
    )
    report.append("")

    # 9. Conclusion
    report.append("## 9. Conclusion")
    report.append("")
    report.append(
        "The experiments show that DistilBERT performs better than the "
        "reported traditional ML baselines on the mixed-source test "
        "evaluation. However, strict cross-source experiments reveal "
        "that performance does not reliably transfer to an unseen "
        "news source. Improving generalisation, reducing source bias, "
        "and incorporating article-level evidence are important "
        "directions for future NOVA research."
    )
    report.append("")


    return "\n".join(report)


def save_metrics_csv(results):
    """Export all numeric experiment values to a CSV file."""
    output_file = OUTPUT_DIR / "experiment_metrics.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Experiment", "Metric", "Value"])

        for experiment, data in results.items():
            for row in flatten_metrics(data):
                writer.writerow([
                    experiment,
                    row["metric"],
                    row["value"]
                ])

    print(f"[OK] Metrics CSV saved: {output_file}")


def main():
    print("\nNOVA RESEARCH SUMMARY GENERATOR")
    print("=" * 50)

    results = load_results()

    if not results:
        print("No experiment results were found.")
        return

    markdown = generate_markdown(results)

    report_file = OUTPUT_DIR / "NOVA_RESEARCH_SUMMARY.md"
    report_file.write_text(markdown, encoding="utf-8")

    save_metrics_csv(results)

    print("\n" + "=" * 50)
    print("RESEARCH SUMMARY GENERATED SUCCESSFULLY")
    print(f"Experiments loaded: {len(results)}")
    print(f"Report: {report_file}")
    print(f"Metrics: {OUTPUT_DIR / 'experiment_metrics.csv'}")
    print("=" * 50)


if __name__ == "__main__":
    main()
