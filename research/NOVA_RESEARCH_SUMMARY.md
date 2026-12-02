# NOVA – Research Experiment Summary

**Generated:** 02 December 2026, 08:18

## 1. Project Overview

NOVA is an AI-based misinformation detection research project that investigates the classification of news headlines as FAKE or REAL using traditional Machine Learning and Deep Learning.

## 2. Dataset Overview

| Dataset detail | Value |
|---|---:|
| Original records loaded | 23,193 |
| Conflicting headlines excluded | 369 |
| Final records | 21,585 |
| REAL headlines | 16,390 (75.93%) |
| FAKE headlines | 5,195 (24.07%) |
| GossipCop records | 20,609 |
| PolitiFact records | 976 |

**Dataset limitation:** The available dataset contains headlines and metadata, not complete news article text. Therefore, these experiments evaluate headline classification.

## 3. Experiment Results

### ML Baseline

```json
{
  "Logistic Regression": {
    "accuracy": 0.82302524901552,
    "precision_real": 0.9121311475409836,
    "recall_real": 0.8486882245271506,
    "macro_f1": 0.7739785619441615,
    "roc_auc": 0.868538675605034,
    "confusion_matrix": [
      [
        771,
        268
      ],
      [
        496,
        2782
      ]
    ]
  },
  "Linear SVM": {
    "accuracy": 0.8156126940004633,
    "precision_real": 0.8998067010309279,
    "recall_real": 0.8520439292251373,
    "macro_f1": 0.7609053103950776,
    "roc_auc": 0.8545433111694551,
    "confusion_matrix": [
      [
        728,
        311
      ],
      [
        485,
        2793
      ]
    ]
  }
}
```

### Cross-Source ML

```json
{
  "GossipCop_to_PolitiFact": {
    "Logistic Regression": {
      "accuracy": 0.6075819672131147,
      "precision_real": 0.6098191214470284,
      "recall_real": 0.8535262206148282,
      "macro_f1": 0.5492895252449133,
      "roc_auc": 0.5749276458945191,
      "confusion_matrix": [
        [
          121,
          302
        ],
        [
          81,
          472
        ]
      ]
    },
    "Linear SVM": {
      "accuracy": 0.5860655737704918,
      "precision_real": 0.6047819971870605,
      "recall_real": 0.7775768535262206,
      "macro_f1": 0.5465852222549308,
      "roc_auc": 0.5774498864991727,
      "confusion_matrix": [
        [
          142,
          281
        ],
        [
          123,
          430
        ]
      ]
    }
  },
  "PolitiFact_to_GossipCop": {
    "Logistic Regression": {
      "accuracy": 0.48308991217429276,
      "precision_real": 0.7568370986920333,
      "recall_real": 0.4822883121803372,
      "macro_f1": 0.4461859136705165,
      "roc_auc": 0.47903679093294366,
      "confusion_matrix": [
        [
          2318,
          2454
        ],
        [
          8199,
          7638
        ]
      ]
    },
    "Linear SVM": {
      "accuracy": 0.49352224756174484,
      "precision_real": 0.7559981033665244,
      "recall_real": 0.5033781650565132,
      "macro_f1": 0.4503962704948935,
      "roc_auc": 0.47600874552843214,
      "confusion_matrix": [
        [
          2199,
          2573
        ],
        [
          7865,
          7972
        ]
      ]
    }
  }
}
```

### Domain Shift

```json
{
  "GossipCop": {
    "accuracy": 0.828327388115522,
    "macro_f1": 0.7747006092407658,
    "roc_auc": 0.8748961144366951
  },
  "PolitiFact": {
    "accuracy": 0.8217634746206175,
    "macro_f1": 0.8170511006828416,
    "roc_auc": 0.9014109479991834
  }
}
```

### Source Identification

```json
{
  "accuracy": 0.9675700718091267,
  "balanced_accuracy": 0.899962676818572,
  "macro_f1": 0.8399190139278245,
  "confusion_matrix": [
    [
      4016,
      106
    ],
    [
      34,
      161
    ]
  ]
}
```

### Label-Source Bias

```json
{
  "chi_square": 206.65686362681956,
  "p_value": 7.366661183959534e-47,
  "degrees_of_freedom": 1,
  "cramers_v": 0.09784730996790614,
  "source_only_accuracy": 0.7593236043548761
}
```

### DistilBERT

```json
{
  "model": "DistilBERT",
  "base_model": "distilbert/distilbert-base-uncased",
  "device": "mps",
  "epochs": 2,
  "batch_size": 8,
  "max_length": 128,
  "learning_rate": 2e-05,
  "test_records": 4317,
  "metrics": {
    "loss": 0.5046707015036157,
    "accuracy": 0.8526754690757471,
    "precision": 0.9141065830721004,
    "recall": 0.8895668090298963,
    "macro_f1": 0.8040204749741751,
    "roc_auc": 0.891133088381669
  },
  "classification_report": {
    "FAKE": {
      "precision": 0.678793256433008,
      "recall": 0.7362848893166506,
      "f1-score": 0.7063711911357341,
      "support": 1039.0
    },
    "REAL": {
      "precision": 0.9141065830721004,
      "recall": 0.8895668090298963,
      "f1-score": 0.9016697588126159,
      "support": 3278.0
    },
    "accuracy": 0.8526754690757471,
    "macro avg": {
      "precision": 0.7964499197525542,
      "recall": 0.8129258491732734,
      "f1-score": 0.8040204749741751,
      "support": 4317.0
    },
    "weighted avg": {
      "precision": 0.8574722197693398,
      "recall": 0.8526754690757471,
      "f1-score": 0.8546660034694887,
      "support": 4317.0
    }
  },
  "confusion_matrix": [
    [
      765,
      274
    ],
    [
      362,
      2916
    ]
  ]
}
```

### Strict Cross-Source DistilBERT

```json
{
  "GossipCop_to_PolitiFact": {
    "train_source": "GossipCop",
    "test_source": "PolitiFact",
    "training_records": 18548,
    "validation_records": 2061,
    "testing_records": 976,
    "accuracy": 0.5963114754098361,
    "precision": 0.5982694684796045,
    "recall": 0.8752260397830018,
    "macro_f1": 0.5214614599666492,
    "roc_auc": 0.4685468046631526,
    "classification_report": {
      "FAKE": {
        "precision": 0.5868263473053892,
        "recall": 0.23167848699763594,
        "f1-score": 0.33220338983050846,
        "support": 423.0
      },
      "REAL": {
        "precision": 0.5982694684796045,
        "recall": 0.8752260397830018,
        "f1-score": 0.71071953010279,
        "support": 553.0
      },
      "accuracy": 0.5963114754098361,
      "macro avg": {
        "precision": 0.5925479078924969,
        "recall": 0.5534522633903189,
        "f1-score": 0.5214614599666492,
        "support": 976.0
      },
      "weighted avg": {
        "precision": 0.5933100010034845,
        "recall": 0.5963114754098361,
        "f1-score": 0.5466700143905204,
        "support": 976.0
      }
    },
    "confusion_matrix": [
      [
        98,
        325
      ],
      [
        69,
        484
      ]
    ]
  },
  "PolitiFact_to_GossipCop": {
    "train_source": "PolitiFact",
    "test_source": "GossipCop",
    "training_records": 878,
    "validation_records": 98,
    "testing_records": 20609,
    "accuracy": 0.35353486340919016,
    "precision": 0.8023088023088023,
    "recall": 0.210645955673423,
    "macro_f1": 0.3529605437687934,
    "roc_auc": 0.5652425874006359,
    "classification_report": {
      "FAKE": {
        "precision": 0.24010698437784936,
        "recall": 0.827745180217938,
        "f1-score": 0.3722376666823729,
        "support": 4772.0
      },
      "REAL": {
        "precision": 0.8023088023088023,
        "recall": 0.210645955673423,
        "f1-score": 0.3336834208552138,
        "support": 15837.0
      },
      "accuracy": 0.35353486340919016,
      "macro avg": {
        "precision": 0.5212078933433258,
        "recall": 0.5191955679456804,
        "f1-score": 0.3529605437687934,
        "support": 20609.0
      },
      "weighted avg": {
        "precision": 0.6721313519149691,
        "recall": 0.35353486340919016,
        "f1-score": 0.3426106303795577,
        "support": 20609.0
      }
    },
    "confusion_matrix": [
      [
        3950,
        822
      ],
      [
        12501,
        3336
      ]
    ]
  }
}
```

## 4. Explainability and Error Analysis

### Source-wise Model Performance

| source | total_records | correct_predictions | accuracy | error_count |
| --- | --- | --- | --- | --- |
| GossipCop | 4132 | 3535 | 0.8555179090029041 | 597 |
| PolitiFact | 185 | 146 | 0.7891891891891892 | 39 |

### Error Pattern Summary

| measurement | value |
| --- | --- |
| Total predictions | 4317.0 |
| Total errors | 636.0 |
| FAKE predicted as REAL | 274.0 |
| REAL predicted as FAKE | 362.0 |
| Average words in correct headlines | 11.426786199402336 |
| Average words in incorrect headlines | 10.9937106918239 |

### Errors by Source

| source | actual | predicted | count |
| --- | --- | --- | --- |
| GossipCop | FAKE | REAL | 253 |
| GossipCop | REAL | FAKE | 344 |
| PolitiFact | FAKE | REAL | 21 |
| PolitiFact | REAL | FAKE | 18 |


## 5. Topic-Based Performance Analysis

### Performance by News Topic

| topic | total_headlines | correct_predictions | incorrect_predictions | accuracy | error_rate | actual_fake | actual_real | fake_predicted_as_real | real_predicted_as_fake |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Other / General News | 3167 | 2743 | 424 | 0.8661 | 0.1339 | 711 | 2456 | 201 | 223 |
| Celebrity & Entertainment | 888 | 715 | 173 | 0.8052 | 0.1948 | 245 | 643 | 55 | 118 |
| Politics & Government | 108 | 87 | 21 | 0.8056 | 0.1944 | 52 | 56 | 7 | 14 |
| Health & Medicine | 79 | 72 | 7 | 0.9114 | 0.0886 | 15 | 64 | 5 | 2 |
| Crime & Public Safety | 75 | 64 | 11 | 0.8533 | 0.1467 | 16 | 59 | 6 | 5 |

### Source Distribution by Topic

| topic | GossipCop | PolitiFact |
| --- | --- | --- |
| Celebrity & Entertainment | 888 | 0 |
| Crime & Public Safety | 64 | 11 |
| Health & Medicine | 71 | 8 |
| Other / General News | 3053 | 114 |
| Politics & Government | 56 | 52 |

**Methodology note:** Topics were assigned using predefined keyword rules. These are exploratory topic labels, not labels generated by a trained topic-classification model.

## 6. Research Visualizations

### Model Performance Comparison

![Model Performance Comparison](figures/01_model_comparison.png)

### Strict Cross-Source Evaluation

![Strict Cross-Source Results](figures/02_strict_cross_source.png)

### DistilBERT Confusion Matrix

![Confusion Matrix](figures/03_confusion_matrix.png)

### Topic-Based Accuracy

![Topic Accuracy](figures/04_topic_accuracy.png)

### Prediction Error Distribution

![Error Distribution](figures/05_error_distribution.png)

**Interpretation note:** The model comparison is descriptive because the models used different training-set sizes. Topic categories were assigned using predefined keyword rules.

## 7. Key Research Findings

1. The traditional ML baseline achieved useful results on the mixed-source random test split.
2. DistilBERT achieved an accuracy of 85.27%, macro F1 of 80.40%, and ROC-AUC of 89.11% on its reported test split.
3. Within-source evaluation was substantially stronger than strict cross-source evaluation.
4. Strict cross-source DistilBERT experiments showed weak transfer between GossipCop and PolitiFact.
5. Source identification was highly accurate, suggesting that the two datasets have distinguishable writing or distribution characteristics.
6. The source-label association was statistically significant, but Cramér's V was 0.0978, indicating a relatively weak association.

## 8. Research Limitations

- The dataset contains headlines rather than full articles.
- The two sources have substantially different dataset sizes.
- The label distribution is imbalanced.
- Cross-source generalisation remains a major challenge.
- A headline classifier cannot independently establish whether a news claim is factually true.

## 9. Conclusion

The experiments show that DistilBERT performs better than the reported traditional ML baselines on the mixed-source test evaluation. However, strict cross-source experiments reveal that performance does not reliably transfer to an unseen news source. Improving generalisation, reducing source bias, and incorporating article-level evidence are important directions for future NOVA research.
