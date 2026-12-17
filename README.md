<div align="center">

# 🔍 LabelLens

### Automated Label Noise Detection and Data Cleaning

Identify suspicious labels, improve dataset quality and recover machine learning performance through Data-Centric AI.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

**88.07% Cleaned Model Accuracy | 5.53 Percentage Points Recovered | 10,000 Training Articles**

[Overview](#overview) • [Features](#features) • [Results](#experimental-results) • [Installation](#installation) • [Usage](#usage) • [Training Notebook](notebooks/LabelLens_Training.ipynb)

</div>

---

## Overview

LabelLens is an end-to-end machine learning project focused on detecting and correcting potentially incorrect labels in text classification datasets.

The project explores Data-Centric AI by investigating how improving training data quality affects model performance while keeping the underlying classification algorithm consistent.

It combines a machine learning experimentation pipeline with an interactive Streamlit web application.

Users can upload labeled datasets, identify suspicious labels, manually verify suggested corrections, analyze model performance and export cleaned datasets.

The project also includes a trained news classification model based on the AG News dataset.

---

## Application Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Dataset Dashboard

![Dashboard](screenshots/dashboard.png)

### Noise Detection

![Noise Detection](screenshots/detection.png)

### Human Label Review

![Label Review](screenshots/review.png)

### Performance Analytics

![Analytics](screenshots/analytics.png)

### News Classifier

![Classifier](screenshots/classifier.png)

## Problem Statement

Supervised machine learning models depend heavily on the quality of their training labels.

Incorrect labels can arise from human annotation mistakes, ambiguous examples, inconsistent labeling guidelines and automated labeling errors.

Consider the following dataset.

| News Article                     | Assigned Label | Expected Label |
| -------------------------------- | -------------- | -------------- |
| India wins the cricket World Cup | Business       | Sports         |
| Apple launches a new processor   | Sports         | Sci/Tech       |
| Stock markets reach record highs | Business       | Business       |
| Countries sign a peace agreement | Technology     | World          |

Training a model using incorrectly labeled examples can reduce its classification performance.

Manually verifying thousands of articles is time-consuming and expensive.

LabelLens addresses this problem by using machine learning to prioritize suspicious examples for automated cleaning and human verification.

---

## Project Objectives

- Investigate the impact of incorrect training labels.
- Develop a custom label-noise detection algorithm.
- Implement out-of-fold prediction probabilities.
- Compare custom detection against Cleanlab.
- Evaluate detection performance using precision, recall and F1 score.
- Compare different data cleaning strategies.
- Implement human-in-the-loop verification.
- Measure classification performance after cleaning.
- Develop an interactive web application.
- Support custom labeled CSV datasets.

---

## Features

### 🏠 Home

- Project introduction.
- Experimental performance highlights.
- Accuracy recovery statistics.
- Application workflow.

### 📊 Dataset Dashboard

- Total article count.
- Category distribution.
- Duplicate text detection.
- Flagged article statistics.
- Interactive visualizations.
- Dataset searching and filtering.

### 📁 Upload Dataset

- Custom CSV file upload.
- Text and label column selection.
- Missing-value validation.
- Category validation.
- Duplicate detection.
- Dataset preview.

### 🔍 Noise Detection

- Custom confidence-based detection.
- Cleanlab label-error detection.
- Adjustable confidence threshold.
- Configurable cross-validation folds.
- Suspicion score calculation.
- Confidence distribution visualization.

### ✅ Human Label Review

- Article-by-article verification.
- Suggested category predictions.
- Accept suggested labels.
- Keep assigned labels.
- Manually change labels.
- Skip ambiguous articles.
- Review history tracking.

### 📈 Analytics

- Model accuracy comparison.
- Precision, recall and F1 visualization.
- Accuracy improvement analysis.
- Detector performance comparison.
- Interactive Plotly charts.

### 📰 News Classifier

- Classification of unseen news articles.
- Prediction probabilities.
- Confidence visualization.
- Four supported news categories.

### 📥 Export Center

- Original dataset download.
- Automatically corrected datasets.
- Human-reviewed datasets.
- Suspicious article reports.
- Review history.
- Complete ZIP export.

---

## Experimental Results

The experiment used a stratified sample of 10,000 AG News training articles.

A total of 2,000 training labels were deliberately corrupted to simulate a noisy dataset.

Every classification model was evaluated using the same 7,600 untouched test articles.

### Classification Performance

| Model                |   Accuracy | Improvement over Noisy Model |
| -------------------- | ---------: | ---------------------------: |
| Original Model       |     88.47% |                     +5.93 pp |
| Noisy Model          |     82.54% |                      0.00 pp |
| Custom Removal       |     87.43% |                     +4.89 pp |
| Custom Relabel       |     87.04% |                     +4.50 pp |
| **Cleanlab Removal** | **88.07%** |                 **+5.53 pp** |
| Cleanlab Relabel     |     87.20% |                     +4.66 pp |
| Partial Human Review |     82.49% |                     -0.05 pp |

_pp = percentage points._

### Key Findings

- Introducing 20% label noise reduced accuracy from 88.47% to 82.54%.
- Cleanlab Removal achieved the highest accuracy among the cleaning strategies.
- Automated cleaning recovered 5.53 percentage points.
- Approximately 93.13% of the lost accuracy was recovered using the unrounded experiment metrics.
- The cleaned model finished approximately 0.40 percentage points below the original model.
- Removing suspicious examples outperformed automatic relabeling in this experiment.

The human-review experiment covered only a small portion of the dataset. Its result cannot establish the effectiveness of full-scale human verification.

These results represent one controlled experimental run. Different random seeds, software versions and dataset sizes may produce different outcomes.

---

## System Architecture

```mermaid
flowchart TD

    A[AG News Dataset] --> B[Data Preprocessing]

    B --> C[Original Model]

    B --> D[Inject 20% Label Noise]

    D --> E[Noisy Model]

    D --> F[Out-of-Fold Predictions]

    F --> G[Custom Detector]

    F --> H[Cleanlab Detector]

    G --> I[Label Quality Analysis]

    H --> I

    I --> J[Remove Suspicious Labels]

    I --> K[Automatic Relabeling]

    I --> L[Human Verification]

    J --> M[Retrain Models]

    K --> M

    L --> M

    M --> N[Performance Evaluation]

    C --> N

    E --> N

    N --> O[Save Models and Reports]

    O --> P[Streamlit Web Application]
```

---

## Machine Learning Methodology

### 1. Data Preprocessing

The news title and description are combined to create a single text feature.

The original category labels are converted into numerical values suitable for classification.

### 2. TF-IDF Vectorization

Term Frequency–Inverse Document Frequency converts textual data into numerical feature vectors.

TF-IDF assigns greater importance to terms that distinguish individual documents from the overall collection.

The training notebook uses the following configuration.

```python
TfidfVectorizer(
    max_features=50000,
    min_df=2,
    sublinear_tf=True
)
```

### 3. Logistic Regression

Logistic Regression is used as the primary classification algorithm because it works efficiently with sparse TF-IDF features and provides multiclass prediction probabilities.

```python
LogisticRegression(
    C=4,
    max_iter=400
)
```

### 4. Artificial Label Noise Injection

A controlled percentage of training labels is deliberately changed to incorrect categories.

| Parameter        |  Value |
| ---------------- | -----: |
| Training sample  | 10,000 |
| Noise percentage |    20% |
| Corrupted labels |  2,000 |
| Unchanged labels |  8,000 |
| Random seed      |     42 |

The notebook supports two noise types.

- **Symmetric noise** randomly assigns a different category.
- **Asymmetric noise** introduces systematic category confusion.

The original labels are preserved as a reference for measuring injected errors.

### 5. Out-of-Fold Predictions

Five-fold stratified cross-validation generates prediction probabilities for every training article.

| Fold | Training Examples | Prediction Examples |
| ---- | ----------------: | ------------------: |
| 1    |             8,000 |               2,000 |
| 2    |             8,000 |               2,000 |
| 3    |             8,000 |               2,000 |
| 4    |             8,000 |               2,000 |
| 5    |             8,000 |               2,000 |

Each article receives a prediction from a model that was trained without that particular row.

TF-IDF vectorization is fitted separately inside each cross-validation fold through a Scikit-learn pipeline.

This reduces information leakage and the risk of memorizing incorrect labels.

### 6. Custom Label-Noise Detector

The custom detection algorithm calculates the probability associated with each article's assigned category.

The suspicion score is calculated as follows.

$$
SuspicionScore_i = 1 - P(y_i \mid x_i)
$$

An example is flagged when its assigned-label probability falls below the configured threshold.

```python
assigned_confidence = pred_probs[
    np.arange(len(y_noisy)),
    y_noisy
]

custom_flags = assigned_confidence < 0.20
```

Example prediction probabilities:

| Category | Probability |
| -------- | ----------: |
| World    |          3% |
| Sports   |         91% |
| Business |          4% |
| Sci/Tech |          2% |

If the assigned category is Business:

- Assigned confidence = 4%
- Suggested category = Sports
- Suspicion score = 96%
- Review required = Yes

### 7. Cleanlab Detection

Cleanlab uses predicted probabilities and class-specific confidence information to identify potential labeling errors.

```python
from cleanlab.filter import find_label_issues

cleanlab_flags = find_label_issues(
    labels=y_noisy,
    pred_probs=pred_probs,
    n_jobs=1
)
```

Both detectors use the same out-of-fold probabilities during the comparison.

### 8. Data Cleaning Strategies

| Strategy         | Description                                      |
| ---------------- | ------------------------------------------------ |
| Custom Removal   | Remove examples flagged by the custom detector   |
| Custom Relabel   | Replace flagged labels with predicted categories |
| Cleanlab Removal | Remove examples flagged by Cleanlab              |
| Cleanlab Relabel | Automatically correct Cleanlab-flagged examples  |
| Human Review     | Apply manually verified corrections              |

---

## Evaluation Metrics

### Precision

Measures the proportion of flagged examples that were deliberately corrupted.

$$
Precision = \frac{TP}{TP+FP}
$$

### Recall

Measures the proportion of deliberately corrupted examples successfully identified.

$$
Recall = \frac{TP}{TP+FN}
$$

### F1 Score

Balances precision and recall.

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$

### Classification Accuracy

Measures the proportion of correctly classified test articles.

$$
Accuracy = \frac{CorrectPredictions}{TotalPredictions}
$$

### Accuracy Recovery

Measures the proportion of lost classification accuracy recovered through data cleaning.

$$
Recovery = \frac{A_{cleaned}-A_{noisy}}{A_{original}-A_{noisy}} \times 100
$$

Detector metrics evaluate the identification of injected label errors. Classification metrics evaluate predictions on unseen test articles.

---

## Dataset

The project uses the AG News Classification Dataset.

| Property                     | Details    |
| ---------------------------- | ---------- |
| Dataset                      | AG News    |
| Original training articles   | 120,000    |
| Test articles                | 7,600      |
| Experimental training sample | 10,000     |
| Number of categories         | 4          |
| Data type                    | Text       |
| Classification type          | Multiclass |

### Categories

| Label | Category           |
| ----- | ------------------ |
| 0     | World              |
| 1     | Sports             |
| 2     | Business           |
| 3     | Science/Technology |

### Dataset Sources

- [AG News on Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news)
- [AG News CSV Files](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv)

The notebook downloads the dataset automatically during training.

---

## Technology Stack

| Technology          | Purpose                            |
| ------------------- | ---------------------------------- |
| Python              | Primary programming language       |
| Streamlit           | Web application                    |
| Google Colab        | Model training and experimentation |
| Scikit-learn        | Machine learning algorithms        |
| Cleanlab            | Label-error detection              |
| TF-IDF              | Text feature extraction            |
| Logistic Regression | Classification                     |
| Pandas              | Dataset processing                 |
| NumPy               | Numerical computation              |
| Plotly              | Interactive visualizations         |
| Matplotlib          | Experimental graphs                |
| Seaborn             | Statistical visualizations         |
| Joblib              | Model serialization                |
| GitHub              | Version control and documentation  |

---

## Project Structure

```text
LabelLens/
│
├── .streamlit/
│   └── config.toml
│
├── datasets/
│   ├── original_dataset.csv
│   ├── noisy_dataset.csv
│   ├── custom_removed.csv
│   ├── custom_corrected.csv
│   ├── cleanlab_removed.csv
│   ├── cleanlab_corrected.csv
│   └── human_reviewed.csv
│
├── graphs/
│   ├── dataset_analysis.png
│   ├── noise_analysis.png
│   ├── confidence_distribution.png
│   ├── detector_comparison.png
│   ├── model_comparison.png
│   └── final_confusion_matrix.png
│
├── models/
│   ├── news_classifier.joblib
│   └── categories.joblib
│
├── notebooks/
│   └── LabelLens_Training.ipynb
│
├── reports/
│   ├── model_results.csv
│   ├── detection_results.csv
│   ├── audit_report.csv
│   ├── suspicious_articles.csv
│   ├── review_history.csv
│   └── configuration.json
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

Generated datasets, reports and models can be recreated by running the training notebook if they are omitted from the repository.

---

## Installation

### Prerequisites

- Python 3.12
- Git
- pip
- VS Code or another Python IDE

### 1. Clone the repository

```bash
git clone https://github.com/Amoghiyer31/LabelLens.git
```

### 2. Navigate to the project directory

```bash
cd LabelLens
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Install dependencies

#### Windows PowerShell

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### macOS / Linux

```bash
./venv/bin/python -m pip install -r requirements.txt
```

### 5. Run the application

#### Windows PowerShell

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

#### macOS / Linux

```bash
./venv/bin/python -m streamlit run app.py
```

### 6. Open the application

Visit:

```text
http://localhost:8501
```

The application should open automatically in your browser.

A GPU is not required.

---

## Usage

### Upload a Custom Dataset

Navigate to the Upload Dataset page and select a CSV containing text and category labels.

Example format:

```csv
text,label
"India wins cricket tournament",Sports
"Football team wins championship",Sports
"Stock market reaches record high",Business
"Company announces quarterly earnings",Business
"Microsoft launches AI processor",Technology
"Researchers develop faster computers",Technology
```

### Dataset Requirements

- CSV file format.
- A text column.
- A category label column.
- At least two distinct categories.
- At least two examples per category.
- No blank text or label values.
- Maximum configured upload size of 50 MB.

Larger datasets are recommended for reliable classification.

Only the selected text and label columns are retained in the cleaned dataset.

### Run Noise Detection

1. Open Noise Detection.
2. Select a confidence threshold.
3. Select the number of cross-validation folds.
4. Click Run Noise Detection.
5. Inspect suspicious articles.

Recommended initial settings:

| Parameter              | Value |
| ---------------------- | ----: |
| Confidence threshold   |  0.20 |
| Cross-validation folds |     5 |

Five-fold cross-validation requires at least five examples in every category.

### Review Suspicious Labels

| Action            | Description                       |
| ----------------- | --------------------------------- |
| Accept Suggestion | Apply the suggested category      |
| Keep Assigned     | Preserve the assigned category    |
| Change Label      | Select another category manually  |
| Skip              | Leave the current label unchanged |
| Previous Article  | Revisit an earlier article        |

### Export Cleaned Data

The Export Center provides multiple downloadable outputs.

- Input dataset
- Cleaned dataset
- Complete audit report
- Suspicious article report
- Review history
- Experiment reports
- Complete ZIP package

Review decisions are stored in the active Streamlit session. Export your work before refreshing, importing another dataset or rerunning detection.

---

## Training and Reproducibility

The complete model training pipeline is available in:

[LabelLens Training Notebook](notebooks/LabelLens_Training.ipynb)

### Steps to reproduce the experiment

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `LabelLens_Training.ipynb`.
3. Connect to a CPU runtime.
4. Install the required notebook dependencies.
5. Execute the notebook cells sequentially.
6. Complete or finish the optional manual review.
7. Download the generated ZIP file.
8. Extract the generated folders into the project root.
9. Restart the Streamlit application.

### Experiment Configuration

```python
SEED = 42

SAMPLE_SIZE = 10000

NOISE_RATE = 0.20

THRESHOLD = 0.20

N_FOLDS = 5

NOISE_TYPE = "symmetric"
```

The notebook supports additional experiments with different noise rates, dataset sizes and noise types.

The official test labels remain untouched throughout the experiment.

Use separate validation data for threshold and hyperparameter tuning.

---

## Notebook and Website Integration

LabelLens separates model development from application inference.

```mermaid
flowchart LR

    A[Google Colab Notebook] --> B[Trained Model]

    A --> C[Experiment Reports]

    A --> D[Generated Datasets]

    B --> E[Streamlit Application]

    C --> E

    D --> E

    F[Uploaded CSV] --> G[Fresh Cross-Validation]

    G --> H[Label Detection]

    H --> E

    E --> I[Interactive Dashboard]

    E --> J[News Classification]

    E --> K[Cleaned Dataset Export]
```

### Offline Training

The Google Colab notebook performs data preparation, model training, noise injection, error detection, evaluation and model serialization.

### Model Inference

The Streamlit application loads the serialized classification pipeline using Joblib.

```python
model = joblib.load(
    "models/news_classifier.joblib"
)

prediction = model.predict([article])
```

### On-Demand Dataset Auditing

When a user uploads a new dataset, LabelLens generates fresh out-of-fold predictions using that dataset's categories.

This enables the application to audit other text classification datasets, including customer feedback, sentiment classification and support-ticket categorization.

The website does not execute the training notebook during startup.

The website uses `min_df=1` for its custom dataset detector to support smaller datasets. The original notebook uses `min_df=2`, so freshly generated audit results can differ slightly.

---

## Project Highlights

- End-to-end machine learning pipeline.
- Controlled label-noise injection.
- Custom error detection algorithm.
- Cleanlab integration.
- Out-of-fold prediction generation.
- Human-in-the-loop machine learning.
- Interactive dark-themed dashboard.
- Seven-model experimental comparison.
- Reusable trained classification pipeline.
- Custom CSV dataset support.
- Automated data cleaning and export.

---

## Potential Applications

- News article classification.
- Sentiment analysis dataset cleaning.
- Customer feedback categorization.
- Support ticket classification.
- Annotation quality assessment.
- Training dataset verification.
- Machine learning data preparation.

---

## Limitations

- Low prediction confidence does not guarantee an incorrect label.
- Automatically suggested corrections may introduce new errors.
- Original datasets may contain naturally ambiguous labels.
- Small datasets can produce unreliable confidence estimates.
- Duplicate examples across folds can affect detection reliability.
- Cross-validation increases computational requirements.
- The current pretrained classifier supports four AG News categories.
- Review decisions are stored in the current application session.
- Exporting a cleaned dataset does not automatically retrain the saved classifier.
- The current experimental results represent a single controlled run.

---

## Future Improvements

- [ ] Transformer-based classification using BERT or DistilBERT.
- [ ] Automatic model retraining after dataset cleaning.
- [ ] Multiple machine learning algorithm comparisons.
- [ ] Persistent database storage.
- [ ] User authentication.
- [ ] Multi-user annotation workflows.
- [ ] Active learning integration.
- [ ] PDF report generation.
- [ ] Multiple random-seed experiments.
- [ ] Advanced threshold optimization.
- [ ] REST API integration.
- [ ] Cloud deployment.
- [ ] Multilingual text classification.

---

## References

- [Cleanlab Documentation](https://docs.cleanlab.ai/stable/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Documentation](https://plotly.com/python/)
- [AG News Dataset](https://huggingface.co/datasets/fancyzhx/ag_news)
- [Confident Learning Research Paper](https://arxiv.org/abs/1911.00068)
- [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626)

---

## Author

**Amogh**

GitHub: [@Amoghiyer31](https://github.com/Amoghiyer31)

Project Repository: [LabelLens](https://github.com/Amoghiyer31/LabelLens)

---

<div align="center">

### LabelLens

**Improving machine learning performance through better training data.**

Built with Python, Streamlit, Scikit-learn and Cleanlab.

⭐ If you found this project useful, consider starring the repository.

</div>
