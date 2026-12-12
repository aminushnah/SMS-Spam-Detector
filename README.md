# 🛡️ SMS Spam Detector

A responsive Streamlit web application powered by **TF-IDF** vectorization and **Multinomial Naive Bayes** to classify SMS messages as **Spam** or **Ham** (legitimate), inspect influential n-gram features, and track live evaluation metrics and probability trends across a session.

---

## ✨ Key Features

* **Live SMS Classification (`🔍 Analyze SMS`)**
  * Instant **Spam** vs. **Ham** predictions with confidence scores and class probability breakdown (`Spam Probability %` and `Ham Probability %`).
  * One-click sample presets (*Prize Spam*, *Phishing Link*, *Bank OTP*, *Delivery*) plus custom text input up to 1,000 characters.
  * Preprocessed text inspection and **Top Influential TF-IDF Features** table showing word/n-gram weights and signal direction.
  * Session check history with manual ground-truth labeling (*Mark Ham* / *Mark Spam*) for messages not already in the dataset.
* **Dynamic Baseline & Evaluation (`📊 Baseline & Evaluation`)**
  * Compares **Multinomial Naive Bayes** against a **Majority-Class Baseline** across Accuracy, Precision, Recall, and F1-Score.
  * Dynamically reflects live session checks, ground-truth labels, and history clears in metrics, class distribution counts, confusion matrix (when ground truth is resolved), and charts.
  * Includes a **Class Distribution & Live Analysis Graph** (`st.bar_chart`) and a chronological **Spam vs. Ham Probability Across Session Checks** line chart (`st.line_chart`).
  * Toggle (`Reflect live SMS analysis results in evaluation & charts`) to switch between live-updated views and held-out dataset evaluation.
* **Methodology & Team (`📘 Methodology & Team`)**
  * Documents the NLP preprocessing pipeline, TF-IDF bigram feature extraction, stratified 80:20 split, Multinomial Naive Bayes classifier, and team roles.

---

## 🧠 Methodology Overview

1. **Text Preprocessing & NLP Normalization:** Lowercases text, expands English contractions, normalizes URLs (`urltoken`), phone numbers (`phonetoken`), and currency amounts, filters noise punctuation while keeping `!` and `?`, and removes stopwords consistently across training, evaluation, and inference.
2. **TF-IDF Feature Extraction:** Extracts unigrams and bigrams (`ngram_range=(1, 2)`) to capture both single keywords and short phishing/promotional phrases.
3. **Stratified 80:20 Split & Majority-Class Baseline:** Preserves class balance across train and test splits and benchmarks performance against a majority-class baseline.
4. **Multinomial Naive Bayes Classification:** Estimates posterior class probabilities for **Spam** and **Ham** and surfaces top contributing features.

---

## 📁 Project Structure

```text
.
├── app.py                        # Main Streamlit application (UI, state, evaluation & charts)
├── spamshield_ml/
│   ├── __init__.py
│   ├── dataset_loader.py         # Dataset loading, stratified split & model bundle builder
│   ├── metrics.py                # Evaluation, baseline & live session metric helpers
│   └── model.py                  # Preprocessing, TF-IDF + Multinomial NB & inference logic
├── data/
│   └── fallback_sms.csv          # SMS dataset used to build/cache the model bundle
├── requirements.txt              # Python dependencies
└── README.md
<<<<<<< HEAD

```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>

```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate

```

### 3. Install Dependencies

```bash
pip install -r requirements.txt

```

*(Ensure `streamlit`, `pandas`, and `scikit-learn`—along with any other packages used by `spamshield_ml`—are included in `requirements.txt`.)*

### 4. Run the Streamlit App

```bash
streamlit run app.py

```

---

## 👥 Team Members & Roles

| Member | Registration ID | Role & Responsibilities |
| --- | --- | --- |
| **Ushnah Amin (Team Lead)** | `4495-FOC/BSSE/F22` | Coordinate project activities, manage team progress, perform TF-IDF feature extraction, and implement the Multinomial Naive Bayes classifier. |
| **Aqsa Ali** | `4504-FOC/BSSE/F22` | Collect and prepare the SMS dataset, perform text preprocessing, and explain the dataset and preprocessing stages. |
| **Marriya Shamshad** | `4525-FOC/BSSE/F22` | Evaluate model performance, develop the Streamlit application interface, assist with testing, and support deployment. |

```

<FollowUp label="Want me to generate a matching requirements.txt for this Streamlit app?" query="Generate a requirements.txt file for the SMS Spam Detector Streamlit app based on the imports and ML pipeline."/>

```
=======
>>>>>>> 437de70e3c0577b9b94ced16d5b7ab9216278b75
