<<<<<<< HEAD
# SMS-Spam-Detector
SMS Spam Detector built with Python, NLP Text Preprocessing, TF-IDF (Unigram + Bigram), and Multinomial Naive Bayes in Streamlit 
=======
# SMS Spam Detector

**Department of Software Engineering, International Islamic University, Islamabad (IIUI)**  
**Track:** Track B — Product

## Team Members
- **Ushnah Amin** (`4495-FOC/BSSE/F22`) — Team Lead
- **Aqsa Ali** (`4504-FOC/BSSE/F22`)
- **Marriya Shamshad** (`4525-FOC/BSSE/F22`)

## Features Aligned with Project Proposal
- **NLP Text Preprocessing:** Lowercasing, contraction expansion, URL/phone token normalization, currency normalization, punctuation cleaning, and stopword filtering applied uniformly across train, test, and prediction stages.
- **TF-IDF Feature Extraction:** Unigram and bigram (`ngram_range=(1, 2)`) TF-IDF vectorization via `scikit-learn`.
- **Stratified 80:20 Train-Test Split & Baseline:** Evaluates a `MultinomialNB` classifier against a majority-class `DummyClassifier` baseline on Accuracy, Precision, Recall, F1-score (targeting ≥ 0.90), and Confusion Matrix (tracking False Positives).
- **Streamlit Web Application:** Interactive single-SMS analyzer with top n-gram feature explanations, example messages, live session history, and model evaluation dashboards.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
>>>>>>> d993bdc (commit)
