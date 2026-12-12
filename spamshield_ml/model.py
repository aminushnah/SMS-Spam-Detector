from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from .preprocessing import normalize_for_lookup, preprocess_text


def lookup_ground_truth(text: str, dataset: list[dict], dataset_map: dict[str, str]) -> str | None:
    norm_input = normalize_for_lookup(text)
    if not norm_input:
        return None
    label = dataset_map.get(norm_input)
    if isinstance(label, str):
        cleaned_lbl = label.strip().lower()
        if cleaned_lbl in ("spam", "ham"):
            return cleaned_lbl
    return None


def _compute_metrics_dict(y_true: list[int], y_pred: list[int]) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(acc), 4),
        "accuracy_pct": round(float(acc) * 100, 2),
        "precision": round(float(prec), 4),
        "precision_pct": round(float(prec) * 100, 2),
        "recall": round(float(rec), 4),
        "recall_pct": round(float(rec) * 100, 2),
        "f1": round(float(f1), 4),
        "f1_pct": round(float(f1) * 100, 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_held_out": int(len(y_true)),
    }


def train_and_evaluate_pipeline(records: list[dict], random_state: int = 42) -> dict:
    """
    Stratified 80:20 train-test split, TF-IDF (unigram + bigram) feature extraction,
    Majority-Class baseline comparison, and Multinomial Naive Bayes training.
    """
    valid_records = [
        r for r in records if isinstance(r, dict) and r.get("label") in ("spam", "ham")
    ]
    texts = [r["text"] for r in valid_records]
    labels = [1 if r["label"] == "spam" else 0 for r in valid_records]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.20,
        stratify=labels,
        random_state=random_state,
    )

    X_train_clean = [preprocess_text(t) for t in X_train_raw]
    X_test_clean = [preprocess_text(t) for t in X_test_raw]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b|[!?]",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_clean)
    X_test_tfidf = vectorizer.transform(X_test_clean)

    # 1. Majority-Class Baseline
    majority_clf = DummyClassifier(strategy="most_frequent", random_state=random_state)
    majority_clf.fit(X_train_tfidf, y_train)
    y_pred_majority = majority_clf.predict(X_test_tfidf)
    majority_metrics = _compute_metrics_dict(y_test, y_pred_majority)

    # 2. Multinomial Naive Bayes Classifier
    nb_clf = MultinomialNB(alpha=0.5)
    nb_clf.fit(X_train_tfidf, y_train)
    y_pred_nb = nb_clf.predict(X_test_tfidf)
    nb_metrics = _compute_metrics_dict(y_test, y_pred_nb)

    return {
        "vectorizer": vectorizer,
        "classifier": nb_clf,
        "majority_baseline": majority_metrics,
        "nb_evaluation": nb_metrics,
        "train_size": len(X_train_raw),
        "test_size": len(X_test_raw),
        "vocab_size": len(vectorizer.vocabulary_),
        "random_state": random_state,
    }


def classify_message(
    vectorizer: TfidfVectorizer,
    classifier: MultinomialNB,
    text: str,
    dataset: list[dict] | None = None,
    dataset_map: dict[str, str] | None = None,
) -> dict:
    cleaned = preprocess_text(text)
    vec = vectorizer.transform([cleaned])
    probs = classifier.predict_proba(vec)[0]
    ham_prob = float(probs[0])
    spam_prob = float(probs[1])

    label = "spam" if spam_prob >= ham_prob else "ham"
    confidence = round((spam_prob if label == "spam" else ham_prob) * 100, 1)

    # Extract top contributing n-gram features present in this message
    feature_names = vectorizer.get_feature_names_out()
    log_prob_diff = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    nonzero_indices = vec.nonzero()[1]

    scored_features = []
    for idx in nonzero_indices:
        tfidf_val = float(vec[0, idx])
        contribution = tfidf_val * float(log_prob_diff[idx])
        scored_features.append((feature_names[idx], contribution))

    ranked = sorted(scored_features, key=lambda kv: abs(kv[1]), reverse=True)[:5]
    max_abs = max((abs(w) for _, w in ranked), default=0.0001) or 0.0001

    top_features = [
        {
            "word": word,
            "weight": round(abs(raw_diff) / max_abs, 3),
            "direction": "spam" if raw_diff >= 0 else "ham",
        }
        for word, raw_diff in ranked
    ]

    ground_truth = None
    if dataset is not None and dataset_map is not None:
        ground_truth = lookup_ground_truth(text, dataset, dataset_map)

    return {
        "label": label,
        "confidence": confidence,
        "spam_prob": round(spam_prob * 100, 2),
        "ham_prob": round(ham_prob * 100, 2),
        "cleaned_text": cleaned,
        "top_features": top_features,
        "ground_truth": ground_truth,
    }