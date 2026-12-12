from collections import Counter
from .model import lookup_ground_truth


def resolve_ground_truth(
    item: dict,
    dataset: list[dict],
    dataset_map: dict[str, str],
) -> tuple[str | None, str | None]:
    user_lbl = item.get("user_label")
    if user_lbl in ("spam", "ham"):
        return user_lbl, "user"

    res = item.get("result") or {}
    ds_lbl = res.get("ground_truth")
    if ds_lbl is None:
        ds_lbl = lookup_ground_truth(item.get("text", ""), dataset, dataset_map)

    if ds_lbl in ("spam", "ham"):
        return ds_lbl, "dataset"
    return None, None


def compute_live_metrics(
    session_checks: list[dict],
    dataset: list[dict],
    dataset_map: dict[str, str],
) -> dict:
    total_checked = len(session_checks)
    spam_count = ham_count = 0
    conf_sum = 0.0
    spam_words: Counter[str] = Counter()
    ham_words: Counter[str] = Counter()

    verified_checks = 0
    tp = tn = fp = fn = 0

    for item in session_checks:
        res = item.get("result") or {}
        label = "spam" if res.get("label") == "spam" else "ham"
        conf = float(res.get("confidence") or 0)
        conf_sum += conf

        if label == "spam":
            spam_count += 1
            for tf in res.get("top_features") or []:
                spam_words[tf["word"]] += 1
        else:
            ham_count += 1
            for tf in res.get("top_features") or []:
                ham_words[tf["word"]] += 1

        gt, _ = resolve_ground_truth(item, dataset, dataset_map)
        if gt in ("spam", "ham"):
            verified_checks += 1
            if label == "spam" and gt == "spam":
                tp += 1
            elif label == "ham" and gt == "ham":
                tn += 1
            elif label == "spam" and gt == "ham":
                fp += 1
            elif label == "ham" and gt == "spam":
                fn += 1

    spam_rate = round((spam_count / total_checked) * 100, 1) if total_checked else 0.0
    avg_confidence = round(conf_sum / total_checked, 1) if total_checked else 0.0

    correct_count = tp + tn
    accuracy = round((correct_count / verified_checks), 4) if verified_checks > 0 else None
    precision = round((tp / (tp + fp)), 4) if (tp + fp) > 0 else None
    recall = round((tp / (tp + fn)), 4) if (tp + fn) > 0 else None
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else (0.0 if (precision is not None and recall is not None) else None)
    )

    return {
        "total_checked": total_checked,
        "spam_count": spam_count,
        "ham_count": ham_count,
        "spam_rate": spam_rate,
        "avg_confidence": avg_confidence,
        "top_spam_words": [{"word": w, "freq": c} for w, c in spam_words.most_common(8)],
        "top_ham_words": [{"word": w, "freq": c} for w, c in ham_words.most_common(8)],
        "verified_checks": verified_checks,
        "correct_count": correct_count,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }
