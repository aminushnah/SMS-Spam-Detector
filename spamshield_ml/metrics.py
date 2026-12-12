from collections import Counter
from .model import lookup_ground_truth


def resolve_ground_truth(
    item: dict,
    dataset: list[dict],
    dataset_map: dict[str, str],
) -> tuple[str | None, str | None]:
    raw_user_lbl = item.get("user_label")
    user_lbl = raw_user_lbl.strip().lower() if isinstance(raw_user_lbl, str) else None
    if user_lbl in ("spam", "ham"):
        return user_lbl, "user"

    res = item.get("result") or {}
    raw_ds_lbl = res.get("ground_truth")
    ds_lbl = raw_ds_lbl.strip().lower() if isinstance(raw_ds_lbl, str) else None
    if ds_lbl is None:
        looked_up = lookup_ground_truth(item.get("text", ""), dataset, dataset_map)
        ds_lbl = looked_up.strip().lower() if isinstance(looked_up, str) else None

    if ds_lbl in ("spam", "ham"):
        return ds_lbl, "dataset"
    return None, None


def compute_live_metrics(
    session_checks: list[dict],
    dataset: list[dict],
    dataset_map: dict[str, str],
) -> dict:
    spam_count = ham_count = 0
    conf_sum = 0.0
    valid_preds = 0
    spam_words: Counter[str] = Counter()
    ham_words: Counter[str] = Counter()

    verified_checks = 0
    tp = tn = fp = fn = 0

    for item in session_checks:
        res = item.get("result") or {}
        label = res.get("label")
        if label not in ("spam", "ham"):
            continue

        valid_preds += 1
        conf = float(res.get("confidence") or 0.0)
        conf_sum += conf

        top_features = res.get("top_features") or []
        if label == "spam":
            spam_count += 1
            for tf in top_features:
                if isinstance(tf, dict) and tf.get("word"):
                    spam_words[str(tf["word"])] += 1
        else:
            ham_count += 1
            for tf in top_features:
                if isinstance(tf, dict) and tf.get("word"):
                    ham_words[str(tf["word"])] += 1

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

    spam_rate = round((spam_count / valid_preds) * 100, 1) if valid_preds else 0.0
    avg_confidence = round(conf_sum / valid_preds, 1) if valid_preds else 0.0

    correct_count = tp + tn
    raw_acc = (correct_count / verified_checks) if verified_checks > 0 else None
    raw_prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    raw_rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    if raw_prec is not None and raw_rec is not None:
        raw_f1 = (
            (2 * raw_prec * raw_rec) / (raw_prec + raw_rec)
            if (raw_prec + raw_rec) > 0
            else 0.0
        )
    else:
        raw_f1 = None

    return {
        "total_checked": valid_preds,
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
        "precision": round(raw_prec, 4) if raw_prec is not None else None,
        "recall": round(raw_rec, 4) if raw_rec is not None else None,
        "f1": round(raw_f1, 4) if raw_f1 is not None else None,
        "accuracy": round(raw_acc, 4) if raw_acc is not None else None,
    }