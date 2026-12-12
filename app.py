from pathlib import Path
import random
import time
import uuid
import pandas as pd
import streamlit as st
from spamshield_ml.dataset_loader import build_bundle
from spamshield_ml.metrics import compute_live_metrics, resolve_ground_truth
from spamshield_ml.model import classify_message

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# RESPONSIVE CSS INJECTION
# ==========================================
st.markdown(
    """
    <style>
    /* Fluid container padding */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: clamp(1rem, 3vw, 3rem);
        padding-right: clamp(1rem, 3vw, 3rem);
    }

    /* Responsive headings */
    h1 {
        font-size: clamp(1.6rem, 3.5vw, 2.4rem) !important;
    }
    h2, h3 {
        font-size: clamp(1.15rem, 2.5vw, 1.5rem) !important;
    }

    /* Prevent horizontal overflow on tables/dataframes on small screens */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        overflow-x: auto;
        width: 100%;
    }

    /* Make tabs scrollable horizontally on narrow mobile screens */
    [data-baseweb="tab-list"] {
        overflow-x: auto;
        white-space: nowrap;
        scrollbar-width: none;
    }
    [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }

    /* Desktop button width */
    @media (min-width: 769px) {
        .stButton > button {
            width: 100%;
        }
    }

    /* Mobile-specific adjustments (phones & small tablets) */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }

        /* Ensure buttons remain easy to tap on touchscreens */
        .stButton > button {
            min-height: 2.6rem;
            font-size: 0.9rem;
            padding: 0.4rem 0.6rem;
        }

        /* Compact metric cards on mobile */
        [data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.8rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Loading SMS Spam Collection & training TF-IDF + Multinomial Naive Bayes...")
def get_model_bundle():
    return build_bundle(BASE_DIR / "data" / "fallback_sms.csv")


bundle = get_model_bundle()


def get_live_only_evaluation(session_checks: list[dict], maj_acc: float) -> dict:
    """Compute evaluation metrics, confusion matrix, and class counts strictly for live session checks."""
    tn = fp = fn = tp = 0
    live_total = 0
    live_spam_preds = 0
    live_ham_preds = 0
    live_verified = 0

    for item in session_checks:
        predicted = (item.get("result") or {}).get("label")
        if predicted not in ("spam", "ham"):
            continue

        live_total += 1
        if predicted == "spam":
            live_spam_preds += 1
        else:
            live_ham_preds += 1

        ground_truth, _ = resolve_ground_truth(
            item, bundle["dataset"], bundle["dataset_map"]
        )
        if ground_truth not in ("spam", "ham"):
            continue

        live_verified += 1
        if ground_truth == "ham" and predicted == "ham":
            tn += 1
        elif ground_truth == "ham" and predicted == "spam":
            fp += 1
        elif ground_truth == "spam" and predicted == "ham":
            fn += 1
        else:
            tp += 1

    accuracy = ((tn + tp) / live_verified) if live_verified else None
    precision = (tp / (tp + fp)) if (tp + fp) else None
    recall = (tp / (tp + fn)) if (tp + fn) else None
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else (0.0 if (precision is not None and recall is not None) else None)
    )

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "live_total": live_total,
        "live_verified": live_verified,
        "live_spam_preds": live_spam_preds,
        "live_ham_preds": live_ham_preds,
        "accuracy": round(accuracy, 4) if accuracy is not None else None,
        "accuracy_pct": round(accuracy * 100, 2) if accuracy is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
        "precision_pct": round(precision * 100, 2) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "recall_pct": round(recall * 100, 2) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "f1_pct": round(f1 * 100, 2) if f1 is not None else None,
        "acc_delta": round(accuracy - maj_acc, 4) if accuracy is not None else None,
    }


if "session_checks" not in st.session_state:
    st.session_state.session_checks = []
if "sms_text_input" not in st.session_state:
    st.session_state.sms_text_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def set_example_sms(category: str):
    config = {
        "prize": (
            "spam",
            ["won", "prize", "winner"],
            "CONGRATULATIONS! You have won a £1,000 cash prize! Claim now at http://claim-prize.example.com",
        ),
        "otp": (
            "ham",
            ["otp", "code", "verify"],
            "Your OTP code is 849201. Do not share this code with anyone.",
        ),
        "delivery": (
            "ham",
            ["deliver", "package", "parcel"],
            "Package delivery update: your parcel will arrive between 2pm and 5pm tomorrow.",
        ),
        "phishing": (
            "spam",
            ["http", "click", "link"],
            "URGENT: Your bank account has been suspended. Verify immediately at http://secure-bank-check.example.com",
        ),
    }
    desired_label, patterns, fallback = config[category]
    matches = [
        item["text"]
        for item in bundle["dataset"]
        if item["label"] == desired_label and any(p in item["text"].lower() for p in patterns)
    ]
    st.session_state.sms_text_input = random.choice(matches) if matches else fallback


st.title("🛡️ SMS Spam Detector")
tab_analyze, tab_eval, tab_live, tab_about = st.tabs(
    ["🔍 Analyze SMS", "📊 Baseline & Evaluation", "📈 Live Stats", "📘 Methodology & Team"]
)

# ==========================================
# TAB 1: ANALYZE SMS
# ==========================================
with tab_analyze:
    st.subheader("Check an SMS Message")

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        if st.button("🎁 Prize Spam", use_container_width=True):
            set_example_sms("prize")
            st.rerun()
    with row1_c2:
        if st.button("🎣 Phishing Link", use_container_width=True):
            set_example_sms("phishing")
            st.rerun()

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        if st.button("🔐 Bank OTP", use_container_width=True):
            set_example_sms("otp")
            st.rerun()
    with row2_c2:
        if st.button("📦 Delivery", use_container_width=True):
            set_example_sms("delivery")
            st.rerun()

    sms_input = st.text_area(
        "Enter or paste SMS message text:",
        key="sms_text_input",
        height=130,
        max_chars=1000,
        placeholder="Paste the SMS text here to classify as Spam or Ham...",
    )

    # 50/50 split on desktop
    btn_col1, btn_col2 = st.columns([1, 1], gap="small")
    with btn_col1:
        analyze_clicked = st.button("Analyze Message", type="primary", use_container_width=True)
    with btn_col2:
        if st.button("Clear", use_container_width=True):
            st.session_state.sms_text_input = ""
            st.session_state.last_result = None
            st.rerun()

    if analyze_clicked:
        cleaned_input = (sms_input or "").strip()
        if not cleaned_input:
            st.warning("Please enter an SMS message before analyzing.")
        else:
            result = classify_message(
                bundle["vectorizer"],
                bundle["classifier"],
                cleaned_input,
                dataset=bundle["dataset"],
                dataset_map=bundle["dataset_map"],
            )
            entry = {
                "id": str(uuid.uuid4()),
                "text": cleaned_input,
                "timestamp": time.strftime("%H:%M:%S"),
                "result": result,
                "user_label": None,
            }
            st.session_state.session_checks.insert(0, entry)
            st.session_state.last_result = entry

    if st.session_state.last_result:
        res = st.session_state.last_result["result"]
        is_spam = res["label"] == "spam"

        st.divider()
        res_col1, res_col2 = st.columns([1.3, 1], gap="medium")

        with res_col1:
            if is_spam:
                st.error(f"### 🚨 Verdict: SPAM ({res['confidence']}% confidence)")
                st.markdown(
                    "**Advisory:** This message exhibits strong spam or phishing patterns. "
                    "Do not click links, reply, or share personal/financial credentials."
                )
            else:
                st.success(f"### ✅ Verdict: HAM — Legitimate ({res['confidence']}% confidence)")
                st.markdown(
                    "**Advisory:** This message appears legitimate based on learned linguistic patterns. "
                    "Still verify sensitive requests directly through official channels."
                )

            if res["confidence"] < 65.0:
                st.warning(
                    "**Low Confidence / Unsure:** Spam and Ham probabilities are relatively close for this message. "
                    "Treat this prediction with extra caution and verify the sender directly."
                )

            st.progress(min(100, max(0, int(round(res["confidence"])))))
            st.caption(
                f"Spam Probability: **{res['spam_prob']}%** | Ham Probability: **{res['ham_prob']}%**"
            )
            with st.expander("View Preprocessed Text"):
                st.code(res["cleaned_text"] or "(empty after stopword removal)", language="text")

        with res_col2:
            st.markdown("#### Top Influential TF-IDF Features")
            if res["top_features"]:
                feat_df = pd.DataFrame(
                    [
                        {
                            "Feature": f["word"],
                            "Signal": "Spam" if f["direction"] == "spam" else "Ham",
                            "Weight": f["weight"],
                        }
                        for f in res["top_features"]
                    ]
                )
                st.dataframe(feat_df, hide_index=True, use_container_width=True)
            else:
                st.info("No known vocabulary features matched this text.")

    # Session Check History
    if st.session_state.session_checks:
        st.divider()
        hist_head_col, hist_btn_col = st.columns([3, 1])
        with hist_head_col:
            st.subheader(f"Session Check History ({len(st.session_state.session_checks)})")
        with hist_btn_col:
            if st.button("Clear History", use_container_width=True):
                st.session_state.session_checks = []
                st.session_state.last_result = None
                st.rerun()

        for idx, item in enumerate(st.session_state.session_checks[:10]):
            r = item["result"]
            badge = "🚨 SPAM" if r["label"] == "spam" else "✅ HAM"
            gt, src = resolve_ground_truth(item, bundle["dataset"], bundle["dataset_map"])
            gt_text = f" | Actual: **{gt.upper()}** ({src})" if gt else ""
            with st.container(border=True):
                st.markdown(f"**{badge}** ({r['confidence']}%) · `{item['timestamp']}`{gt_text}")
                st.caption(item["text"][:180] + ("..." if len(item["text"]) > 180 else ""))

                if src != "dataset":
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Mark Ham", key=f"ham_{item['id']}_{idx}", use_container_width=True):
                            item["user_label"] = "ham"
                            st.rerun()
                    with b2:
                        if st.button("Mark Spam", key=f"spam_{item['id']}_{idx}", use_container_width=True):
                            item["user_label"] = "spam"
                            st.rerun()

# ==========================================
# TAB 2: BASELINE & EVALUATION
# ==========================================
with tab_eval:
    st.subheader("Model Evaluation vs. Majority-Class Baseline")
    nb = bundle["nb_evaluation"]
    maj = bundle["majority_baseline"]

    f1_status = "Target Achieved (0.90 or higher)" if nb["f1"] >= 0.90 else "Below 0.90 Target"

    m_row1_1, m_row1_2 = st.columns(2)
    m_row1_1.metric("Accuracy", f"{nb['accuracy']:.4f}", f"{(nb['accuracy'] - maj['accuracy']):+.4f} vs baseline")
    m_row1_2.metric("F1-Score", f"{nb['f1']:.4f}", f1_status)

    m_row2_1, m_row2_2 = st.columns(2)
    m_row2_1.metric("Precision (Spam)", f"{nb['precision']:.4f}", f"{nb['fp']} False Positives")
    m_row2_2.metric("Recall (Spam)", f"{nb['recall']:.4f}", f"{nb['fn']} False Negatives")

    st.markdown("#### Baseline vs. Multinomial Naive Bayes Comparison")
    comp_df = pd.DataFrame(
        [
            {
                "Model": "Majority-Class Baseline",
                "Accuracy": f"{maj['accuracy']:.4f} ({maj['accuracy_pct']}%)",
                "Precision": f"{maj['precision']:.4f} ({maj['precision_pct']}%)",
                "Recall": f"{maj['recall']:.4f} ({maj['recall_pct']}%)",
                "F1-Score": f"{maj['f1']:.4f} ({maj['f1_pct']}%)",
                "FP": maj["fp"],
                "FN": maj["fn"],
            },
            {
                "Model": "Multinomial Naive Bayes",
                "Accuracy": f"{nb['accuracy']:.4f} ({nb['accuracy_pct']}%)",
                "Precision": f"{nb['precision']:.4f} ({nb['precision_pct']}%)",
                "Recall": f"{nb['recall']:.4f} ({nb['recall_pct']}%)",
                "F1-Score": f"{nb['f1']:.4f} ({nb['f1_pct']}%)",
                "FP": nb["fp"],
                "FN": nb["fn"],
            },
        ]
    )
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    col_cm, col_ds = st.columns(2, gap="medium")
    with col_cm:
        st.markdown(f"#### Confusion Matrix ({nb['total_held_out']} msgs)")
        cm_df = pd.DataFrame(
            {
                "Pred: Ham": [f"TN: {nb['tn']}", f"FN: {nb['fn']}"],
                "Pred: Spam": [f"FP: {nb['fp']}", f"TP: {nb['tp']}"],
            },
            index=["Actual: Ham", "Actual: Spam"],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.caption(
            f"False Positives = **{nb['fp']}** legitimate messages incorrectly classified as Spam."
        )

    with col_ds:
        st.markdown("#### Dataset Class Distribution")
        ham_c = bundle["dataset_ham_count"]
        spam_c = bundle["dataset_spam_count"]
        total = ham_c + spam_c

        dist_df = pd.DataFrame(
            {
                "Class": ["Ham (Legitimate)", "Spam"],
                "Count": [ham_c, spam_c],
                "Percentage": [
                    f"{(ham_c / total * 100):.1f}%" if total else "0%",
                    f"{(spam_c / total * 100):.1f}%" if total else "0%",
                ],
            }
        )
        st.dataframe(dist_df, hide_index=True, use_container_width=True)

        chart_df = pd.DataFrame(
            {"Dataset Messages": [ham_c, spam_c]},
            index=["Ham (Legitimate)", "Spam"],
        )
        st.bar_chart(chart_df, use_container_width=True)

# ==========================================
# TAB 3: LIVE STATS
# ==========================================
with tab_live:
    st.subheader("Live Session Evaluation & Analytics")
    maj = bundle["majority_baseline"]

    live_checks = st.session_state.session_checks
    live = compute_live_metrics(
        live_checks, bundle["dataset"], bundle["dataset_map"]
    )
    live_eval = get_live_only_evaluation(live_checks, maj["accuracy"])

    if live["total_checked"] == 0:
        st.info("No live SMS checks recorded yet. Analyze messages in **🔍 Analyze SMS** to view live stats.")
    else:
        s_r1_1, s_r1_2 = st.columns(2)
        s_r1_1.metric("Session Checks", live["total_checked"], f"{live['spam_count']} spam · {live['ham_count']} ham")
        s_r1_2.metric("Session Spam Rate", f"{live['spam_rate']}%")

        s_r2_1, s_r2_2 = st.columns(2)
        s_r2_1.metric("Avg Confidence", f"{live['avg_confidence']}%")
        s_r2_2.metric(
            "Verified Session Accuracy",
            f"{live['accuracy']:.4f}" if live["accuracy"] is not None else "N/A",
            f"{live['correct_count']}/{live['verified_checks']} verified",
        )

        st.divider()
        live_f1_status = (
            "Target Achieved (0.90 or higher)"
            if live_eval["f1"] is not None and live_eval["f1"] >= 0.90
            else ("Below 0.90 Target" if live_eval["f1"] is not None else "Label checks to compute F1")
        )

        l_r1_1, l_r1_2 = st.columns(2)
        l_r1_1.metric(
            "Accuracy",
            f"{live_eval['accuracy']:.4f}" if live_eval["accuracy"] is not None else "N/A",
            f"{live_eval['acc_delta']:+.4f} vs baseline" if live_eval["acc_delta"] is not None else f"{live_eval['live_verified']}/{live_eval['live_total']} verified",
        )
        l_r1_2.metric(
            "F1-Score",
            f"{live_eval['f1']:.4f}" if live_eval["f1"] is not None else "N/A",
            live_f1_status,
        )

        l_r2_1, l_r2_2 = st.columns(2)
        l_r2_1.metric(
            "Precision (Spam)",
            f"{live_eval['precision']:.4f}" if live_eval["precision"] is not None else "N/A",
            f"{live_eval['fp']} False Positives",
        )
        l_r2_2.metric(
            "Recall (Spam)",
            f"{live_eval['recall']:.4f}" if live_eval["recall"] is not None else "N/A",
            f"{live_eval['fn']} False Negatives",
        )

        st.markdown("#### Live Session vs. Majority-Class Baseline Comparison")
        live_comp_df = pd.DataFrame(
            [
                {
                    "Model": "Majority-Class Baseline (Held-Out Reference)",
                    "Accuracy": f"{maj['accuracy']:.4f} ({maj['accuracy_pct']}%)",
                    "Precision": f"{maj['precision']:.4f} ({maj['precision_pct']}%)",
                    "Recall": f"{maj['recall']:.4f} ({maj['recall_pct']}%)",
                    "F1-Score": f"{maj['f1']:.4f} ({maj['f1_pct']}%)",
                    "FP": maj["fp"],
                    "FN": maj["fn"],
                },
                {
                    "Model": f"Live Session Predictions ({live_eval['live_verified']}/{live_eval['live_total']} verified)",
                    "Accuracy": f"{live_eval['accuracy']:.4f} ({live_eval['accuracy_pct']}%)" if live_eval["accuracy"] is not None else "N/A",
                    "Precision": f"{live_eval['precision']:.4f} ({live_eval['precision_pct']}%)" if live_eval["precision"] is not None else "N/A",
                    "Recall": f"{live_eval['recall']:.4f} ({live_eval['recall_pct']}%)" if live_eval["recall"] is not None else "N/A",
                    "F1-Score": f"{live_eval['f1']:.4f} ({live_eval['f1_pct']}%)" if live_eval["f1"] is not None else "N/A",
                    "FP": live_eval["fp"],
                    "FN": live_eval["fn"],
                },
            ]
        )
        st.dataframe(live_comp_df, hide_index=True, use_container_width=True)

        l_col_cm, l_col_ds = st.columns(2, gap="medium")
        with l_col_cm:
            st.markdown(f"#### Live Confusion Matrix ({live_eval['live_verified']} verified msgs)")
            live_cm_df = pd.DataFrame(
                {
                    "Pred: Ham": [f"TN: {live_eval['tn']}", f"FN: {live_eval['fn']}"],
                    "Pred: Spam": [f"FP: {live_eval['fp']}", f"TP: {live_eval['tp']}"],
                },
                index=["Actual: Ham", "Actual: Spam"],
            )
            st.dataframe(live_cm_df, use_container_width=True)
            st.caption(
                f"False Positives = **{live_eval['fp']}** verified legitimate messages incorrectly classified as Spam."
            )

        with l_col_ds:
            st.markdown("#### Live Analyzed Class Distribution Graph")
            live_ham_only = live_eval["live_ham_preds"]
            live_spam_only = live_eval["live_spam_preds"]
            live_sum = live_ham_only + live_spam_only

            live_dist_df = pd.DataFrame(
                {
                    "Class": ["Ham (Legitimate)", "Spam"],
                    "Live Count": [live_ham_only, live_spam_only],
                    "Live Share": [
                        f"{(live_ham_only / live_sum * 100):.1f}%" if live_sum else "0%",
                        f"{(live_spam_only / live_sum * 100):.1f}%" if live_sum else "0%",
                    ],
                }
            )
            st.dataframe(live_dist_df, hide_index=True, use_container_width=True)

            live_chart_df = pd.DataFrame(
                {"Live Analyzed Only": [live_ham_only, live_spam_only]},
                index=["Ham (Legitimate)", "Spam"],
            )
            st.bar_chart(live_chart_df, use_container_width=True)

        st.markdown("#### Spam vs. Ham Probability Across Session Checks")
        prob_rows = []
        chronological_checks = list(reversed(live_checks))

        for idx, item in enumerate(chronological_checks, start=1):
            res = item.get("result") or {}
            short_msg = item.get("text", "").strip().replace("\n", " ")
            preview = short_msg[:22] + ("..." if len(short_msg) > 22 else "")
            step_label = f"#{idx}: {preview}" if preview else f"#{idx}"

            prob_rows.append(
                {
                    "SMS Check": step_label,
                    "Spam Probability (%)": float(res.get("spam_prob", 0.0)),
                    "Ham Probability (%)": float(res.get("ham_prob", 0.0)),
                }
            )

        prob_df = pd.DataFrame(prob_rows).set_index("SMS Check")
        st.line_chart(
            prob_df[["Spam Probability (%)", "Ham Probability (%)"]],
            use_container_width=True,
        )

# ==========================================
# TAB 4: METHODOLOGY & TEAM
# ==========================================
with tab_about:
    st.subheader("Project Overview & Proposed Methodology")
    st.markdown(
        """
1. **Text Preprocessing & NLP Normalization:** Converts text to lowercase, expands English contractions, replaces URLs and phone numbers with normalized tokens (`urltoken`, `phonetoken`), normalizes currency amounts, strips noise punctuation while preserving `!` and `?`, and removes stopwords. Identical preprocessing is applied across training, testing, and live prediction.
2. **TF-IDF Feature Extraction:** Extracts unigram and bigram (`ngram_range=(1, 2)`) TF-IDF numerical features so the model captures both key individual terms and short suspicious phrases.
3. **Stratified 80:20 Split & Majority-Class Baseline:** Preserves the exact Ham/Spam class ratio across training and held-out test sets and benchmarks against a majority-class baseline.
4. **Multinomial Naive Bayes Classification:** Computes class probabilities to classify messages as **Spam** or **Ham** and highlights the top n-gram signals driving each decision.

### Team Members & Roles
        """
    )

    team_df = pd.DataFrame(
        [
            {
                "Member": "Ushnah Amin (Team Lead)",
                "Registration ID": "4495-FOC/BSSE/F22",
                "Role & Responsibilities": "Coordinate project activities, manage team progress, perform TF-IDF feature extraction, and implement the Multinomial Naive Bayes classifier.",
            },
            {
                "Member": "Aqsa Ali",
                "Registration ID": "4504-FOC/BSSE/F22",
                "Role & Responsibilities": "Collect and prepare the SMS dataset, perform text preprocessing, and explain the dataset and preprocessing stages.",
            },
            {
                "Member": "Marriya Shamshad",
                "Registration ID": "4525-FOC/BSSE/F22",
                "Role & Responsibilities": "Evaluate model performance, develop the Streamlit application interface, assist with testing, and support deployment.",
            },
        ]
    )
    st.dataframe(team_df, hide_index=True, use_container_width=True)