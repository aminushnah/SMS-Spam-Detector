from pathlib import Path
import random
import time
import uuid
import pandas as pd
import streamlit as st
from spamshield_ml.dataset_loader import build_bundle
from spamshield_ml.metrics import resolve_ground_truth
from spamshield_ml.model import classify_message

st.set_page_config(
    page_title="SPAMSHIELD",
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

    /* Centered & responsive title */
    h1 {
        font-size: clamp(1.6rem, 3.5vw, 2.4rem) !important;
        text-align: center !important;
        width: 100%;
    }
    h2, h3 {
        font-size: clamp(1.15rem, 2.5vw, 1.5rem) !important;
    }

    /* Prevent horizontal overflow on tables/dataframes on small screens */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        overflow-x: auto;
        width: 100%;
    }

    /* Center navigation tabs on desktop/tablet while keeping horizontal scroll */
    [data-baseweb="tab-list"] {
        display: flex;
        justify-content: center;
        overflow-x: auto;
        white-space: nowrap;
        scrollbar-width: none;
        gap: 0.5rem;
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

        /* Prevent left-edge clipping when scrolling tabs on very narrow screens */
        [data-baseweb="tab-list"] {
            justify-content: safe center;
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

    /* App footer */
    .app-footer {
        margin-top: 2.5rem;
        padding-top: 1.1rem;
        border-top: 1px solid rgba(128, 128, 128, 0.25);
        font-size: 0.875rem;
        color: rgba(128, 128, 128, 0.95);
        text-align: center;
        line-height: 1.6;
    }
    .app-footer a {
        text-decoration: none;
        font-weight: 500;
    }
    .app-footer a:hover {
        text-decoration: underline;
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


st.title("🛡️ SPAMSHIELD")
tab_analyze, tab_eval, tab_about = st.tabs(
    ["🔍 Analyze SMS", "📊 Evaluation", "📘 Project Overview"]
)

# ==========================================
# TAB 1: ANALYZE SMS
# ==========================================
with tab_analyze:
    st.subheader("Check an SMS Message")

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        if st.button("🎁 Prize Spam", width="stretch"):
            set_example_sms("prize")
            st.rerun()
    with row1_c2:
        if st.button("🎣 Phishing Link", width="stretch"):
            set_example_sms("phishing")
            st.rerun()

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        if st.button("🔐 Bank OTP", width="stretch"):
            set_example_sms("otp")
            st.rerun()
    with row2_c2:
        if st.button("📦 Delivery", width="stretch"):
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
        analyze_clicked = st.button("Analyze Message", type="primary", width="stretch")
    with btn_col2:
        if st.button("Clear", width="stretch"):
            st.session_state.sms_text_input = ""
            st.session_state.last_result = None
            st.rerun()

    if analyze_clicked:
        cleaned_input = (sms_input or "").strip()
        if not cleaned_input:
            st.warning("Please enter an SMS message before analyzing.")
        else:
            start_perf = time.perf_counter()
            result = classify_message(
                bundle["vectorizer"],
                bundle["classifier"],
                cleaned_input,
                dataset=bundle["dataset"],
                dataset_map=bundle["dataset_map"],
            )
            elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 1)
            entry = {
                "id": str(uuid.uuid4()),
                "text": cleaned_input,
                "timestamp": time.strftime("%H:%M:%S"),
                "latency_ms": elapsed_ms,
                "result": result,
                "user_label": None,
            }
            st.session_state.session_checks.insert(0, entry)
            st.session_state.last_result = entry

    if st.session_state.last_result:
        res = st.session_state.last_result["result"]
        latency_val = st.session_state.last_result.get("latency_ms")

        gt_label, gt_source = resolve_ground_truth(
            st.session_state.last_result,
            bundle["dataset"],
            bundle["dataset_map"],
        )
        matched_in_dataset = gt_source == "dataset" and gt_label in ("ham", "spam")
        effective_label = gt_label if matched_in_dataset else res["label"]
        is_spam = effective_label == "spam"

        st.divider()
        res_col1, res_col2 = st.columns([1.3, 1], gap="medium")

        with res_col1:
            if matched_in_dataset:
                source_label = f"Dataset Match ({gt_label.upper()})"
                if is_spam:
                    st.error(f"### 🚨 Verdict: SPAM — {source_label}")
                else:
                    st.success(f"### ✅ Verdict: HAM — Legitimate — {source_label}")
                st.info(
                    f"📂 **Dataset Detection:** Found in dataset as **{gt_label.upper()}** "
                    f"(ML model prediction: **{res['label'].upper()}** at {res['confidence']}% confidence)."
                )
            else:
                if is_spam:
                    st.error(f"### 🚨 Verdict: SPAM ({res['confidence']}% confidence)")
                else:
                    st.success(f"### ✅ Verdict: HAM — Legitimate ({res['confidence']}% confidence)")
                st.caption("📂 **Dataset Check:** Not found in dataset; classified using Multinomial Naive Bayes.")

            if is_spam:
                st.markdown(
                    "**Advisory:** This message exhibits strong spam or phishing patterns. "
                    "Do not click links, reply, or share personal/financial credentials."
                )
            else:
                st.markdown(
                    "**Advisory:** This message appears legitimate based on learned linguistic patterns. "
                    "Still verify sensitive requests directly through official channels."
                )

            if not matched_in_dataset and res["confidence"] < 65.0:
                st.warning(
                    "**Low Confidence / Unsure:** Spam and Ham probabilities are relatively close for this message. "
                    "Treat this prediction with extra caution and verify the sender directly."
                )

            st.progress(min(100, max(0, int(round(res["confidence"])))))
            latency_text = f" | Inference Time: **{latency_val} ms**" if latency_val is not None else ""
            st.caption(
                f"Model Spam Prob: **{res['spam_prob']}%** | Model Ham Prob: **{res['ham_prob']}%**{latency_text}"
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
                st.dataframe(feat_df, hide_index=True, width="stretch")
            else:
                st.info("No known vocabulary features matched this text.")

    # Session Check History
    if st.session_state.session_checks:
        st.divider()
        hist_head_col, hist_btn_col = st.columns([3, 1])
        with hist_head_col:
            st.subheader(f"Session Check History ({len(st.session_state.session_checks)})")
        with hist_btn_col:
            if st.button("Clear History", width="stretch"):
                st.session_state.session_checks = []
                st.session_state.last_result = None
                st.rerun()

        for idx, item in enumerate(st.session_state.session_checks[:10]):
            r = item["result"]
            gt, src = resolve_ground_truth(item, bundle["dataset"], bundle["dataset_map"])
            effective_verdict = gt if (src == "dataset" and gt in ("ham", "spam")) else r["label"]
            badge = "🚨 SPAM" if effective_verdict == "spam" else "✅ HAM"
            gt_text = f" | Dataset: **{gt.upper()}**" if src == "dataset" and gt else (
                f" | Actual: **{gt.upper()}** ({src})" if gt else ""
            )
            with st.container(border=True):
                st.markdown(f"**{badge}** ({r['confidence']}%) · `{item['timestamp']}`{gt_text}")
                st.caption(item["text"][:180] + ("..." if len(item["text"]) > 180 else ""))

                if src != "dataset":
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Mark Ham", key=f"ham_{item['id']}_{idx}", width="stretch"):
                            item["user_label"] = "ham"
                            st.rerun()
                    with b2:
                        if st.button("Mark Spam", key=f"spam_{item['id']}_{idx}", width="stretch"):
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
    st.dataframe(comp_df, hide_index=True, width="stretch")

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
        st.dataframe(cm_df, width="stretch")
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
        st.dataframe(dist_df, hide_index=True, width="stretch")

        chart_df = pd.DataFrame(
            {"Dataset Messages": [ham_c, spam_c]},
            index=["Ham (Legitimate)", "Spam"],
        )
        st.bar_chart(chart_df, width="stretch")

    st.divider()
    st.subheader("Analyzed SMS Results (Line Chart & Matrix)")

    checks = list(reversed(st.session_state.session_checks))
    if not checks:
        st.info(
            "No SMS messages analyzed yet. Go to **Analyze SMS**, classify one or more messages, "
            "and return here to view the probability line chart and results matrix."
        )
    else:
        trend_rows = []
        table_rows = []
        for idx, item in enumerate(checks, start=1):
            r = item["result"]
            gt, src = resolve_ground_truth(item, bundle["dataset"], bundle["dataset_map"])
            effective_label = gt if (src == "dataset" and gt in ("ham", "spam")) else r["label"]
            verdict = "SPAM" if effective_label == "spam" else "HAM"
            actual_label = gt.upper() if gt else "Unlabeled"

            check_label = f"#{idx} ({item['timestamp']})"
            trend_rows.append(
                {
                    "Check": check_label,
                    "Spam Prob (%)": float(r["spam_prob"]),
                    "Ham Prob (%)": float(r["ham_prob"]),
                }
            )
            table_rows.append(
                {
                    "Check #": idx,
                    "Time": item["timestamp"],
                    "Result": verdict,
                    "Confidence (%)": r["confidence"],
                    "Spam Prob (%)": r["spam_prob"],
                    "Ham Prob (%)": r["ham_prob"],
                    "Actual / Feedback": f"{actual_label} ({src})" if gt else "—",
                    "SMS Preview": item["text"][:80] + ("..." if len(item["text"]) > 80 else ""),
                }
            )

        trend_df = pd.DataFrame(trend_rows).set_index("Check")
        st.markdown("#### Spam vs. Ham Probability Trend Across Analyzed SMS")
        st.line_chart(trend_df, width="stretch")

        st.markdown("#### Analyzed SMS Classification Table")
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

        st.markdown("#### Analyzed SMS Verdict & Feedback Matrix")
        labeled_items = []
        for item in checks:
            gt, src = resolve_ground_truth(item, bundle["dataset"], bundle["dataset_map"])
            if gt in ("ham", "spam"):
                pred_label = gt if src == "dataset" else item["result"]["label"]
                labeled_items.append((gt, pred_label))

        if labeled_items:
            matrix_df = pd.DataFrame(
                {
                    "Pred: Ham": [
                        sum(1 for a, p in labeled_items if a == "ham" and p == "ham"),
                        sum(1 for a, p in labeled_items if a == "spam" and p == "ham"),
                    ],
                    "Pred: Spam": [
                        sum(1 for a, p in labeled_items if a == "ham" and p == "spam"),
                        sum(1 for a, p in labeled_items if a == "spam" and p == "spam"),
                    ],
                },
                index=["Actual/User: Ham", "Actual/User: Spam"],
            )
            st.dataframe(matrix_df, width="stretch")
            st.caption(
                f"Matrix built from {len(labeled_items)} analyzed message(s) with dataset ground truth or manual Mark Ham/Spam feedback."
            )
        else:
            ham_count = sum(1 for item in checks if item["result"]["label"] == "ham")
            spam_count = sum(1 for item in checks if item["result"]["label"] == "spam")
            verdict_matrix_df = pd.DataFrame(
                {
                    "Count": [ham_count, spam_count],
                    "Share (%)": [
                        f"{(ham_count / len(checks) * 100):.1f}%",
                        f"{(spam_count / len(checks) * 100):.1f}%",
                    ],
                },
                index=["Result: HAM", "Result: SPAM"],
            )
            st.dataframe(verdict_matrix_df, width="stretch")
            st.caption(
                "Tip: Use **Mark Ham** or **Mark Spam** in session history (or test dataset messages) to populate a full Actual vs. Predicted matrix."
            )

# ==========================================
# TAB 3: METHODOLOGY & TEAM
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
    st.dataframe(team_df, hide_index=True, width="stretch")

# ==========================================
# FOOTER
# ==========================================
st.markdown(
    """
    <footer class="app-footer">
        <div>
            <strong>Data Sources:</strong>
            <a href="https://archive.ics.uci.edu/ml/datasets/sms+spam+collection" target="_blank" rel="noopener noreferrer">UCI SMS Spam Collection</a>
            &nbsp;|&nbsp;
            <a href="https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset" target="_blank" rel="noopener noreferrer">Kaggle SMS Spam Collection Dataset</a>
        </div>
        <div>© 2026 SPAMSHIELD. All rights reserved.</div>
    </footer>
    """,
    unsafe_allow_html=True,
)