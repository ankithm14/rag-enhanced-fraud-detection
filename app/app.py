
import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

LIGHTGBM_METRICS = (
    ROOT / "results" / "compare_30min_v2"
    / "selected_model_test_metrics.json"
)

LIGHTGBM_PREDICTIONS = (
    ROOT / "results" / "compare_30min_v2"
    / "selected_model_test_predictions.csv"
)

STANDARD_RAG = (
    ROOT / "results" / "rag_test"
    / "standard_rag_test2000.csv"
)

CLASS_AWARE_RAG = (
    ROOT / "results" / "rag_test"
    / "class_aware_rag_test2000.csv"
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="FraudLens AI",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&display=swap'
    );

    html, body, .stApp {
        font-family: 'Geist', sans-serif !important;
    }

    .stApp {
        background: #F8FAFC;
        color: #334155;
    }

    .block-container {
        padding-top: 6rem;
        padding-bottom: 3rem;
        max-width: 1420px;
    }

    .app-header {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 72px;
        background: #FFFFFF;
        border-bottom: 1px solid #E5E7EB;
        display: flex;
        align-items: center;
        padding-left: max(
            calc((100vw - 1420px) / 2),
            32px
        );
        z-index: 999999;
    }

    .app-header-title {
        display: flex;
        align-items: center;
        gap: 10px;
        font-family: 'Geist', sans-serif !important;
        font-size: 26px;
        font-weight: 600;
        color: #111827;
        letter-spacing: -0.4px;
    }

    .app-header-icon {
        font-size: 27px;
        line-height: 1;
    }

    h1, h2, h3 {
        font-family: 'Geist', sans-serif !important;
        color: #111827 !important;
        letter-spacing: -0.3px;
    }

    h1 {
        font-size: 32px !important;
        font-weight: 600 !important;
    }

    h2 {
        font-size: 24px !important;
        font-weight: 600 !important;
    }

    h3 {
        font-size: 18px !important;
        font-weight: 600 !important;
    }

    p {
        font-family: 'Geist', sans-serif !important;
        font-size: 15px;
        line-height: 1.5;
        color: #334155;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px 20px 18px;
    }

    [data-testid="stMetricLabel"] {
        font-family: 'Geist', sans-serif !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        color: #64748B !important;
    }

    [data-testid="stMetricValue"] {
        font-family: 'Geist', sans-serif !important;
        font-size: 27px !important;
        font-weight: 600 !important;
        color: #1E293B !important;
    }

    [data-testid="stWidgetLabel"] p {
        font-family: 'Geist', sans-serif !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        color: #334155 !important;
    }

    [data-baseweb="select"] * {
        font-family: 'Geist', sans-serif !important;
        font-size: 14px !important;
    }

    .stButton button {
        font-family: 'Geist', sans-serif !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        border-radius: 8px;
    }

    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    [data-testid="stAlert"] p {
        font-size: 14px !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stDataFrame"] * {
        font-family: 'Geist', sans-serif !important;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
    }

    button[data-baseweb="tab"] {
        font-family: 'Geist', sans-serif !important;
        font-weight: 500 !important;
        color: #64748B;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #111827 !important;
    }

    hr {
        border-color: #E2E8F0 !important;
    }

    .app-footer {
        color: #64748B;
        font-size: 12px;
        text-align: center;
        padding: 12px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FIXED HEADER
# ============================================================

st.markdown(
    """
    <div class="app-header">
        <div class="app-header-title">
            <span class="app-header-icon">🔎</span>
            <span>FraudLens AI</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD EXPERIMENT RESULTS
# ============================================================

@st.cache_data
def load_data():
    required_files = [
        LIGHTGBM_METRICS,
        LIGHTGBM_PREDICTIONS,
        STANDARD_RAG,
        CLASS_AWARE_RAG,
    ]

    missing = [str(p) for p in required_files if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing project files:\n" + "\n".join(missing)
        )

    with open(LIGHTGBM_METRICS, encoding="utf-8") as file:
        metrics = json.load(file)

    lightgbm = pd.read_csv(LIGHTGBM_PREDICTIONS)
    standard = pd.read_csv(STANDARD_RAG)
    class_aware = pd.read_csv(CLASS_AWARE_RAG)

    return metrics, lightgbm, standard, class_aware


try:
    metrics, lightgbm, standard, class_aware = load_data()
except Exception as exc:
    st.error(f"Could not load project results: {exc}")
    st.caption(f"Project root: {ROOT}")
    st.stop()


# ============================================================
# METRIC CALCULATIONS
# ============================================================

def calculate_metrics(df):
    valid = df[df["prediction"].isin([0, 1])].copy()

    if valid.empty:
        return {}

    actual = valid["actual"].astype(int)
    predicted = valid["prediction"].astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "Rows": len(valid),
        "Accuracy": (tp + tn) / len(valid),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "True positives": tp,
        "False positives": fp,
        "False negatives": fn,
        "True negatives": tn,
        "Mean latency (s)": valid["latency_seconds"].mean(),
    }


def parse_json_list(value):
    try:
        parsed = json.loads(value) if isinstance(value, str) else []
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def evidence_stats(df):
    evidence = df["evidence"].apply(parse_json_list)
    nonempty = evidence.apply(lambda items: len(items) > 0)

    return {
        "Non-empty evidence": int(nonempty.sum()),
        "Empty evidence": int((~nonempty).sum()),
        "Non-empty rate": float(nonempty.mean()),
        "Mean evidence characters": float(
            evidence.apply(
                lambda items: sum(len(str(item)) for item in items)
            ).mean()
        ),
    }


standard_metrics = calculate_metrics(standard)
class_metrics = calculate_metrics(class_aware)

standard_evidence = evidence_stats(standard)
class_evidence = evidence_stats(class_aware)


# ============================================================
# INTRODUCTION
# ============================================================

st.markdown("## RAG-Enhanced Financial Fraud Detection")

st.caption(
    "Historical evidence retrieval · Fraud classification · "
    "Explanation analysis"
)

st.warning(
    "Research prototype only. Results are experimental and "
    "must not be used for real financial decisions."
)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "Overview",
    "Inspect RAG Predictions",
    "Dataset & Limitations",
])


# ============================================================
# TAB 1 — OVERVIEW
# ============================================================

with tab1:
    st.markdown("### Model Performance Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "LightGBM ROC-AUC",
            f'{metrics["test_roc_auc"]:.4f}',
        )

    with col2:
        st.metric(
            "LightGBM PR-AUC",
            f'{metrics["test_pr_auc"]:.4f}',
        )

    with col3:
        st.metric("Features", metrics["feature_count"])

    st.divider()

    st.markdown("### Classification Performance")

    comparison = pd.DataFrame([
        {
            "Method": "LightGBM",
            "Evaluation size": len(lightgbm),
            "ROC-AUC": metrics["test_roc_auc"],
            "PR-AUC": metrics["test_pr_auc"],
            "Precision": 0.560635,
            "Recall": 0.377879,
            "F1-score": 0.451463,
        },
        {
            "Method": "Standard RAG",
            "Evaluation size": len(standard),
            "ROC-AUC": None,
            "PR-AUC": None,
            "Precision": standard_metrics.get("Precision"),
            "Recall": standard_metrics.get("Recall"),
            "F1-score": standard_metrics.get("F1-score"),
        },
        {
            "Method": "Class-aware RAG",
            "Evaluation size": len(class_aware),
            "ROC-AUC": None,
            "PR-AUC": None,
            "Precision": class_metrics.get("Precision"),
            "Recall": class_metrics.get("Recall"),
            "F1-score": class_metrics.get("F1-score"),
        },
    ])

    # Replace missing ROC-AUC and PR-AUC with readable text.
    display_comparison = comparison.copy()

    for column in ["ROC-AUC", "PR-AUC"]:
        display_comparison[column] = display_comparison[column].apply(
            lambda value: (
                f"{value:.4f}" if pd.notna(value)
                else "Not evaluated"
            )
        )

    st.dataframe(
        display_comparison.style.format(
            {
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-score": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "**Interpretation:** Class-aware RAG detects a larger share "
        "of fraud cases in this sample but produces substantially "
        "more false alarms. Standard RAG has higher precision and "
        "F1-score. These experimental results do not establish that "
        "RAG outperforms the conventional LightGBM baseline."
    )

    st.caption(
        "Evaluation sizes differ: LightGBM uses the full test set, "
        "whereas both RAG methods use a 2,000-transaction sample. "
        "ROC-AUC and PR-AUC have not been calculated for RAG."
    )

    st.divider()

    st.markdown("### Fraud Detection Trade-off")

    recall_col, fp_col = st.columns(2)

    with recall_col:
        st.markdown("#### Fraud Recall")

        recall_chart = pd.DataFrame({
            "Method": ["Standard RAG", "Class-aware RAG"],
            "Fraud recall": [
                standard_metrics.get("Recall", 0),
                class_metrics.get("Recall", 0),
            ],
        }).set_index("Method")

        st.bar_chart(recall_chart)

    with fp_col:
        st.markdown("#### False Positives")

        fp_chart = pd.DataFrame({
            "Method": ["Standard RAG", "Class-aware RAG"],
            "False positives": [
                standard_metrics.get("False positives", 0),
                class_metrics.get("False positives", 0),
            ],
        }).set_index("Method")

        st.bar_chart(fp_chart)

    st.markdown("### Confusion Matrix Summary")

    confusion = pd.DataFrame([
        {
            "Method": "Standard RAG",
            "True positives": standard_metrics.get("True positives", 0),
            "False positives": standard_metrics.get("False positives", 0),
            "False negatives": standard_metrics.get("False negatives", 0),
            "True negatives": standard_metrics.get("True negatives", 0),
        },
        {
            "Method": "Class-aware RAG",
            "True positives": class_metrics.get("True positives", 0),
            "False positives": class_metrics.get("False positives", 0),
            "False negatives": class_metrics.get("False negatives", 0),
            "True negatives": class_metrics.get("True negatives", 0),
        },
    ])

    st.dataframe(
        confusion,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.markdown("### Explanation Completeness")

    evidence_comparison = pd.DataFrame([
        {
            "Method": "Standard RAG",
            "Non-empty evidence": standard_evidence["Non-empty evidence"],
            "Empty evidence": standard_evidence["Empty evidence"],
            "Non-empty rate": standard_evidence["Non-empty rate"],
            "Mean evidence characters": round(
                standard_evidence["Mean evidence characters"], 1
            ),
        },
        {
            "Method": "Class-aware RAG",
            "Non-empty evidence": class_evidence["Non-empty evidence"],
            "Empty evidence": class_evidence["Empty evidence"],
            "Non-empty rate": class_evidence["Non-empty rate"],
            "Mean evidence characters": round(
                class_evidence["Mean evidence characters"], 1
            ),
        },
    ])

    st.dataframe(
        evidence_comparison.style.format({
            "Non-empty rate": "{:.2%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    evidence_chart = pd.DataFrame({
        "Method": ["Standard RAG", "Class-aware RAG"],
        "Non-empty evidence rate": [
            standard_evidence["Non-empty rate"],
            class_evidence["Non-empty rate"],
        ],
    }).set_index("Method")

    st.bar_chart(evidence_chart)

    st.caption(
        "Evidence completeness measures whether evidence was returned. "
        "It does not establish explanation correctness or faithfulness."
    )


# ============================================================
# TAB 2 — INSPECT RAG PREDICTIONS
# ============================================================

with tab2:
    st.markdown("### Inspect Saved Predictions")

    st.caption(
        "Browse existing experiment outputs. Changing the sample "
        "index does not trigger a new model prediction."
    )

    method = st.selectbox(
        "Retrieval method",
        ["Standard RAG", "Class-aware RAG"],
    )

    data = standard if method == "Standard RAG" else class_aware

    row_index = st.number_input(
        "Transaction sample index",
        min_value=0,
        max_value=len(data) - 1,
        value=0,
        step=1,
    )

    row = data.iloc[int(row_index)]

    actual = int(row["actual"])
    prediction = int(row["prediction"])

    actual_col, prediction_col, latency_col = st.columns(3)

    with actual_col:
        st.metric(
            "Actual Label",
            "Fraud" if actual == 1 else "Legitimate",
        )

    with prediction_col:
        if prediction == 1:
            predicted_label = "Fraud"
        elif prediction == 0:
            predicted_label = "Legitimate"
        else:
            predicted_label = "Invalid prediction"

        st.metric("Predicted Label", predicted_label)

    with latency_col:
        st.metric(
            "Response Latency",
            f'{row["latency_seconds"]:.2f} s',
        )

    if prediction == -1:
        st.warning("The model response was invalid.")
    elif prediction != actual:
        st.error("Prediction does not match the actual label.")
    else:
        st.success("Prediction matches the actual label.")

    st.divider()

    st.markdown("#### Generated Evidence")

    evidence = parse_json_list(row["evidence"])

    if evidence:
        for item in evidence:
            st.markdown(
                f"""
                <div style="
                    background: #FFFFFF;
                    border: 1px solid #E2E8F0;
                    border-radius: 10px;
                    padding: 14px 16px;
                    margin-bottom: 10px;
                    color: #334155;
                    line-height: 1.6;
                ">
                    {str(item)}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("The model returned no evidence items.")

    st.markdown("#### Reported Limitations")

    limitations = parse_json_list(row["limitations"])

    if limitations:
        for item in limitations:
            st.markdown(f"- {item}")
    else:
        st.write("No limitations were returned.")

    if "error" in row.index and pd.notna(row["error"]):
        if str(row["error"]).strip():
            with st.expander("Technical details"):
                st.code(str(row["error"]))

    st.caption(
        "Generated explanations have not been independently verified "
        "for factual correctness."
    )


# ============================================================
# TAB 3 — DATASET AND LIMITATIONS
# ============================================================

with tab3:
    st.markdown("### Dataset & Experimental Setup")

    st.markdown("""
    #### Conventional baseline

    - Model: LightGBM
    - Features: 49 transaction and temporal features
    - Evaluation set: 88,581 transactions
    - Metrics: ROC-AUC, PR-AUC, precision, recall, and F1-score

    #### RAG methods

    - Standard RAG retrieves six nearest historical examples.
    - Class-aware RAG attempts to retrieve examples from both classes.
    - Historical retrieval examples come from the training data.
    - Both RAG methods were evaluated on the same 2,000-row sample.

    #### Limitations

    - The RAG evaluation sample contains 70 fraud and 1,930 legitimate transactions.
    - ROC-AUC and PR-AUC have not been measured for the RAG methods.
    - Explanation faithfulness has not been formally evaluated.
    - Test results have been examined during development.
    - The evaluation sample is too small to establish production readiness.
    - This application is a research prototype, not a production fraud system.
    """)

    st.divider()

    st.markdown("### Evaluation Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.metric("LightGBM Test Rows", f"{len(lightgbm):,}")

    with summary_col2:
        st.metric("Standard RAG Rows", f"{len(standard):,}")

    with summary_col3:
        st.metric("Class-aware RAG Rows", f"{len(class_aware):,}")

    st.markdown("### Project Files")

    st.code(
        f"Project root: {ROOT}\n"
        f"LightGBM predictions: "
        f"{LIGHTGBM_PREDICTIONS.relative_to(ROOT)}\n"
        f"Standard RAG: {STANDARD_RAG.relative_to(ROOT)}\n"
        f"Class-aware RAG: {CLASS_AWARE_RAG.relative_to(ROOT)}",
        language="text",
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="app-footer">
        FraudLens AI · Academic Research Prototype ·
        RAG-Enhanced Financial Fraud Detection
    </div>
    """,
    unsafe_allow_html=True,
)
