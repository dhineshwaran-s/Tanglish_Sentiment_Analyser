"""
Interactive Frontend App for Tanglish Sentiment & Context Analyser.
Run with: streamlit run app.py
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from train import DEFAULT_DATA_PATH, DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, train_and_save
from util import analyze_tanglish, load_model_bundle

# If launched directly with `python app.py`, automatically start Streamlit server
if __name__ == "__main__" and not st.runtime.exists():
    subprocess.run([sys.executable, "-m", "streamlit", "run", __file__], check=False)
    sys.exit(0)


st.set_page_config(
    page_title="Tanglish Sentiment & Context Analyser",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Royal Obsidian & Molten Gold Environment */
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 15% 10%, rgba(251, 191, 36, 0.12) 0%, transparent 42%),
            radial-gradient(circle at 88% 18%, rgba(217, 119, 6, 0.11) 0%, transparent 38%),
            radial-gradient(circle at 50% 92%, rgba(245, 158, 11, 0.08) 0%, transparent 45%),
            linear-gradient(180deg, #090806 0%, #100d08 55%, #090806 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #120f09 0%, #1a150c 100%);
        border-right: 1px solid rgba(251, 191, 36, 0.22);
    }
    [data-testid="stHeader"] {
        background: rgba(9, 8, 6, 0.72);
        backdrop-filter: blur(10px);
    }

    @keyframes goldShimmer {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .hero-banner {
        position: relative;
        background: linear-gradient(135deg, rgba(24, 19, 11, 0.95) 0%, rgba(45, 33, 12, 0.9) 55%, rgba(28, 21, 9, 0.96) 100%);
        border: 1px solid rgba(251, 191, 36, 0.45);
        border-radius: 18px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.35rem;
        color: #fef3c7;
        box-shadow:
            0 10px 34px rgba(0, 0, 0, 0.55),
            0 0 28px rgba(245, 158, 11, 0.16),
            inset 0 1px 0 rgba(254, 240, 138, 0.28);
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        background: linear-gradient(90deg, #fef08a, #fbbf24, #d97706, #fde68a, #f59e0b);
        background-size: 220% auto;
        animation: goldShimmer 6s ease-in-out infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        color: #e7d7b1;
        font-size: 0.98rem;
        margin: 0;
    }
    .verdict-card {
        border-radius: 16px;
        padding: 1.3rem 1.45rem;
        border: 1px solid rgba(251, 191, 36, 0.32);
        background: rgba(20, 16, 10, 0.8);
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(253, 230, 138, 0.14);
        height: 100%;
    }
    .verdict-pos {
        border-left: 6px solid #34d399;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(24, 19, 10, 0.88));
    }
    .verdict-neg {
        border-left: 6px solid #f87171;
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.14), rgba(24, 19, 10, 0.88));
    }
    .context-card {
        border-radius: 16px;
        padding: 1.3rem 1.45rem;
        border: 1px solid rgba(251, 191, 36, 0.45);
        border-left: 6px solid #f59e0b;
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(20, 16, 10, 0.9));
        box-shadow: 0 6px 24px rgba(245, 158, 11, 0.12), inset 0 1px 0 rgba(254, 240, 138, 0.2);
        height: 100%;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .badge-pos { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid #10b981; }
    .badge-neg { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid #ef4444; }
    .badge-ctx { background: rgba(251, 191, 36, 0.16); color: #fde68a; border: 1px solid rgba(245, 158, 11, 0.65); }
    .badge-intent { background: linear-gradient(90deg, rgba(245, 158, 11, 0.24), rgba(217, 119, 6, 0.24)); color: #fef08a; border: 1px solid #fbbf24; }

    /* Golden styling for Streamlit buttons, tabs, and metrics */
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px !important;
        border: 1px solid rgba(251, 191, 36, 0.35) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        border-color: #fbbf24 !important;
        box-shadow: 0 0 16px rgba(251, 191, 36, 0.28) !important;
        transform: translateY(-1px);
    }
    button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%) !important;
        color: #140e05 !important;
        font-weight: 800 !important;
        border: 1px solid #fde68a !important;
        box-shadow: 0 4px 18px rgba(245, 158, 11, 0.35) !important;
    }
    [data-testid="stMetric"] {
        background: rgba(24, 19, 11, 0.72);
        border: 1px solid rgba(251, 191, 36, 0.25);
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }
    [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(251, 191, 36, 0.22);
    }
    [data-baseweb="tab"][aria-selected="true"] {
        color: #fde68a !important;
    }

    .token-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.65rem;
        margin-bottom: 0.8rem;
    }
    .tok-chip {
        display: inline-flex;
        flex-direction: column;
        align-items: center;
        padding: 0.38rem 0.7rem;
        border-radius: 10px;
        font-size: 0.88rem;
        font-weight: 600;
        border: 1px solid transparent;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }
    .tok-role {
        font-size: 0.65rem;
        font-weight: 600;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .role-positive { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.55); }
    .role-negative { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border-color: rgba(239, 68, 68, 0.55); }
    .role-negation { background: rgba(249, 115, 22, 0.22); color: #fdba74; border-color: rgba(249, 115, 22, 0.65); }
    .role-negated_positive { background: rgba(220, 38, 38, 0.25); color: #fecaca; border-color: rgba(248, 113, 113, 0.7); }
    .role-negated_negative { background: rgba(20, 184, 166, 0.2); color: #5eead4; border-color: rgba(20, 184, 166, 0.6); }
    .role-intensifier { background: rgba(251, 191, 36, 0.22); color: #fef08a; border-color: rgba(251, 191, 36, 0.75); }
    .role-context { background: rgba(217, 119, 6, 0.22); color: #fde68a; border-color: rgba(245, 158, 11, 0.6); }
    .role-contrast { background: rgba(192, 132, 252, 0.2); color: #e9d5ff; border-color: rgba(192, 132, 252, 0.55); }
    .role-particle { background: rgba(168, 162, 158, 0.16); color: #e7e5e4; border-color: rgba(214, 211, 209, 0.3); }
    .role-neutral { background: rgba(68, 64, 60, 0.32); color: #f5f5f4; border-color: rgba(168, 162, 158, 0.3); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


SAMPLE_PRESETS: List[Dict[str, str]] = [
    {"label": "🎬 Padam semma mass da", "text": "padam semma mass da"},
    {"label": "🔥 Climax goosebumps da", "text": "climax goosebumps da"},
    {"label": "💸 Paisa waste", "text": "paisa waste"},
    {"label": "🚫 Story illa acting illa", "text": "story illa acting illa"},
    {"label": "🔄 Mokka illa nalla irukku", "text": "mokka illa nalla irukku"},
    {"label": "🍛 Biryani semmaiya iruku", "text": "biryani taste semmaiya iruku"},
    {"label": "📱 App hang aaguthu", "text": "app hang aaguthu romba kaduppu"},
    {"label": "⚖️ Trailer mass but padam mokka", "text": "trailer nalla irundhuchu but padam mokka"},
]


@st.cache_resource
def get_model_bundle() -> Dict[str, Any]:
    """Load model bundle, training automatically if not yet generated."""
    if not os.path.exists(DEFAULT_MODEL_PATH):
        train_and_save()
    return load_model_bundle(DEFAULT_MODEL_PATH)


def load_metrics() -> Dict[str, Any]:
    """Load training benchmark metrics JSON."""
    if not os.path.exists(DEFAULT_METRICS_PATH):
        train_and_save()
    with open(DEFAULT_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def render_token_chips(token_analysis: List[Dict[str, str]]) -> str:
    """Build HTML for color-coded linguistic token chips."""
    role_labels = {
        "positive": "POS",
        "negative": "NEG",
        "negation": "NEGATOR",
        "negated_positive": "FLIP→NEG",
        "negated_negative": "FLIP→POS",
        "intensifier": "BOOST",
        "context": "CONTEXT",
        "contrast": "SHIFT",
        "particle": "SLANG",
        "neutral": "WORD",
    }
    chips = []
    for item in token_analysis:
        tok = html.escape(item["token"])
        role = item["role"]
        note = html.escape(item["note"])
        tag = role_labels.get(role, "WORD")
        chips.append(
            f'<span class="tok-chip role-{role}" title="{note}">'
            f'<span>{tok}</span><span class="tok-role">{tag}</span></span>'
        )
    return f'<div class="token-wrap">{"".join(chips)}</div>'


def render_analysis_result(result: Dict[str, Any]) -> None:
    """Display sentiment prediction, user context, intent, and linguistic X-ray."""
    is_pos = result["label"] == "positive"
    verdict_cls = "verdict-pos" if is_pos else "verdict-neg"
    badge_cls = "badge-pos" if is_pos else "badge-neg"
    emoji = "😊" if is_pos else "😞"

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown(
            f"""
            <div class="verdict-card {verdict_cls}">
                <div style="font-size:0.82rem; color:#d6c394; text-transform:uppercase; font-weight:700; letter-spacing:0.05em;">
                    Predicted Sentiment
                </div>
                <div style="font-size:1.85rem; font-weight:800; margin:0.3rem 0; color:#fef3c7;">
                    {emoji} {result['label'].upper()}
                </div>
                <span class="badge {badge_cls}">{html.escape(result['sentiment_strength'])}</span>
                <span class="badge badge-ctx">Confidence: {result['confidence']:.1f}%</span>
                <div style="margin-top:0.85rem; font-size:0.88rem; color:#e7d7b1;">
                    Positive Score: <b>{result['prob_positive']:.1f}%</b> &nbsp;|&nbsp;
                    Negative Score: <b>{result['prob_negative']:.1f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(result["prob_positive"] / 100.0, 0.0), 1.0))

    with col2:
        ctx_kw = ", ".join(result["context_keywords"]) if result["context_keywords"] else "General cues"
        st.markdown(
            f"""
            <div class="context-card">
                <div style="font-size:0.82rem; color:#d6c394; text-transform:uppercase; font-weight:700; letter-spacing:0.05em;">
                    Detected Context & User Intent
                </div>
                <div style="font-size:1.35rem; font-weight:800; margin:0.35rem 0; color:#fef08a;">
                    {result['context_icon']} {html.escape(result['context_domain'])}
                </div>
                <span class="badge badge-intent">Intent: {html.escape(result['user_intent'])}</span>
                <span class="badge badge-ctx">Cues: {html.escape(ctx_kw)}</span>
                <p style="margin-top:0.7rem; margin-bottom:0; font-size:0.94rem; color:#fef3c7; line-height:1.5;">
                    <b>What the user is trying to convey:</b><br/>
                    {html.escape(result['conveyed_summary'])}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 🔍 Tanglish Linguistic X-Ray (Word-by-Word Breakdown)")
    st.markdown(render_token_chips(result["token_analysis"]), unsafe_allow_html=True)

    with st.expander("See NLP Normalization & Negation Tagging Details"):
        c1, c2 = st.columns(2)
        c1.markdown("**Normalized Tanglish Text**")
        c1.code(result["normalized_text"] or "(empty)", language="text")
        c2.markdown("**Negation-Tagged Pipeline Input**")
        c2.code(result["negation_tagged_text"] or "(empty)", language="text")


def main() -> None:
    model_bundle = get_model_bundle()
    metrics = load_metrics()

    # Hero Header
    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">🎯 Tanglish Sentiment & Context Analyser</h1>
            <p class="hero-sub">
                Tamil + English (Tanglish) Code-Mixed NLP Engine — predicts <b>Positive / Negative</b> sentiment,
                detects the <b>user's context</b>, and explains <b>what the user is trying to convey</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("🧠 Model Status")
        bm = metrics["best_metrics"]
        st.success(f"Active Model: **{metrics['best_model']}**")
        m1, m2 = st.columns(2)
        m1.metric("5-Fold CV F1", f"{bm['cv_f1']}%")
        m2.metric("Holdout Acc", f"{bm['holdout_accuracy']}%")
        st.caption(f"Trained on **{metrics['dataset_size']}** Tanglish samples")

        st.divider()
        st.subheader("🧩 Unique Tanglish NLP Features")
        st.markdown(
            """
            - **Spelling Normalization**: `sema` → `semma`, `iruku` → `irukku`, `mokkai` → `mokka`
            - **Tamil Post-Negation**: Detects `story illa`, `nalla illa`, `mokka illa`
            - **Character N-grams (3–5)**: Captures unseen Tanglish suffixes (`-iruku`, `-uthu`, `-ana`)
            - **Context & Intent Layer**: Identifies movie, food, product, tech, or service intent
            """
        )

    tab_live, tab_batch, tab_insights, tab_dataset = st.tabs(
        [
            "💬 Live Analyser",
            "📄 Batch & CSV Analyser",
            "📊 NLP Model Insights",
            "🗂️ Dataset & Retrain",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE ANALYSER
    # ------------------------------------------------------------------
    with tab_live:
        if "tanglish_input" not in st.session_state:
            st.session_state["tanglish_input"] = "padam semma mass da"

        st.markdown("**Quick-Try Tanglish Examples** *(click any chip to test)*:")
        cols = st.columns(4)
        for idx, preset in enumerate(SAMPLE_PRESETS):
            with cols[idx % 4]:
                if st.button(preset["label"], key=f"preset_{idx}", width="stretch"):
                    st.session_state["tanglish_input"] = preset["text"]

        with st.form("live_predict_form"):
            user_text = st.text_area(
                "Enter Tanglish words or sentence:",
                key="tanglish_input",
                height=100,
                placeholder="Example: padam semma mass da / story illa acting illa / biryani taste super ah iruku...",
            )
            submitted = st.form_submit_button("🚀 Analyse Sentiment & Context", type="primary", width="stretch")

        if submitted or (user_text and user_text.strip()):
            if not user_text.strip():
                st.warning("Please enter a Tanglish word or sentence to analyse.")
            else:
                res = analyze_tanglish(user_text, model_bundle)
                render_analysis_result(res)

    # ------------------------------------------------------------------
    # TAB 2: BATCH & CSV ANALYSER
    # ------------------------------------------------------------------
    with tab_batch:
        st.markdown("Analyse multiple Tanglish sentences at once by pasting lines or uploading a CSV with a `text` column.")
        b_col1, b_col2 = st.columns([1.2, 1])

        with b_col1:
            batch_lines = st.text_area(
                "Paste Tanglish sentences (one per line):",
                value=(
                    "padam semma mass da\n"
                    "story illa acting illa\n"
                    "biryani taste semmaiya iruku\n"
                    "app hang aaguthu romba kaduppu\n"
                    "mokka illa nalla irukku"
                ),
                height=160,
            )
        with b_col2:
            uploaded_csv = st.file_uploader("Or upload a CSV file (`text` column required)", type=["csv"])
            st.info("Tip: You can download the full predictions including Sentiment, Confidence, Context, and User Intent as CSV.")

        if st.button("⚡ Run Batch Analysis", type="primary"):
            texts: List[str] = []
            if uploaded_csv is not None:
                up_df = pd.read_csv(uploaded_csv)
                if "text" not in up_df.columns:
                    st.error("Uploaded CSV must contain a `text` column.")
                else:
                    texts = [str(x).strip() for x in up_df["text"].dropna().tolist() if str(x).strip()]
            else:
                texts = [line.strip() for line in batch_lines.splitlines() if line.strip()]

            if not texts:
                st.warning("No valid Tanglish texts found to analyse.")
            else:
                rows = []
                for t in texts:
                    r = analyze_tanglish(t, model_bundle)
                    rows.append({
                        "Text": r["text"],
                        "Sentiment": r["label"].upper(),
                        "Confidence (%)": r["confidence"],
                        "Strength": r["sentiment_strength"],
                        "Context": f"{r['context_icon']} {r['context_domain']}",
                        "User Intent": r["user_intent"],
                        "Conveyed Meaning": r["conveyed_summary"],
                    })
                res_df = pd.DataFrame(rows)

                pos_cnt = int((res_df["Sentiment"] == "POSITIVE").sum())
                neg_cnt = int((res_df["Sentiment"] == "NEGATIVE").sum())
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Analysed", len(res_df))
                k2.metric("Positive", f"{pos_cnt} ({pos_cnt * 100 / len(res_df):.1f}%)")
                k3.metric("Negative", f"{neg_cnt} ({neg_cnt * 100 / len(res_df):.1f}%)")
                k4.metric("Top Context", res_df["Context"].mode()[0])

                st.dataframe(res_df, width="stretch", hide_index=True)

                chart_df = res_df["Sentiment"].value_counts().reset_index()
                chart_df.columns = ["Sentiment", "Count"]
                bar = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Sentiment:N", title="Predicted Sentiment"),
                        y=alt.Y("Count:Q", title="Sentences"),
                        color=alt.Color(
                            "Sentiment:N",
                            scale=alt.Scale(domain=["POSITIVE", "NEGATIVE"], range=["#10b981", "#ef4444"]),
                            legend=None,
                        ),
                    )
                    .properties(height=240)
                )
                st.altair_chart(bar, width="stretch")

                csv_bytes = res_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Batch Results CSV",
                    data=csv_bytes,
                    file_name="tanglish_predictions.csv",
                    mime="text/csv",
                )

    # ------------------------------------------------------------------
    # TAB 3: NLP MODEL INSIGHTS
    # ------------------------------------------------------------------
    with tab_insights:
        st.subheader("Model Benchmark Comparison")
        bench_df = pd.DataFrame(metrics["benchmarks"])
        st.dataframe(bench_df, width="stretch", hide_index=True)

        bench_chart = (
            alt.Chart(bench_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                y=alt.Y("model:N", sort="-x", title="Model"),
                x=alt.X("cv_f1:Q", title="5-Fold CV Weighted F1 (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("cv_f1:Q", scale=alt.Scale(scheme="goldorange"), legend=None),
                tooltip=["model", "cv_f1", "cv_accuracy", "holdout_f1", "holdout_accuracy"],
            )
            .properties(height=220)
        )
        st.altair_chart(bench_chart, width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Holdout Confusion Matrix")
            cm = metrics["best_metrics"]["confusion_matrix"]
            cm_df = pd.DataFrame(
                [
                    {"Actual": "Positive", "Predicted": "Positive", "Count": cm[0][0]},
                    {"Actual": "Positive", "Predicted": "Negative", "Count": cm[0][1]},
                    {"Actual": "Negative", "Predicted": "Positive", "Count": cm[1][0]},
                    {"Actual": "Negative", "Predicted": "Negative", "Count": cm[1][1]},
                ]
            )
            heat = (
                alt.Chart(cm_df)
                .mark_rect()
                .encode(
                    x="Predicted:N",
                    y="Actual:N",
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme="goldorange")),
                    tooltip=["Actual", "Predicted", "Count"],
                )
                .properties(height=240)
            )
            text_layer = heat.mark_text(baseline="middle", fontSize=18, fontWeight="bold").encode(
                text="Count:Q",
                color=alt.value("#ffffff"),
            )
            st.altair_chart(heat + text_layer, width="stretch")

        with c_right:
            st.subheader("Top Influential Tanglish Cues")
            top_feats = metrics.get("top_features", {})
            pos_feats = top_feats.get("positive", [])[:10]
            neg_feats = top_feats.get("negative", [])[:10]
            if pos_feats and neg_feats:
                pos_df = pd.DataFrame(pos_feats)
                pos_df["Polarity"] = "Positive"
                neg_df = pd.DataFrame(neg_feats)
                neg_df["Polarity"] = "Negative"
                feat_df = pd.concat([pos_df, neg_df], ignore_index=True)
                feat_chart = (
                    alt.Chart(feat_df)
                    .mark_bar()
                    .encode(
                        y=alt.Y("term:N", sort="-x", title="Word / N-gram"),
                        x=alt.X("weight:Q", title="Model Weight Magnitude"),
                        color=alt.Color(
                            "Polarity:N",
                            scale=alt.Scale(domain=["Positive", "Negative"], range=["#10b981", "#ef4444"]),
                        ),
                        tooltip=["term", "Polarity", "weight"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(feat_chart, width="stretch")
            else:
                st.info("Feature weights are available for linear models.")

    # ------------------------------------------------------------------
    # TAB 4: DATASET STUDIO & LIVE RETRAIN
    # ------------------------------------------------------------------
    with tab_dataset:
        st.subheader("Curated Tanglish Dataset Explorer & Live Training")
        df_data = pd.read_csv(DEFAULT_DATA_PATH)

        f1, f2 = st.columns([2, 1])
        search_q = f1.text_input("Filter dataset by keyword:", placeholder="e.g. padam, mokka, biryani, illa")
        label_filter = f2.selectbox("Filter by label:", ["All", "positive", "negative"])

        view_df = df_data.copy()
        if search_q.strip():
            view_df = view_df[view_df["text"].str.contains(search_q.strip(), case=False, na=False)]
        if label_filter != "All":
            view_df = view_df[view_df["label"] == label_filter]

        st.caption(f"Showing {len(view_df)} of {len(df_data)} samples")
        st.dataframe(view_df, width="stretch", height=280, hide_index=True)

        st.divider()
        st.markdown("#### ➕ Add New Tanglish Sample & Retrain Model")
        with st.form("add_sample_form"):
            a1, a2 = st.columns([3, 1])
            new_text = a1.text_input("New Tanglish sentence:", placeholder="e.g. bgm vere level da bro")
            new_label = a2.selectbox("Label:", ["positive", "negative"])
            add_and_train = st.form_submit_button("💾 Save Sample & Retrain Model", type="primary")

        if add_and_train:
            cleaned_new = new_text.strip()
            if not cleaned_new:
                st.warning("Please enter a Tanglish sentence before saving.")
            else:
                if cleaned_new.lower() in set(df_data["text"].str.lower()):
                    st.info("This exact sentence already exists in the dataset.")
                else:
                    new_row = pd.DataFrame([{"text": cleaned_new, "label": new_label}])
                    updated_df = pd.concat([df_data, new_row], ignore_index=True)
                    updated_df.to_csv(DEFAULT_DATA_PATH, index=False)
                    with st.spinner("Retraining Tanglish NLP model..."):
                        train_and_save()
                        get_model_bundle.clear()
                    st.success(f"Added '{cleaned_new}' ({new_label}) and retrained model successfully!")
                    st.rerun()


if __name__ == "__main__":
    main()
