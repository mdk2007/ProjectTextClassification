import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import explain_preprocessing_steps

st.set_page_config(
    page_title="AI Sentiment Analysis | Movie Reviews NLP",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    .hero-title {
        background: linear-gradient(135deg, #6366F1 0%, #A855F7 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }
    
    .hero-subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        font-weight: 400;
        margin-bottom: 1.5rem;
    }
    
    .badge-pos {
        background: linear-gradient(135deg, #10B981, #059669);
        color: white;
        padding: 6px 16px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.35);
    }
    
    .badge-neg {
        background: linear-gradient(135deg, #EF4444, #DC2626);
        color: white;
        padding: 6px 16px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
        box-shadow: 0 0 15px rgba(239, 68, 68, 0.35);
    }
</style>
""", unsafe_allow_html=True)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
VEC_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
LR_PATH = os.path.join(MODELS_DIR, "logistic_regression.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
FEATURES_PATH = os.path.join(MODELS_DIR, "top_features.json")


@st.cache_resource
def load_models():
    if not (os.path.exists(VEC_PATH) and os.path.exists(LR_PATH)):
        return None, None, None, None
    try:
        vec = joblib.load(VEC_PATH)
        lr = joblib.load(LR_PATH)

        metrics = {}
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)

        features = {}
        if os.path.exists(FEATURES_PATH):
            with open(FEATURES_PATH, "r", encoding="utf-8") as f:
                features = json.load(f)

        return vec, lr, metrics, features
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None


PRESET_REVIEWS = {
    "🌟 Blockbuster Masterpiece (Tích cực mạnh)": (
        "An absolute masterpiece of modern cinema! The cinematography was breathtaking, "
        "the musical score was profoundly moving, and the lead actor gave the performance of a lifetime. "
        "I was on the edge of my seat from start to finish. Highly recommended!"
    ),
    "💣 Total Disaster (Tiêu cực mạnh)": (
        "An utterly unwatchable disaster and a colossal waste of time. The script is painfully dull, "
        "the dialogue is amateurish, and the plot makes zero sense. Do not waste your money on this garbage."
    ),
    "🎭 Tricky Nuance & Negation (Nghịch lý & Phủ định)": (
        "I walked into the theater expecting a complete failure, but surprisingly, it was not bad at all. "
        "While it is not a masterpiece, the humor was genuinely charming and I did not feel bored for a second."
    ),
    "⚡ Subtle Irony / Mixed Review (Hỗn hợp phức tạp)": (
        "The visual special effects were brilliant and the production design was gorgeous, "
        "yet the atrocious pacing and paper-thin characters completely ruined the emotional core."
    )
}

st.markdown('<div class="hero-title">🎬 Movie Review Sentiment Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Hệ thống Phân loại Cảm xúc Đánh giá Phim • TF-IDF & Logistic Regression Pipeline</div>',
    unsafe_allow_html=True
)

vectorizer, lr_model, evaluation_metrics, top_features_dict = load_models()

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2809/2809590.png", width=64)
    st.title("Project Info")
    st.markdown("**Course**: Introduction to AI / Nhập môn Trí tuệ Nhân tạo")
    st.markdown("**Dataset**: IMDb 50,000 Movie Reviews")
    st.markdown("**Model**: TF-IDF + Logistic Regression")

    st.divider()
    st.subheader("Model Artifact Status")
    if vectorizer and lr_model:
        st.success("✅ Model Loaded from Disk")
        st.caption(f"Vocabulary Size: **{len(vectorizer.get_feature_names_out()):,} n-grams**")
    else:
        st.warning("⚠️ Model not yet trained on disk.")
        if st.button("⚡ Run Training Baseline", type="primary"):
            with st.spinner("Training Logistic Regression model..."):
                from src.train import train_and_evaluate
                train_and_evaluate(sample_size=15000, max_features=10000)
                st.cache_resource.clear()
                st.rerun()

tab1, tab2, tab3 = st.tabs([
    "🚀 Live Inference & Pipeline",
    "📊 Model Evaluation & Features",
    "📐 NLP Math & Foundations"
])

with tab1:
    st.subheader("Interactive Sentiment Classifier & Pipeline Inspector")
    st.markdown(
        "Type or select a movie review below to inspect how raw text is preprocessed, "
        "transformed into mathematical TF-IDF vector space, and classified by Logistic Regression."
    )

    col_preset, _ = st.columns([3, 1])
    with col_preset:
        preset_choice = st.selectbox("🎯 Load Sample Preset Review:", ["-- Custom Input --"] + list(PRESET_REVIEWS.keys()))

    default_text = PRESET_REVIEWS.get(preset_choice, "") if preset_choice != "-- Custom Input --" else ""
    if not default_text:
        default_text = (
            "An absolute triumph! The direction is visionary, the acting is top notch, "
            "and the emotional payoff at the climax was unforgettable. A must watch masterpiece!"
        )

    user_review = st.text_area(
        "Enter English Movie Review:",
        value=default_text,
        height=130,
        placeholder="Type a film review here..."
    )

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        st.button("🔍 Predict Sentiment", type="primary", use_container_width=True)

    if user_review.strip():
        prep_steps = explain_preprocessing_steps(user_review)
        cleaned_str = prep_steps["final_text"]

        if vectorizer is not None and lr_model is not None:
            tfidf_vec = vectorizer.transform([cleaned_str])
            prob = lr_model.predict_proba(tfidf_vec)[0]
            pred_class = lr_model.predict(tfidf_vec)[0]

            pos_prob = prob[1]
            neg_prob = prob[0]
            is_pos = pred_class == 1

            st.markdown("---")
            res_col1, res_col2 = st.columns([1.2, 2])

            with res_col1:
                st.markdown("#### Prediction Result")
                if is_pos:
                    st.markdown(
                        f'<div class="badge-pos">👍 POSITIVE ({pos_prob*100:.1f}%)</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="badge-neg">👎 NEGATIVE ({neg_prob*100:.1f}%)</div>',
                        unsafe_allow_html=True
                    )
                st.write("")
                st.caption("Algorithm: **Logistic Regression**")
                st.caption("Decision Boundary: **0.50**")

            with res_col2:
                st.markdown("#### Confidence Probability Distribution")
                prob_df = pd.DataFrame({
                    "Sentiment": ["Negative (Tiêu cực)", "Positive (Tích cực)"],
                    "Probability": [neg_prob, pos_prob]
                })

                chart = alt.Chart(prob_df).mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(
                    x=alt.X('Probability:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')),
                    y=alt.Y('Sentiment:N', sort=None, title=None),
                    color=alt.Color('Sentiment:N', scale=alt.Scale(
                        domain=["Negative (Tiêu cực)", "Positive (Tích cực)"],
                        range=["#EF4444", "#10B981"]
                    ), legend=None),
                    tooltip=['Sentiment', alt.Tooltip('Probability:Q', format='.2%')]
                ).properties(height=110)
                st.altair_chart(chart, use_container_width=True)

            st.markdown("---")
            st.markdown("### 🔬 Step-by-Step Data Transformation Pipeline")
            st.markdown("Visualizing how raw text evolves into a Logistic Regression classification decision:")

            with st.expander("📌 Step 1: Raw Text & Contraction Normalization", expanded=True):
                st.write("**Raw Input Review:**")
                st.code(prep_steps["raw_text"], language="text")
                st.write("**After HTML Stripping & Contraction Expansion (preserving negation):**")
                st.code(prep_steps["expanded_contractions"], language="text")

            with st.expander("✂️ Step 2: Stopwords Filtering & Lemmatization", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Words", prep_steps["tokens_count_initial"])
                c2.metric("Retained Tokens", prep_steps["tokens_count_retained"])
                c3.metric("Noise Reduction", f"{prep_steps['reduction_percentage']}%")

                st.write("**Filtered Stopwords (Noise Removed):**")
                st.caption(", ".join(set(prep_steps["removed_stopwords"])) if prep_steps["removed_stopwords"] else "None")

                st.write("**Lemmatized Words (Base Dictionary Roots):**")
                st.code(" ".join(prep_steps["lemmatized_tokens"]), language="text")
                st.caption("Plural nouns become singular and conjugated verbs map to base roots while negations ('not', 'never') are preserved.")

            with st.expander("🧮 Step 3: TF-IDF Vector Space Representation", expanded=True):
                feature_names = vectorizer.get_feature_names_out()
                nonzero_indices = tfidf_vec.nonzero()[1]

                if len(nonzero_indices) > 0:
                    active_features = [
                        {
                            "Feature (n-gram)": feature_names[idx],
                            "TF-IDF Weight": round(float(tfidf_vec[0, idx]), 4),
                            "IDF": round(float(vectorizer.idf_[idx]), 4)
                        }
                        for idx in nonzero_indices
                    ]
                    active_df = pd.DataFrame(active_features).sort_values(by="TF-IDF Weight", ascending=False)

                    st.markdown(f"**Activated {len(nonzero_indices)} vocabulary features in the {len(feature_names):,}-dimensional sparse vector space:**")

                    col_t1, col_t2 = st.columns([1.5, 1])
                    with col_t1:
                        top_plot_df = active_df.head(10)
                        tfidf_chart = alt.Chart(top_plot_df).mark_bar(color='#6366F1').encode(
                            x=alt.X('TF-IDF Weight:Q', title='TF-IDF Score'),
                            y=alt.Y('Feature (n-gram):N', sort='-x', title='Active Term'),
                            tooltip=['Feature (n-gram)', 'TF-IDF Weight', 'IDF']
                        ).properties(height=240, title="Top Active Feature Weights in this Review")
                        st.altair_chart(tfidf_chart, use_container_width=True)
                    with col_t2:
                        st.dataframe(active_df, height=240, use_container_width=True)
                else:
                    st.info("No vocabulary words matched the trained dictionary.")

            with st.expander("🎯 Step 4: Logistic Regression Decision Calculation", expanded=True):
                coefs = lr_model.coef_[0]
                intercept = float(lr_model.intercept_[0])

                contributions = []
                for idx in nonzero_indices:
                    feat = feature_names[idx]
                    w = coefs[idx]
                    x = tfidf_vec[0, idx]
                    contribution = w * x
                    contributions.append({
                        "Feature": feat,
                        "TF-IDF (x)": round(float(x), 4),
                        "Weight (w)": round(float(w), 4),
                        "Contribution (w * x)": round(float(contribution), 4),
                        "Polarity": "Positive" if w > 0 else "Negative"
                    })

                contrib_df = pd.DataFrame(contributions).sort_values(by="Contribution (w * x)", ascending=False) if contributions else pd.DataFrame()
                total_z = float(np.dot(tfidf_vec.toarray()[0], coefs) + intercept)
                sigmoid_val = 1 / (1 + np.exp(-total_z))

                st.markdown("#### Logistic Regression Sigmoid Formula:")
                st.latex(r"z = \sum_{i=1}^V w_i x_i + b \quad \longrightarrow \quad P(\text{Positive}|\mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-z}}")

                m1, m2, m3 = st.columns(3)
                m1.metric("Bias / Intercept (b)", f"{intercept:.4f}")
                m2.metric("Logit Score (z)", f"{total_z:.4f}")
                m3.metric("Final Probability σ(z)", f"{sigmoid_val:.4%}")

                if not contrib_df.empty:
                    st.markdown("**Feature Contributions to Decision:**")
                    st.dataframe(contrib_df, height=200, use_container_width=True)
        else:
            st.info("💡 Train or load the model via sidebar to enable live classification.")

with tab2:
    st.subheader("Logistic Regression Evaluation & Feature Importance")
    st.markdown("Performance metrics on the IMDb dataset (stratified 80% Train / 20% Test split).")

    if evaluation_metrics and "Logistic Regression" in evaluation_metrics:
        lr_m = evaluation_metrics["Logistic Regression"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Accuracy", f"{lr_m.get('accuracy', 0)*100:.2f}%")
        c2.metric("Precision", f"{lr_m.get('precision', 0):.4f}")
        c3.metric("Recall", f"{lr_m.get('recall', 0):.4f}")
        c4.metric("F1-Score", f"{lr_m.get('f1_score', 0):.4f}")
        c5.metric("ROC-AUC", f"{lr_m.get('roc_auc', 0):.4f}")

        latency_ms = lr_m.get('inference_time_seconds', 0) * 1000 / max(lr_m.get('test_samples', 1), 1)
        st.caption(
            f"⚡ Training Time: **{lr_m.get('training_time_seconds', 0):.2f}s** • "
            f"Inference Latency: **{latency_ms:.2f} ms / review** • "
            f"Test Samples: **{lr_m.get('test_samples', 0):,}**"
        )

        st.divider()

        if "confusion_matrix" in lr_m:
            st.subheader("Confusion Matrix (Ma trận Nhầm lẫn)")
            cm_data = lr_m["confusion_matrix"]
            cm_col1, cm_col2 = st.columns([1.2, 1])

            with cm_col1:
                data = [
                    {"Actual": "Negative", "Predicted": "Negative", "Count": cm_data[0][0]},
                    {"Actual": "Negative", "Predicted": "Positive", "Count": cm_data[0][1]},
                    {"Actual": "Positive", "Predicted": "Negative", "Count": cm_data[1][0]},
                    {"Actual": "Positive", "Predicted": "Positive", "Count": cm_data[1][1]},
                ]
                df_cm = pd.DataFrame(data)
                base = alt.Chart(df_cm).encode(
                    x='Predicted:N',
                    y='Actual:N'
                )
                heatmap = base.mark_rect().encode(
                    color=alt.Color('Count:Q', scale=alt.Scale(scheme='purples'), legend=None)
                )
                text = base.mark_text(baseline='middle', fontSize=15, fontWeight='bold').encode(
                    text='Count:Q',
                    color=alt.condition(alt.datum.Count > df_cm['Count'].max() / 2, alt.value('white'), alt.value('black'))
                )
                st.altair_chart((heatmap + text).properties(title="Logistic Regression", height=250), use_container_width=True)

            with cm_col2:
                st.markdown("#### Breakdown")
                st.write(f"- **True Negative (TN):** {cm_data[0][0]:,} reviews")
                st.write(f"- **False Positive (FP):** {cm_data[0][1]:,} reviews")
                st.write(f"- **False Negative (FN):** {cm_data[1][0]:,} reviews")
                st.write(f"- **True Positive (TP):** {cm_data[1][1]:,} reviews")

        st.divider()

        st.subheader("Top Informative Features / Từ khóa Đặc trưng Nhất")
        st.markdown("N-gram features with the highest learned weights in Logistic Regression:")

        if top_features_dict and "Logistic Regression" in top_features_dict:
            lr_feats = top_features_dict["Logistic Regression"]
            col_f1, col_f2 = st.columns(2)

            with col_f1:
                st.markdown("#### 🌟 Top Positive Indicators (Hệ số Dương cao nhất)")
                pos_df = pd.DataFrame(lr_feats.get("top_positive", [])[:15])
                chart_pos = alt.Chart(pos_df).mark_bar(color='#10B981').encode(
                    x=alt.X('weight:Q', title='Coefficient Weight'),
                    y=alt.Y('feature:N', sort='-x', title=None),
                    tooltip=['feature', 'weight']
                ).properties(height=360)
                st.altair_chart(chart_pos, use_container_width=True)

            with col_f2:
                st.markdown("#### 💣 Top Negative Indicators (Hệ số Âm cao nhất)")
                neg_df = pd.DataFrame(lr_feats.get("top_negative", [])[:15])
                chart_neg = alt.Chart(neg_df).mark_bar(color='#EF4444').encode(
                    x=alt.X('weight:Q', title='Negative Coefficient Weight'),
                    y=alt.Y('feature:N', sort='x', title=None),
                    tooltip=['feature', 'weight']
                ).properties(height=360)
                st.altair_chart(chart_neg, use_container_width=True)
    else:
        st.info("Metrics not loaded yet. Run `python src/train.py` to generate evaluation results.")

with tab3:
    st.subheader("NLP & Machine Learning Mathematical Bridge")
    st.markdown("How unstructured English sentences are converted into computable matrix algebra.")

    st.markdown("### 1. The Vector Space Model (VSM) & Sparsity")
    st.write(
        "A text corpus of $N$ documents and a vocabulary of $V$ terms is represented as an $N \\times V$ matrix $\\mathbf{X}$:"
    )
    st.latex(r"\mathbf{X} = \begin{bmatrix} x_{1,1} & x_{1,2} & \cdots & x_{1,V} \\ x_{2,1} & x_{2,2} & \cdots & x_{2,V} \\ \vdots & \vdots & \ddots & \vdots \\ x_{N,1} & x_{N,2} & \cdots & x_{N,V} \end{bmatrix}")
    st.info(
        "💡 **Sparsity Concept**: Since a single movie review contains ~100 unique words out of a 10,000-word vocabulary, "
        "over **99% of entries are zero**. Scikit-learn stores this efficiently using Compressed Sparse Row (CSR) matrices."
    )

    st.markdown("### 2. TF-IDF Formula Breakdown")
    st.latex(r"\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)")
    st.write(
        "- **Sublinear Term Frequency $\\text{TF}(t, d)$**: Scaled logarithmically ($1 + \\log(\\text{TF})$) so repeated words do not overly dominate."
    )
    st.write(
        "- **Inverse Document Frequency $\\text{IDF}(t, D)$**: Penalizes frequent domain words (like *movie*, *film*) and boosts discriminative terms (*masterpiece*, *atrocious*):"
    )
    st.latex(r"\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1")
    st.write("- **L2 Normalization**: Vectors are normalized to unit Euclidean length $\\|\\mathbf{x}\\|_2 = 1$ to neutralize review length differences.")

    st.markdown("### 3. Logistic Regression Classifier")
    st.write("Models the posterior probability $P(Y=1|\\mathbf{x})$ using a linear hyperplane mapped through a Sigmoid activation function:")
    st.latex(r"P(Y=1|\mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}")
    st.write("Trained by minimizing Binary Cross-Entropy Loss with L2 regularization:")
    st.latex(r"\mathcal{L}(\mathbf{w}) = -\sum_{i=1}^N \left[ y_i \log p_i + (1-y_i)\log(1-p_i) \right] + \frac{\lambda}{2} \|\mathbf{w}\|^2")