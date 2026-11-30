# 🎯 Tanglish Sentiment & Context Analyser

An interactive **Tamil + English (Tanglish)** NLP sentiment, context, and user-intent analyser built with **scikit-learn** and **Streamlit**.

## Project Structure

- `util.py` — Tanglish phonetic & spelling normalization (`sema` -> `semma`, `iruku` -> `irukku`), bidirectional Tamil/English negation tagging (`story illa`, `nalla illa`, `mokka illa`), custom `TanglishLexiconTransformer`, context-domain detector, and conveyed-intent explainer.
- `train.py` — Hybrid NLP training pipeline combining word n-grams `(1, 3)`, character n-grams `(3, 5)`, and Tanglish lexicon features; benchmarks `Calibrated LinearSVC`, `Logistic Regression`, `Random Forest`, and `Complement Naive Bayes`, saving the best model to `models/tanglish_model.joblib` and metrics to `models/metrics.json`.
- `app.py` — Interactive Streamlit frontend with Live Analyser (linguistic X-ray token chips), Batch/CSV Analyser, NLP Model Insights dashboard, and Dataset Studio with live retraining.
- `data/tanglish_dataset.csv` — Curated Tanglish `text,label` dataset covering movies, food, products, apps/tech, services, and tricky negation cases.

## Quick Start

1. **Train the model:**
   ```bash
   python train.py
   ```
2. **Launch the interactive frontend:**
   ```bash
   streamlit run app.py
   ```
   *(Or run `python app.py`, which automatically launches Streamlit.)*

