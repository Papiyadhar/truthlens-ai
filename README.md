# TruthLens AI — Fake News & Clickbait Headline Classifier

An educational NLP web app that screens headline wording for patterns associated with misleading-style headlines and clickbait.

## Features
- Single headline analysis
- Separate misleading-language and clickbait classifiers
- Confidence display
- Batch CSV upload and downloadable predictions
- Model metrics and confusion matrix
- Local training pipeline

## Run on Windows (PowerShell)

```powershell
cd truthlens_ai
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The browser should open the local app, usually at http://localhost:8501.

## Dataset format
`data/sample_headlines.csv` has these columns:
- `headline`: text
- `is_misleading`: 0 or 1
- `is_clickbait`: 0 or 1

Replace or extend the demonstration CSV with a larger, balanced, properly sourced and labelled dataset. Keep the same column names. Retrain with `python train_model.py`.

## Important limitation
This is **not a fact-checker**. It does not determine whether a story is true. It learns superficial language patterns from a very small illustrative dataset. Its metrics and predictions are not suitable for real-world moderation, journalism, or high-stakes decisions. A reliable system needs a large, diverse, independently labelled dataset and external evaluation.
