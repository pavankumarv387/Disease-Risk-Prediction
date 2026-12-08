# HealthGuard AI upgrade

This is an additive upgrade to the uploaded Disease Risk Prediction repository.
The existing `app.py` diabetes/heart prediction calculations and CSV-driven model
training logic are retained. The new `advanced_features.py` adds optional modules.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Modules added

- Optional Supabase account registration/login
- Medical report upload (text PDF extraction; image OCR with Tesseract)
- Optional OpenAI-powered health information assistant
- Model metrics, confusion matrices and feature-importance charts
- User-clicked health history saving and PDF export
- Health trends when at least two records exist
- Optional speech transcription using OpenAI and Streamlit audio recording
- Emergency warning-sign guidance (India 112)
- English/Kannada/Hindi core-label preview

## Configure durable accounts and health history

1. Create a Supabase project.
2. Run `supabase_schema.sql` in its SQL Editor.
3. Add `SUPABASE_URL` and `SUPABASE_ANON_KEY` to Streamlit Community Cloud Secrets.
4. Enable email confirmation and configure Supabase Auth settings as appropriate.
5. Test that one user cannot read another user's rows.

The app uses the Supabase anon key and user-scoped Row Level Security. Never use
the Supabase service-role key in the app.

Without Supabase configuration, the app offers guest mode and writes demo history
to a local SQLite file. Streamlit Community Cloud local storage is not durable,
so this is not suitable for real patient records.

## Configure AI assistant and voice transcription

Add `OPENAI_API_KEY` and optionally `OPENAI_MODEL` to Streamlit Secrets.
These features send the question or recorded audio to the configured API provider.
Do not submit identifiable patient information unless you have an appropriate
privacy/legal basis and provider agreement.

Without an API key, the assistant uses a small fixed educational FAQ. Voice
recording remains available, but automatic transcription is disabled.

## OCR limitations

- Text-based PDFs are parsed using PyMuPDF.
- Scanned images use Tesseract OCR.
- Scanned PDF OCR is not yet enabled.
- OCR suggestions are not automatically inserted into prediction inputs.
- HbA1c is extracted when present but is not a feature in the existing diabetes model.
- Verify every value and unit against the original report.

## Important limitations before real-world use

- This remains an educational prototype, not a medical device or diagnostic tool.
- Model scores are outputs from the existing datasets/models and are not calibrated
  probabilities of an individual's future disease.
- Full app-wide translation is not complete; the language module is a core-label preview.
- History stores the selected numeric screening fields and scores, not uploaded report files.
- Review security, privacy, consent, retention, and applicable Indian health-data
  requirements before handling real patient data.
- Emergency guidance is not exhaustive. Users should call 112 for an emergency
  and should not wait for chatbot advice.

## Existing model note

The original app trains Random Forest pipelines from `diabetes.csv` and `heart.csv`
at runtime. The `.joblib` files in the repository are not loaded by the current
`app.py`; this upgrade deliberately preserves the current runtime training path
rather than silently switching models.

---

## v2.1 changes (model comparison and "Explain my result")

Files changed or added: `app.py`, `advanced_features.py`, `explain_agent.py` (new). Everything else is unchanged.
`requirements.txt` already has what is needed (scikit-learn, openai).

### 1. Model comparison (Model performance tab and Insights)
- The same 5 cross-validation folds are used for Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`)
  and Logistic Regression, scored on accuracy, precision, recall, F1 and ROC-AUC.
- The scores shown to users still come from the Random Forest. The table is a check, and the page says so.
- On your data the three models are close (for example ROC-AUC, diabetes: RF 0.826, GB 0.827, LR 0.837; heart: RF 0.912,
  GB 0.896, LR 0.912), so no model is a clear winner. That is a normal finding for datasets of 768 and 303 rows.
- Logistic Regression is the easiest to calibrate. Calibrating scores is listed as future work, not done.

### 2. Explain my result (results page)
- A rule-based plain-language explanation is always shown. It uses only your models' scores, ranges and drivers.
- Optional AI follow-up questions (needs `OPENAI_API_KEY`; optional `OPENAI_MODEL`):
  - the AI cannot produce a score: it must call `get_risk_score` or `get_top_drivers`, which run your Random Forest;
  - any "NN/100" number in its answer that did not come from the models is flagged;
  - emergency wording is checked before any API call and shows the 112 safety message;
  - no diagnosis, no medicines, only this app's results; replies in English, Kannada or Hindi;
  - a consent tick box is required, only the entered health values are sent (no name or contact details),
    and a session limit of 10 requests applies.
- The free-text assistant in `advanced_features.py` now also checks for emergency wording first and warns that the
  question is sent to the AI provider.

### 3. Privacy wording
The footer no longer implies that nothing leaves the app. It says answers leave only with the consent box (AI) or
when saving history (Supabase).

### 4. Future scope (not built)
Larger dataset: CDC Diabetes Health Indicators (UCI): 253,680 respondents and 21 features such as high blood pressure,
high cholesterol, BMI, smoking and physical activity, so a model could work without lab values. Caveats: 2015 US
self-reported survey data, prediabetes is grouped with diabetes, about 14% positive (needs class weights or threshold
tuning). Follow the acknowledgment policy on the dataset page.

### Not tested here
The full Streamlit UI, the real OpenAI call (tested only with a fake client that mimics the tool-calling loop),
Supabase and OCR. Please test these after deploying.
