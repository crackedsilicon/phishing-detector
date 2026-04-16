# Spam/Ham Streamlit Demo

This app takes user text input, sends it to the Hugging Face model `roshana1s/spam-message-classifier`, and then applies transactional-safe calibration rules.

Default model note:
- `roshana1s/spam-message-classifier` reports 99.41% overall accuracy and strong spam F1 on its model card.
- Runtime requirements stay lightweight for CPU usage with `transformers` + `torch`.

## Setup

Run this from the project root directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## MongoDB Logging

The app reads its MongoDB connection string from [`.streamlit/secrets.toml`](.streamlit/secrets.toml). Add a value like this:

```toml
MONGO_URI = "mongodb+srv://<username>:<password>@<cluster-host>/?appName=Cluster0"
```

Each classification is written to the `hackathon_db.spam_logs` collection with the original text, prediction, final label, probabilities, and rule signals.

When a user clicks **Mark as Not Spam (False Positive)** after a SPAM/REVIEW result, the correction is written to `hackathon_db.feedback_logs` with `corrected_label = "HAM"` so you can build a supervised dataset later.

## Run

Use this command (includes a Streamlit flag that avoids watcher-related optional import noise):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType none
```

Then open the local URL shown by Streamlit (usually `http://localhost:8501`).

## FastAPI Backend

To expose the classifier as a `/predict` endpoint for the Chrome extension, run the FastAPI app:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The endpoint accepts either `message` or `text` in JSON:

```json
{ "message": "Your package is ready for delivery" }
```

Example response:

```json
{
	"spam": false,
	"label": "HAM",
	"score": 0.12,
	"model_prediction": "HAM"
}
```

The Chrome extension’s `background.js` should point `fetch(...)` at this server instead of the old Render URL.

### Dynamic Extension Logging Flow

When the extension opens an email and calls `/predict`, the backend now logs every classification to MongoDB automatically.

Flow:

1. Gmail email opens in extension.
2. Extension sends email text to `POST /predict`.
3. Backend computes spam/ham decision.
4. Backend writes the event to `hackathon_db.spam_logs` with text, label, probabilities, signals, and request metadata.

The backend reads Mongo URI from:

- `MONGO_URI` environment variable (preferred for deployment), or
- `.streamlit/secrets.toml` as fallback for local development.

## Reducing False Positives for OTP/Order Messages

Use the app's **Advanced classification settings**:

- Enable **Transactional-safe mode**.
- Keep **Use built-in India transactional allowlist** enabled to apply an internal list of common trusted domains for banks, shopping, logistics, telecom, and government OTP/alert links.
- Add your real brand domains to **Custom allowlist domains** (for example: `yourbank.com, yourapp.com`).
- Provide **Sender ID** and optionally add custom sender IDs for additional trust scoring.
- Keep a **review band** by setting `Review threshold < Spam threshold` so uncertain messages are reviewed instead of blocked.

Suggested starting values:

- Spam threshold: `0.80`
- Review threshold: `0.60`

Decision labels:

- `TRANSACTIONAL`: strong OTP/order/security pattern with trusted context and low risk
- `HAM`: general non-spam message
- `REVIEW`: uncertain or medium-risk message
- `SPAM`: high-risk or high-confidence spam

Implemented risk signals:

- OTP and transactional keyword detection
- One-time-code and expiry-pattern detection
- India domain allowlist and custom domain allowlist (currently 200+ built-in domains)
- Sender ID allowlist (currently 100+ built-in sender IDs)
- Brand/domain mismatch checks
- URL shortener, suspicious TLD, punycode, IP-link, highly hyphenated-domain, and unusually long-domain checks

Important:

- For production-grade SMS/OTP filtering, collect real ham transactional samples from your app and fine-tune a model on your own data distribution. Threshold + rules help, but in-domain data improves results most.
