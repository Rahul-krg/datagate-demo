# DataGate: public demo

A portfolio demo of a prototype that answers one question: would an AI model trained on a masked or
synthetic file work as well as one trained on the original?

The full product trains the same small language model (DistilBERT) on the original and on the candidate file,
scores both on held-out original records, and returns **Go**, **Conditional Go** or **No-Go** from thresholds the
user sets (defaults: below 5% deviation is Go, 5% to 10% is Conditional Go, above 10% is No-Go). A separate
privacy badge reports real reuse of the original's data.

This demo shows **saved results of real runs** on simulated or public data. Nothing can be uploaded and no model is
trained here. Move the thresholds to see how the verdict responds. The full product runs locally for a live
walkthrough.

## Run it

```
pip install -r requirements.txt
python -m streamlit run app.py
python -m unittest
```

## Files

| File | Purpose |
|---|---|
| `app.py` | the Streamlit page |
| `samples.json` | the saved results shown in the demo (counts and metrics only, no data rows) |
| `verdict.py` | the Go / Conditional Go / No-Go rule, identical to the full product's |

## Limits

- The verdict applies to one model type (DistilBERT text classification) and the settings used. It is not a legal
  or regulatory approval of any data.
- Person names are not checked for leakage in the privacy badge, only configured patterns.
- Round 3 (Claude-written text) is a single sample, and the live validator run used one run per model, so both are
  indicative only.
- All personal details in the underlying data are simulated or planted and fake.
