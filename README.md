# Spam Detection Streamlit App

The app trains its model from `spam.csv` when it starts, then caches it for the
session. Keep the CSV beside `app.py`; it must have `label` and `message`
columns, with labels named `ham` and `spam`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On first startup, the app downloads the NLTK English stopwords corpus. The
runtime needs network access for this download.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `spam.csv`, and `requirements.txt` to a GitHub repository.
2. Create a new app in Streamlit Community Cloud and select `app.py` as the
   entry point.
3. Deploy. The app installs `requirements.txt` and trains from `spam.csv`.

The bundled CSV contains only 22 examples, so its predictions and validation
score are not representative of real-world spam detection. Use a larger,
representative, appropriately licensed dataset before relying on this model.
