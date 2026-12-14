# PhishGuard AI - Fake Website Detection System (CEP Project)

Hybrid ML system: URL lexical features + optional live domain checks (WHOIS age, SSL) + explainable red flags.

## Run
```bash
pip install -r requirements.txt
python src/make_sample_data.py      # demo data only; replace data/urls.csv with a real dataset
python src/train.py
streamlit run app.py
```

## Real dataset
Put a CSV at `data/urls.csv` with columns `url,label` (1 = phishing, 0 = legit).
Sources: Kaggle "Malicious URLs dataset", PhishTank/OpenPhish (bad), Tranco top-1M (good).

## Structure
- `src/features.py` feature extraction
- `src/train.py` trains LR / RF / GB / XGBoost, saves best by F1
- `src/predict.py` scoring, red-flag explanations, live domain checks
- `app.py` Streamlit dashboard
