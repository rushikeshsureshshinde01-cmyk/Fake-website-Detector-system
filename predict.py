"""Prediction + explanation + optional live domain checks (WHOIS age, SSL)."""
import os
import socket
import ssl
import sys
from datetime import datetime
from urllib.parse import urlparse

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import extract_features, normalize, FEATURE_NAMES  # noqa: E402

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.joblib")
_model = None


def _load():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def url_reasons(f: dict) -> list:
    """Human-readable red flags (explainability layer)."""
    r = []
    if f["has_ip"]: r.append("Uses a raw IP address instead of a domain name")
    if f["has_at"]: r.append("Contains '@' in the URL (hides the real destination)")
    if not f["is_https"]: r.append("Does not use HTTPS")
    if f["num_suspicious_words"] >= 2: r.append(f"Has {f['num_suspicious_words']} suspicious keywords (login/verify/secure...)")
    if f["num_subdomains"] >= 3: r.append("Too many subdomains")
    if f["num_hyphens"] >= 3: r.append("Many hyphens in the URL")
    if f["risky_tld"]: r.append("Domain uses a TLD commonly abused for scams")
    if f["is_shortener"]: r.append("Shortened link hides the final destination")
    if f["has_punycode"]: r.append("Punycode domain (possible look-alike characters)")
    if f["url_length"] > 75: r.append("Unusually long URL")
    if f["double_slash_in_path"]: r.append("Suspicious '//' redirect pattern in path")
    return r


def domain_checks(url: str, timeout=4) -> dict:
    """Optional live checks. Needs internet; every check fails safely."""
    host = urlparse(normalize(url)).hostname or ""
    out = {"domain_age_days": None, "ssl_valid": None}
    try:
        import whois
        w = whois.whois(host)
        created = w.creation_date[0] if isinstance(w.creation_date, list) else w.creation_date
        if created:
            out["domain_age_days"] = (datetime.now() - created.replace(tzinfo=None)).days
    except Exception:
        pass
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=timeout) as s:
            with ctx.wrap_socket(s, server_hostname=host):
                out["ssl_valid"] = True
    except ssl.SSLError:
        out["ssl_valid"] = False
    except Exception:
        pass
    return out


def predict(url: str, live_checks: bool = False) -> dict:
    f = extract_features(url)
    X = pd.DataFrame([f])[FEATURE_NAMES]
    prob = float(_load().predict_proba(X)[0][1])
    reasons = url_reasons(f)
    extra = {}
    if live_checks:
        extra = domain_checks(url)
        age = extra.get("domain_age_days")
        if age is not None and age < 90:
            reasons.append(f"Domain is only {age} days old")
            prob = min(1.0, prob + 0.15)
        if extra.get("ssl_valid") is False:
            reasons.append("Invalid SSL certificate")
            prob = min(1.0, prob + 0.10)
    verdict = "FAKE / PHISHING" if prob >= 0.7 else "SUSPICIOUS" if prob >= 0.4 else "LIKELY SAFE"
    return {"url": url, "risk_score": round(prob * 100, 1), "verdict": verdict,
            "reasons": reasons, "features": f, "live": extra}


if __name__ == "__main__":
    print(predict(sys.argv[1]))
