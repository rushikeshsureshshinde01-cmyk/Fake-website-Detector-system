"""URL feature extraction (lexical). Fast, offline, used for training AND prediction."""
import math
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = ["login", "verify", "update", "secure", "account", "bank", "signin",
                    "confirm", "password", "paypal", "wallet", "free", "bonus", "gift", "support"]
SHORTENERS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly", "rb.gy"]
RISKY_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "work", "loan", "zip", "info"}

FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "num_dots", "num_hyphens", "num_digits",
    "num_special", "num_subdomains", "has_at", "has_ip", "is_https", "has_port",
    "num_suspicious_words", "is_shortener", "risky_tld", "digit_ratio", "entropy",
    "double_slash_in_path", "has_punycode", "num_params",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def normalize(url: str) -> str:
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url


def extract_features(url: str) -> dict:
    url = normalize(url)
    p = urlparse(url)
    host = (p.hostname or "").lower()
    path = p.path or ""
    parts = host.split(".") if host else []
    low = url.lower()
    try:
        port = p.port
    except ValueError:
        port = None
    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_special": sum(not c.isalnum() for c in url),
        "num_subdomains": max(len(parts) - 2, 0),
        "has_at": int("@" in url),
        "has_ip": int(bool(re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", host))),
        "is_https": int(p.scheme == "https"),
        "has_port": int(port is not None),
        "num_suspicious_words": sum(w in low for w in SUSPICIOUS_WORDS),
        "is_shortener": int(any(s in host for s in SHORTENERS)),
        "risky_tld": int(bool(parts) and parts[-1] in RISKY_TLDS),
        "digit_ratio": sum(c.isdigit() for c in url) / max(len(url), 1),
        "entropy": _entropy(host),
        "double_slash_in_path": int("//" in path),
        "has_punycode": int("xn--" in host),
        "num_params": len(p.query.split("&")) if p.query else 0,
    }
