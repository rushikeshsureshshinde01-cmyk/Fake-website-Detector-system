"""Creates a SMALL SYNTHETIC demo dataset so the pipeline runs out of the box.
Replace data/urls.csv with a real dataset (Kaggle malicious URLs / PhishTank + Tranco) for real results."""
import random
import pandas as pd

random.seed(42)
legit_domains = ["google.com", "wikipedia.org", "github.com", "amazon.in", "youtube.com", "nagpuruniversity.edu.in",
                 "stackoverflow.com", "microsoft.com", "bbc.com", "flipkart.com", "linkedin.com", "python.org"]
legit_paths = ["", "/", "/about", "/products/item", "/docs/guide", "/news/today", "/search?q=python", "/wiki/Machine_learning"]
brands = ["paypal", "sbi", "hdfcbank", "amazon", "netflix", "google", "microsoft", "icici"]
bad_tlds = ["xyz", "top", "tk", "ml", "click", "info"]
words = ["login", "verify", "secure", "update", "account", "confirm", "signin", "bonus"]


def legit():
    return "https://" + random.choice(["www.", ""]) + random.choice(legit_domains) + random.choice(legit_paths)


def phish():
    k = random.random()
    b, w = random.choice(brands), random.choice(words)
    if k < 0.3:
        return f"http://{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,255)}/{w}/{b}.php?id={random.randint(1000,99999)}"
    if k < 0.6:
        return f"http://{b}-{w}.{random.choice(bad_tlds)}/{w}/index.html"
    if k < 0.8:
        return f"https://{b}.{w}-{random.randint(10,999)}.{random.choice(bad_tlds)}/account/{w}?session={random.randint(100000,999999)}"
    return f"http://secure.{b}.com.{w}-portal.{random.choice(bad_tlds)}//verify@{random.randint(1,99)}"


rows = [(legit(), 0) for _ in range(1500)] + [(phish(), 1) for _ in range(1500)]
random.shuffle(rows)
pd.DataFrame(rows, columns=["url", "label"]).to_csv("data/urls.csv", index=False)
print("Sample dataset written to data/urls.csv (label: 1 = phishing/fake, 0 = legit)")
