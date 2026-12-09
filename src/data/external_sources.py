"""External Kaggle datasets: provenance, download, schema mapping and label rules.

Nothing here trains or changes the shipped models. The datasets are used to test the
models on language they never saw, and every label rule is written down so the report
can say where a label came from.

Downloads use the public Kaggle file endpoint, which serves these datasets without
credentials. Raw files stay under `data/external/raw/` and are ignored by git.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "external" / "raw"
USER_AGENT = "customer-feedback-analyzer/1.0 (coursework; public dataset download)"

# Columns that must never reach a report or a model: direct identifiers.
PII_COLUMNS = {
    "tickets": ["Customer Name", "Customer Email", "Customer Age", "Customer Gender"],
}

# Approximate map from the ticket dataset's five types to this project's taxonomy.
# Two types have no defensible match and are excluded instead of being forced.
COMPLAINT_MAP = {
    "Billing inquiry": "Billing",
    "Technical issue": "Technical Issue",
    "Refund request": "Returns & Refunds",
}
COMPLAINT_UNMAPPED = ["Cancellation request", "Product inquiry"]

# The ticket dataset adds Critical, which this project never models as its own class.
PRIORITY_MAP = {"Low": "Low", "Medium": "Medium", "High": "High", "Critical": "High"}

SENTIMENT_MAP = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}

# Provenance is what the dataset author says, checked against the file where possible.
# The ticket set is synthetic: every description keeps the generator's {placeholders}.
SPECS: dict[str, dict] = {
    "tickets": {
        "slug": "suraj520/customer-support-ticket-dataset",
        "title": "Customer Support Ticket Dataset",
        "url": "https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset",
        "license": "CC0: Public Domain",
        "updated": "2023-06-02",
        "file": "customer_support_tickets.csv",
        "text_column": "Ticket Description",
        "tasks": ["complaint_type", "priority"],
        "status": "downloaded",
        "provenance": "synthetic (template-generated), not real support records",
        "provenance_note": (
            "The author does not call the set real. The file supports this: every one of the 8,469 "
            "descriptions still contains the template tokens {product_purchased} or "
            "{error_message}, unsubstituted. The text is generated from a small number of sentence "
            "templates; the 32 most common descriptions repeat 20-25 times. Tickets, names, emails "
            "and dates were made by a generator, not exported from a support desk."
        ),
    },
    "flipkart": {
        "slug": "niraliivaghani/flipkart-product-customer-reviews-dataset",
        "title": "Flipkart Product Customer Reviews",
        "url": "https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset",
        "license": "not stated on the dataset page",
        "updated": "2023-02-03",
        "file": "Dataset-SA.csv",
        "text_column": "Review",
        "tasks": ["sentiment"],
        "status": "downloaded",
        "provenance": "not stated by the author",
    },
    "clothing": {
        "slug": "nicapotato/womens-ecommerce-clothing-reviews",
        "title": "Women's E-Commerce Clothing Reviews",
        "url": "https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews",
        "license": "CC0: Public Domain",
        "updated": "2018-08-14",
        "file": "Womens Clothing E-Commerce Reviews.csv",
        "text_column": "Review Text",
        "tasks": ["sentiment"],
        "status": "downloaded",
        "provenance": "real customer reviews published by a clothing retailer",
    },
    "twitter": {
        "slug": "thoughtvector/customer-support-on-twitter",
        "title": "Customer Support on Twitter",
        "url": "https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter",
        "license": "CC BY-NC-SA 4.0 (non-commercial)",
        "updated": "2017-12-03",
        "file": "twcs.csv",
        "text_column": "text",
        "tasks": [],
        "status": "not downloaded",
        "provenance": "real public tweets",
        "note": (
            "Over 3 million tweets. No sentiment, complaint or priority labels, so it can only "
            "serve as an unlabelled domain-shift sample. Not downloaded: size, and the "
            "non-commercial licence would restrict redistribution of any derived data."
        ),
    },
}


def dataset_dir(key: str) -> Path:
    return RAW / SPECS[key]["slug"].replace("/", "_")


def local_file(key: str) -> Path:
    return dataset_dir(key) / SPECS[key]["file"]


def is_available(key: str) -> bool:
    return local_file(key).exists()


def download(key: str, timeout: int = 300) -> Path:
    """Fetch and unzip one dataset. Idempotent: an existing file is kept."""
    spec = SPECS[key]
    target = dataset_dir(key)
    if local_file(key).exists():
        return local_file(key)
    target.mkdir(parents=True, exist_ok=True)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{spec['slug']}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(target)
    if not local_file(key).exists():
        # Some archives wrap the file in a subfolder; accept one level of nesting.
        matches = list(target.glob(f"**/{spec['file']}"))
        if not matches:
            raise FileNotFoundError(f"{spec['file']} not found in {target}")
        return matches[0]
    return local_file(key)


def _clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def load_tickets() -> pd.DataFrame:
    """Ticket rows normalised to text + complaint label + priority label (PII dropped)."""
    frame = pd.read_csv(local_file("tickets"), encoding_errors="replace")
    frame = frame.drop(columns=[c for c in PII_COLUMNS["tickets"] if c in frame.columns])
    text = _clean_text(frame["Ticket Description"])
    if "Ticket Subject" in frame.columns:
        text = _clean_text(frame["Ticket Subject"] + ". " + frame["Ticket Description"])
    return pd.DataFrame(
        {
            "text": text,
            "complaint_type": frame["Ticket Type"].map(COMPLAINT_MAP),
            "priority": frame["Ticket Priority"].map(PRIORITY_MAP),
            "channel": frame.get("Ticket Channel"),
            "source": "tickets",
        }
    )


def load_flipkart() -> pd.DataFrame:
    """Flipkart reviews with the sentiment label supplied by the dataset author."""
    frame = pd.read_csv(local_file("flipkart"), encoding_errors="replace")
    text = _clean_text(frame["Review"])
    missing = text == ""
    text = text.where(~missing, _clean_text(frame["Summary"]))
    label = frame["Sentiment"].astype(str).str.strip().str.lower().map(SENTIMENT_MAP)
    return pd.DataFrame({"text": text, "sentiment": label, "source": "flipkart"})


def rating_to_sentiment(rating):
    """Documented heuristic: >=4 Positive, 3 Neutral, <=2 Negative. NaN stays NaN."""
    if pd.isna(rating):
        return pd.NA
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def load_clothing() -> pd.DataFrame:
    """Clothing reviews. Sentiment is a documented rating heuristic, not a human label."""
    frame = pd.read_csv(local_file("clothing"), encoding_errors="replace")
    text = _clean_text(frame["Review Text"])
    rating = pd.to_numeric(frame["Rating"], errors="coerce")
    sentiment = rating.map(rating_to_sentiment).astype("object")
    return pd.DataFrame(
        {
            "text": text,
            "sentiment": sentiment,
            "rating": rating,
            "recommended": frame.get("Recommended IND"),
            "source": "clothing",
        }
    )


LOADERS = {"tickets": load_tickets, "flipkart": load_flipkart, "clothing": load_clothing}


def load(key: str) -> pd.DataFrame | None:
    """Normalised frame, or None when the dataset is not present locally."""
    if key not in LOADERS or not is_available(key):
        return None
    frame = LOADERS[key]()
    return frame[frame["text"].str.len() > 0].reset_index(drop=True)
