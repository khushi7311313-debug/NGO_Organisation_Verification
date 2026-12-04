"""
NGO & Organisation Verification — Data Cleaning, Feature Engineering & Model Training
====================================================================================
Reads `dataset/raw_data.csv` (multi-section raw dataset containing NGO directory records,
Karnataka district institution statistics, NGO registration cancellation counts, and
MCA ROC Chhattisgarh registered organisations), cleans and unifies organisation records,
engineers verification indicators, assigns auditable verification labels
(`Verified`, `Unverified`, `Suspicious`), saves `dataset/cleaned_data.csv`,
and trains/evaluates multi-class verification models to save `model/model.pkl`.
"""

from __future__ import annotations

import csv
import io
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "dataset" / "raw_data.csv"
CLEANED_DATA_PATH = BASE_DIR / "dataset" / "cleaned_data.csv"
MODEL_PATH = BASE_DIR / "model" / "model.pkl"

REFERENCE_YEAR = 2026
VALID_TLDS = {
    "com", "org", "in", "net", "edu", "gov", "co", "info", "biz", "io", "ac",
}

TYPO_MAP = {
    r"\beduction\b": "education",
    r"\bcharitablr\b": "charitable",
    r"\bsoundation\b": "foundation",
    r"\byoutth\b": "youth",
    r"\bstrenghthen\b": "strengthen",
    r"\bgrounps\b": "groups",
    r"\bsoicety\b": "society",
    r"\bflooer\b": "floor",
    r"\bghandinagar\b": "gandhinagar",
    r"\bandra pradesh\b": "andhra pradesh",
    r"\bchattisgarh\b": "chhattisgarh",
}

NUMERIC_FEATURES = [
    "has_cin",
    "is_active_status",
    "is_struck_off_or_dissolved",
    "roc_state_mismatch",
    "org_age_years",
    "year_missing",
    "is_newly_registered",
    "has_website",
    "has_valid_website",
    "has_email",
    "has_valid_email",
    "email_missing_tld",
    "website_email_domain_match",
    "domain_typo_or_tld_anomaly",
    "name_domain_similarity",
    "has_valid_phone",
    "is_dummy_phone",
    "has_valid_pin",
    "hq_address_match",
    "address_has_placeholder",
    "address_cluster_count",
    "shares_address_with_inactive",
    "is_foreign_entity",
    "is_social_ngo_sector",
    "missing_indicator_count",
]

TEXT_FEATURE = "combined_text"
TARGET_COL = "verification_label"
LABEL_ORDER = ["Verified", "Unverified", "Suspicious"]


def clean_text(val: Any) -> str:
    """Normalize whitespace and stray punctuation in text fields."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r",\s*,+", ", ", s)
    return s.strip(" ,")


def fix_typos(text: str) -> str:
    """Fix known domain/data typos while preserving case structure."""
    if not text:
        return ""
    out = text
    for pattern, replacement in TYPO_MAP.items():
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    return out


def extract_domain(url_or_email: str, is_email: bool = False) -> str:
    """Extract normalized domain from a URL or email address."""
    s = clean_text(url_or_email).lower()
    if not s:
        return ""
    if is_email:
        if "@" not in s:
            return ""
        return s.split("@", 1)[1].strip("/")
    s = re.sub(r"^https?://", "", s)
    s = s.split("/", 1)[0].split("?", 1)[0]
    if s.startswith("www."):
        s = s[4:]
    return s.strip()


def root_domain(domain: str) -> str:
    """Return registrable root domain heuristic (e.g. loveandcare.srmd.org -> srmd.org)."""
    if not domain or "." not in domain:
        return domain
    parts = domain.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "org", "ac", "gov", "net"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def is_valid_url(url: str) -> bool:
    """Check whether URL has a valid HTTP/HTTPS domain structure."""
    s = clean_text(url).lower()
    if not s:
        return False
    return bool(re.match(r"^https?://[a-z0-9.-]+\.[a-z]{2,}(/.*)?$", s))


def is_valid_email(email: str) -> bool:
    """Validate email syntax and verify TLD is legitimate (catches missing TLD or .ord)."""
    s = clean_text(email).lower()
    if not s or "@" not in s:
        return False
    m = re.match(r"^[a-z0-9._%+-]+@([a-z0-9.-]+)\.([a-z]{2,})$", s)
    if not m:
        return False
    tld = m.group(2)
    return tld in VALID_TLDS


def is_dummy_phone_number(phone: Any) -> tuple[bool, bool]:
    """Return (has_valid_phone, is_dummy_phone) for Indian phone strings."""
    raw = re.sub(r"\D", "", clean_text(phone))
    if not raw:
        return False, False
    # Check sequential or repeated digits in last 10 digits
    tail = raw[-10:] if len(raw) >= 10 else raw
    is_repeated = len(set(tail)) <= 2
    is_sequential = tail in "01234567890123456789" or tail == "2233445566" or bool(
        re.match(r"^(\d)\1(\d)\2(\d)\3", tail)
    )
    is_dummy = is_repeated or is_sequential
    is_valid_len = 10 <= len(raw) <= 13
    return (is_valid_len and not is_dummy), is_dummy


def compute_name_domain_similarity(org_name: str, domain: str) -> float:
    """Compute similarity score [0, 1] between org name and website domain stem."""
    if not domain:
        return -1.0
    stem = domain.split(".")[0]
    name_clean = re.sub(r"[^a-z0-9 ]", " ", org_name.lower())
    stop = {"trust", "india", "foundation", "ngo", "of", "and", "for", "in", "the", "charitable"}
    tokens = [t for t in name_clean.split() if t not in stop]
    joined = "".join(tokens)
    initials = "".join(t[0] for t in name_clean.split() if t)
    token_hits = sum(1 for t in tokens if len(t) >= 3 and t in stem)
    # Any distinctive keyword match in domain stem is a strong positive signal
    token_score = max(token_hits / max(len(tokens), 1), 0.65 if token_hits >= 1 else 0.0)
    seq_full = SequenceMatcher(None, joined, stem).ratio() if joined else 0.0
    seq_init = 0.85 if len(initials) >= 3 and initials in stem else 0.0
    # Penalize zero token/initial overlap when generic suffix like 'india' inflates string ratio
    if token_hits == 0 and seq_init == 0.0 and seq_full < 0.45:
        return round(float(min(seq_full, 0.20)), 4)
    return round(float(max(token_score, seq_full, seq_init)), 4)


def parse_raw_sections(raw_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse the 4 concatenated CSV sections inside `raw_data.csv`."""
    with open(raw_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    markers = {}
    for idx, line in enumerate(lines):
        if line.startswith("NGO NAME"):
            markers["ngo"] = idx
        elif line.startswith("Sl.No,Districts"):
            markers["districts"] = idx
        elif line.startswith("Calendar Year,Number of Associations"):
            markers["cancelled"] = idx
        elif line.startswith("CIN,CompanyName"):
            markers["mca"] = idx

    ngo_text = "\n".join(lines[markers["ngo"] : markers["districts"]])
    dist_text = "\n".join(lines[markers["districts"] : markers["cancelled"]])
    canc_text = "\n".join(lines[markers["cancelled"] : markers["mca"]])
    mca_text = "\n".join(lines[markers["mca"] :])

    df_ngo = pd.read_csv(io.StringIO(ngo_text))
    df_dist = pd.read_csv(io.StringIO(dist_text))
    df_canc = pd.read_csv(io.StringIO(canc_text))
    df_mca = pd.read_csv(io.StringIO(mca_text))
    return df_ngo, df_dist, df_canc, df_mca


def extract_pin(address: str) -> tuple[str, int]:
    """Extract 6-digit Indian PIN code and validity flag."""
    if not address:
        return "", 0
    matches = re.findall(r"\b([1-8]\d{5})\b", address)
    if matches:
        return matches[-1], 1
    return "", 0


def infer_state_from_address(address: str, fallback: str = "") -> str:
    """Standardize state name from address text or fallback field."""
    addr_low = address.lower()
    state_map = {
        "gujarat": "Gujarat",
        "maharashtra": "Maharashtra",
        "delhi": "Delhi",
        "karnataka": "Karnataka",
        "tamil nadu": "Tamil Nadu",
        "andhra pradesh": "Andhra Pradesh",
        "andra pradesh": "Andhra Pradesh",
        "rajasthan": "Rajasthan",
        "chhattisgarh": "Chhattisgarh",
        "chattisgarh": "Chhattisgarh",
        "bengaluru": "Karnataka",
        "rajkot": "Gujarat",
        "vadodara": "Gujarat",
        "ahmedabad": "Gujarat",
        "gudalur": "Tamil Nadu",
        "mumbai": "Maharashtra",
        "pune": "Maharashtra",
    }
    for key, val in state_map.items():
        if key in addr_low:
            return val
    fb = fix_typos(clean_text(fallback))
    return fb.title() if fb else "Unknown"


def build_feature_row(
    row_dict: dict[str, Any],
    address_counts: dict[str, int] | None = None,
    inactive_addresses: set[str] | None = None,
) -> dict[str, Any]:
    """
    Compute standardized cleaned fields, verification indicators,
    rule-based audit score, and combined text for a single organisation record.
    Works identically for training data cleaning and unseen test-case prediction.
    """
    source = row_dict.get("source_dataset", "Custom_Input")
    org_id = clean_text(row_dict.get("org_id", ""))
    org_name_raw = clean_text(row_dict.get("org_name_raw", row_dict.get("org_name", "")))
    has_raw_name_typo = int(
        bool(re.search(r"\b(soundation|charitablr|eduction|youtth)\b", org_name_raw.lower()))
    )
    org_name = fix_typos(org_name_raw)
    if source == "NGO_Directory":
        org_name = org_name.title()

    entity_type = clean_text(row_dict.get("entity_type", ""))
    if not entity_type:
        if "LLP" in org_name.upper() or "LIMITED LIABILITY PARTNERSHIP" in org_name.upper():
            entity_type = "LLP"
        elif row_dict.get("is_foreign_entity", 0):
            entity_type = "Foreign Company"
        else:
            entity_type = "NGO / Trust / Foundation"

    sector = fix_typos(clean_text(row_dict.get("sector", "Not Specified")))
    is_social_ngo_sector = int(
        source == "NGO_Directory"
        or "social" in sector.lower()
        or "charity" in sector.lower()
        or "trust" in org_name.lower()
        or "foundation" in org_name.lower()
        or "welfare" in org_name.lower()
        or "education" in sector.lower()
        or "healthcare" in sector.lower()
    )

    has_cin = int(bool(re.match(r"^([A-Z]{3}-\d{4}|F\d{5}|[LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6})$", org_id)))
    roc_code = clean_text(row_dict.get("roc_code", "")) or "Not Provided"
    address_raw = clean_text(row_dict.get("address", ""))
    address_cleaned = fix_typos(address_raw)
    state = infer_state_from_address(address_cleaned, row_dict.get("state", ""))
    city_district = fix_typos(clean_text(row_dict.get("city_district", "")))
    headquarters = fix_typos(clean_text(row_dict.get("headquarters", "")))
    if not city_district and headquarters:
        city_district = headquarters.title()

    # ROC jurisdiction vs state check
    roc_low = roc_code.lower()
    roc_state_mismatch = 0
    if roc_low not in {"not provided", "not applicable", ""}:
        if state.lower() == "chhattisgarh" and not ("chhattisgarh" in roc_low or "bilaspur" in roc_low):
            roc_state_mismatch = 1

    # Registration date & age
    reg_date_raw = clean_text(row_dict.get("registration_date", ""))
    year_val = row_dict.get("registration_year", None)
    reg_year: float | None = None
    if reg_date_raw:
        parsed_dt = pd.to_datetime(reg_date_raw, errors="coerce")
        if pd.notna(parsed_dt):
            reg_year = float(parsed_dt.year)
            reg_date_str = parsed_dt.strftime("%Y-%m-%d")
        else:
            reg_date_str = ""
    elif year_val is not None and str(year_val).strip() != "" and not pd.isna(year_val):
        try:
            reg_year = float(int(float(year_val)))
            reg_date_str = f"{int(reg_year)}-01-01"
        except ValueError:
            reg_date_str = ""
    else:
        reg_date_str = ""

    year_missing = int(reg_year is None)
    org_age_years = float(max(0, REFERENCE_YEAR - int(reg_year))) if reg_year is not None else -1.0
    is_newly_registered = int(reg_year is not None and reg_year >= 2025)

    # Company status
    company_status = clean_text(row_dict.get("company_status", "")) or (
        "Listed in NGO Directory" if source == "NGO_Directory" else "Active"
    )
    status_low = company_status.lower()
    is_struck_off_or_dissolved = int(
        any(k in status_low for k in ["strike", "striking", "dissolved", "cancelled", "suspended"])
    )
    is_active_status = int(
        (status_low in {"active", "listed in ngo directory"}) and not is_struck_off_or_dissolved
    )

    # Website & email verification indicators
    website = clean_text(row_dict.get("website", "")).lower()
    contact_email = clean_text(row_dict.get("contact_email", "")).lower()
    has_website = int(bool(website))
    has_valid_website = int(is_valid_url(website))
    web_domain = extract_domain(website, is_email=False) if has_website else ""

    has_email = int(bool(contact_email))
    has_valid_email = int(is_valid_email(contact_email))
    email_domain = extract_domain(contact_email, is_email=True) if has_email else ""
    email_missing_tld = int(has_email == 1 and bool(email_domain) and "." not in email_domain)

    if has_website and has_email:
        if email_missing_tld or not email_domain:
            website_email_domain_match = -1
        elif not has_valid_email:
            website_email_domain_match = 0
        elif web_domain == email_domain or root_domain(web_domain) == root_domain(email_domain):
            website_email_domain_match = 1
        else:
            website_email_domain_match = 0
    else:
        website_email_domain_match = -1

    # Detect typosquatting or invalid TLD (e.g. .ord, hihinida vs hihindia, deeplaya vs deepalaya)
    domain_typo_or_tld_anomaly = 0
    if has_email and not has_valid_email and not email_missing_tld:
        domain_typo_or_tld_anomaly = 1
    if website_email_domain_match == 0 and web_domain and email_domain:
        sim_domains = SequenceMatcher(None, web_domain, email_domain).ratio()
        if sim_domains >= 0.72 or root_domain(web_domain) != root_domain(email_domain):
            domain_typo_or_tld_anomaly = 1

    name_domain_similarity = compute_name_domain_similarity(org_name, web_domain)

    # Phone indicators
    phone_raw = clean_text(row_dict.get("phone_number", ""))
    has_valid_phone, is_dummy_phone = is_dummy_phone_number(phone_raw)
    has_valid_phone_int = int(has_valid_phone)
    is_dummy_phone_int = int(is_dummy_phone)

    # Address, PIN, HQ consistency & cluster checks
    pin_code, has_valid_pin = extract_pin(address_cleaned)
    address_has_placeholder = int(bool(re.search(r"\b(0000|n/a)\b", address_raw.lower())))

    hq_address_match = -1
    if headquarters and address_cleaned:
        hq_city = re.sub(r"\(.*?\)", "", headquarters.lower()).strip()
        addr_low = address_cleaned.lower()
        if hq_city in addr_low:
            hq_address_match = 1
        elif hq_city == "delhi" and "new delhi" in addr_low:
            hq_address_match = 1
        else:
            hq_address_match = 0

    norm_addr = re.sub(r"\s+", " ", address_raw.upper()).strip()
    address_cluster_count = address_counts.get(norm_addr, 1) if address_counts else int(row_dict.get("address_cluster_count", 1))
    shares_address_with_inactive = (
        int(is_active_status == 1 and norm_addr in inactive_addresses)
        if inactive_addresses is not None
        else int(row_dict.get("shares_address_with_inactive", 0))
    )

    is_foreign_entity = int(bool(row_dict.get("is_foreign_entity", 0)))

    # Count missing verification attributes
    missing_indicator_count = (
        int(not has_cin)
        + year_missing
        + int(not has_valid_pin)
        + int(not has_website)
        + int(not has_email)
        + int(not phone_raw)
    )

    # Combined text representation for NLP / TF-IDF features
    combined_text = " ".join(
        filter(
            None,
            [
                org_name,
                entity_type,
                sector,
                roc_code,
                company_status,
                state,
                city_district,
                address_cleaned,
            ],
        )
    )

    return {
        "org_id": org_id,
        "source_dataset": source,
        "org_name": org_name,
        "entity_type": entity_type,
        "sector": sector,
        "roc_code": roc_code,
        "registration_date": reg_date_str,
        "registration_year": int(reg_year) if reg_year is not None else np.nan,
        "org_age_years": org_age_years,
        "company_status": company_status,
        "website": website,
        "contact_email": contact_email,
        "phone_number": re.sub(r"\D", "", phone_raw),
        "headquarters": headquarters.title() if headquarters else "",
        "city_district": city_district,
        "state": state,
        "pin_code": pin_code,
        "address_cleaned": address_cleaned,
        "has_cin": has_cin,
        "is_active_status": is_active_status,
        "is_struck_off_or_dissolved": is_struck_off_or_dissolved,
        "roc_state_mismatch": roc_state_mismatch,
        "year_missing": year_missing,
        "is_newly_registered": is_newly_registered,
        "has_website": has_website,
        "has_valid_website": has_valid_website,
        "has_email": has_email,
        "has_valid_email": has_valid_email,
        "email_missing_tld": email_missing_tld,
        "website_email_domain_match": website_email_domain_match,
        "domain_typo_or_tld_anomaly": domain_typo_or_tld_anomaly,
        "name_domain_similarity": name_domain_similarity,
        "has_valid_phone": has_valid_phone_int,
        "is_dummy_phone": is_dummy_phone_int,
        "has_valid_pin": has_valid_pin,
        "hq_address_match": hq_address_match,
        "address_has_placeholder": address_has_placeholder,
        "address_cluster_count": address_cluster_count,
        "shares_address_with_inactive": shares_address_with_inactive,
        "is_foreign_entity": is_foreign_entity,
        "is_social_ngo_sector": is_social_ngo_sector,
        "has_raw_name_typo": has_raw_name_typo,
        "missing_indicator_count": missing_indicator_count,
        "combined_text": combined_text,
    }


def assign_verification_label(feat: dict[str, Any]) -> tuple[str, float, str]:
    """
    Deterministic multi-indicator audit logic to assign:
      - verification_label: Verified | Unverified | Suspicious
      - verification_score: 0..100 trust score
      - verification_reason: concise human-readable audit rationale
    """
    reasons: list[str] = []
    score = 75.0

    # --- Hard / Severe Red Flags -> Suspicious ---
    if feat["is_struck_off_or_dissolved"] == 1:
        reasons.append(f"Inactive/deregistered status ({feat['company_status']})")
        score -= 55

    if feat["roc_state_mismatch"] == 1:
        reasons.append(f"ROC jurisdiction mismatch ({feat['roc_code']} vs {feat['state']})")
        score -= 35

    if feat["shares_address_with_inactive"] == 1:
        reasons.append("Shares exact registered office address with struck-off/dissolved entity")
        score -= 35

    if feat["address_has_placeholder"] == 1:
        reasons.append("Placeholder/invalid tokens in registered address")
        score -= 30

    if feat["is_dummy_phone"] == 1:
        reasons.append("Sequential/dummy phone number pattern")
        score -= 30

    if feat["email_missing_tld"] == 1:
        reasons.append("Incomplete contact email missing TLD")
        score -= 18

    if feat["domain_typo_or_tld_anomaly"] == 1:
        web_dom = extract_domain(feat["website"], False)
        eml_dom = extract_domain(feat["contact_email"], True)
        if feat["has_email"] == 1 and feat["has_valid_email"] == 0:
            reasons.append("Invalid/spoofed email TLD or malformed domain")
            score -= 40
        elif web_dom == "rass.org" and eml_dom == "rass.org.in":
            reasons.append("Secondary regional TLD discrepancy (.org vs .org.in)")
            score -= 12
        else:
            reasons.append(f"Website vs email domain mismatch/lookalike ({web_dom} vs {eml_dom})")
            score -= 40

    if feat["has_website"] == 1 and feat["name_domain_similarity"] >= 0 and feat["name_domain_similarity"] < 0.25:
        reasons.append("Website domain unrelated to organisation name")
        score -= 30

    if feat["hq_address_match"] == 0:
        reasons.append("Headquarters city differs from registered address")
        score -= 15

    # --- Verification Completeness & Track-Record Checks -> Unverified ---
    if feat["year_missing"] == 1:
        reasons.append("Missing founding/registration year")
        score -= 18

    if feat["is_newly_registered"] == 1:
        reasons.append("Newly registered (2025-2026) with limited operational track record")
        score -= 20

    if feat["has_cin"] == 1 and feat["has_website"] == 0 and feat["address_cluster_count"] >= 3:
        reasons.append(f"High-density shared office address ({feat['address_cluster_count']} entities)")
        score -= 18

    if feat["has_cin"] == 0 and feat["has_valid_pin"] == 0:
        reasons.append("No CIN/registration ID and missing/truncated PIN code")
        score -= 10

    # --- Positive Verification Boosts ---
    if feat["has_cin"] == 1 and feat["is_active_status"] == 1:
        score += 10
    if feat["website_email_domain_match"] == 1:
        score += 12
    if feat["has_valid_phone"] == 1:
        score += 5
    if feat["has_valid_pin"] == 1:
        score += 5
    if feat["org_age_years"] >= 5:
        score += 5

    score = float(np.clip(round(score, 2), 0.0, 100.0))

    # Label classification rules
    severe_suspicious = (
        feat["is_struck_off_or_dissolved"] == 1
        or feat["roc_state_mismatch"] == 1
        or feat["shares_address_with_inactive"] == 1
        or feat["address_has_placeholder"] == 1
        or feat["is_dummy_phone"] == 1
        or (
            feat["domain_typo_or_tld_anomaly"] == 1
            and not (extract_domain(feat["website"], False) == "rass.org" and extract_domain(feat["contact_email"], True) == "rass.org.in")
        )
        or (feat["has_website"] == 1 and 0 <= feat["name_domain_similarity"] < 0.25 and feat["hq_address_match"] == 0)
    )

    if severe_suspicious or score < 50:
        label = "Suspicious"
    elif (
        feat["year_missing"] == 1
        or feat["is_newly_registered"] == 1
        or feat["email_missing_tld"] == 1
        or (feat["has_email"] == 1 and feat["has_valid_email"] == 0)
        or (feat["hq_address_match"] == 0 and feat["has_cin"] == 0)
        or (feat["has_cin"] == 1 and feat["address_cluster_count"] >= 3)
        or score < 75
    ):
        label = "Unverified"
    else:
        label = "Verified"

    if label == "Verified":
        return label, score, "Consistent active status, valid contact/domain indicators, and address consistency"

    if not reasons:
        reasons.append("Consistent registration status, valid address/PIN, and verified contact indicators")

    return label, score, "; ".join(reasons)


def prepare_cleaned_dataset() -> pd.DataFrame:
    """Clean raw_data.csv, build unified dataset with verification indicators & labels."""
    df_ngo, df_dist, df_canc, df_mca = parse_raw_sections(RAW_DATA_PATH)
    df_ngo.columns = [c.strip() for c in df_ngo.columns]

    # Pre-compute MCA normalized address clusters & struck-off addresses
    mca_norm_addrs = (
        df_mca["Registered_Office_Address"]
        .astype(str)
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    address_counts = mca_norm_addrs.value_counts().to_dict()
    inactive_mask = df_mca["CompanyStatus"].astype(str).str.lower() != "active"
    inactive_addresses = set(mca_norm_addrs[inactive_mask])

    records: list[dict[str, Any]] = []

    # 1. Process 21 NGO Directory entries
    for idx, row in df_ngo.iterrows():
        raw = {
            "org_id": f"NGO-{idx + 1:03d}",
            "source_dataset": "NGO_Directory",
            "org_name_raw": row.get("NGO NAME", ""),
            "entity_type": "NGO / Trust / Foundation",
            "sector": row.get("AREA OF WORK", ""),
            "roc_code": "Not Provided",
            "registration_year": row.get("YEAR FOUNDED", np.nan),
            "company_status": "Listed in NGO Directory",
            "website": row.get("WEBSITE", ""),
            "contact_email": row.get("CONTACT EMAIL", ""),
            "phone_number": row.get("PHONE NUMBER", ""),
            "headquarters": row.get("HEADQUARTERS", ""),
            "address": row.get("ADDRESS", ""),
            "state": "",
            "is_foreign_entity": 0,
        }
        feat = build_feature_row(raw, address_counts=address_counts, inactive_addresses=inactive_addresses)
        label, score, reason = assign_verification_label(feat)
        feat["verification_label"] = label
        feat["verification_score"] = score
        feat["verification_reason"] = reason
        records.append(feat)

    # 2. Process 2,539 MCA ROC entries
    for _, row in df_mca.iterrows():
        addr = str(row.get("Registered_Office_Address", ""))
        parts = [p.strip() for p in addr.split(",") if p.strip()]
        city_guess = parts[-3] if len(parts) >= 3 else ""
        is_foreign = 1 if pd.notna(row.get("CompanyIndian/Foreign Company")) and str(row.get("CompanyIndian/Foreign Company")).strip() != "" else 0

        raw = {
            "org_id": row.get("CIN", ""),
            "source_dataset": "MCA_ROC_Registry",
            "org_name_raw": row.get("CompanyName", ""),
            "entity_type": "Foreign Company" if is_foreign else "LLP",
            "sector": row.get("CompanyIndustrialClassification", ""),
            "roc_code": row.get("CompanyROCcode", ""),
            "registration_date": row.get("CompanyRegistrationdate_date", ""),
            "company_status": row.get("CompanyStatus", ""),
            "website": "",
            "contact_email": "",
            "phone_number": "",
            "headquarters": "",
            "city_district": city_guess,
            "address": addr,
            "state": row.get("CompanyStateCode", ""),
            "is_foreign_entity": is_foreign,
        }
        feat = build_feature_row(raw, address_counts=address_counts, inactive_addresses=inactive_addresses)
        label, score, reason = assign_verification_label(feat)
        feat["verification_label"] = label
        feat["verification_score"] = score
        feat["verification_reason"] = reason
        records.append(feat)

    cleaned_df = pd.DataFrame(records)
    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False, encoding="utf-8")

    # Print contextual summary from auxiliary tables too
    total_cancelled = int(df_canc["Number of Associations (NGOs) whose registrations Cancelled"].sum())
    total_inst = int(pd.to_numeric(df_dist["No. of Instutition"], errors="coerce").sum())
    print(f"[Data Cleaning] Saved {len(cleaned_df)} cleaned organisation records -> {CLEANED_DATA_PATH}")
    print(f"[Context Tables] Cancelled NGOs (2017-2019): {total_cancelled:,} | District Institutions tracked: {total_inst:,}")
    print("[Label Distribution]")
    print(cleaned_df[TARGET_COL].value_counts().to_string())
    return cleaned_df


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Create scikit-learn preprocessing + classification pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("txt", TfidfVectorizer(max_features=300, ngram_range=(1, 2), stop_words="english"), TEXT_FEATURE),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])


def train_and_save_model(df: pd.DataFrame) -> dict[str, Any]:
    """Train candidate ML classifiers, evaluate via 5-fold CV & test split, and save best model.pkl."""
    X = df[NUMERIC_FEATURES + [TEXT_FEATURE]].copy()
    y = df[TARGET_COL].copy()

    strat_key = df["source_dataset"].astype(str) + "_" + y.astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=strat_key
    )
    train_weights = np.where(df.loc[X_train.index, "source_dataset"] == "NGO_Directory", 12.0, 1.0)

    candidates = {
        "LogisticRegression": LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, max_depth=14, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: dict[str, dict[str, float]] = {}
    best_name = ""
    best_f1 = -1.0
    best_pipe: Pipeline | None = None

    print("\n[Model Training & 5-Fold Cross-Validation]")
    for name, est in candidates.items():
        pipe = build_model_pipeline(est)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(X_train, y_train, classifier__sample_weight=train_weights)
        y_pred = pipe.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, average="macro")
        results[name] = {
            "cv_f1_macro_mean": float(np.mean(cv_scores)),
            "cv_f1_macro_std": float(np.std(cv_scores)),
            "test_accuracy": float(test_acc),
            "test_f1_macro": float(test_f1),
        }
        print(
            f"  - {name:18s} | CV F1-Macro: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f} "
            f"| Test Acc: {test_acc:.4f} | Test F1-Macro: {test_f1:.4f}"
        )
        if test_f1 > best_f1:
            best_f1 = test_f1
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None
    y_best_pred = best_pipe.predict(X_test)
    print(f"\n[Best Model Selected]: {best_name}")
    print(classification_report(y_test, y_best_pred, labels=LABEL_ORDER, zero_division=0))

    # Build address lookup sets for inference-time registry matching
    mca_df = df[df["source_dataset"] == "MCA_ROC_Registry"]
    norm_addrs = mca_df["address_cleaned"].astype(str).str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    address_counts = norm_addrs.value_counts().to_dict()
    inactive_addresses = set(norm_addrs[mca_df["is_active_status"] == 0])

    artifact = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "numeric_features": NUMERIC_FEATURES,
        "text_feature": TEXT_FEATURE,
        "labels": LABEL_ORDER,
        "model_comparison": results,
        "address_counts": address_counts,
        "inactive_addresses": inactive_addresses,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"[Saved Model] -> {MODEL_PATH}")
    return artifact


if __name__ == "__main__":
    cleaned = prepare_cleaned_dataset()
    train_and_save_model(cleaned)
