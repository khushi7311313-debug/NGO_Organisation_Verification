# NGO & Organisation Verification (`NGO_Organisation_Verification`)

**Member 3 — NGO & Organisation Verification Module**

This module cleans and unifies multi-source NGO and corporate/LLP registration datasets, analyzes registration, website, contact, and institutional verification indicators, trains a multi-class verification model (`Verified`, `Unverified`, `Suspicious`), validates genuine vs. suspicious test cases, and generates an evaluation report with confusion matrix visualizations.

---

## Folder Structure

```text
NGO_Organisation_Verification/
│
├── dataset/
│   ├── raw_data.csv
│   └── cleaned_data.csv
│
├── model/
│   ├── train.py
│   ├── predict.py
│   └── model.pkl
│
├── evaluation/
│   ├── metrics.py
│   ├── confusion_matrix.png
│   └── evaluation_report.pdf
│
└── README.md
```

---

## 1. Dataset Overview & Cleaning (`dataset/raw_data.csv` -> `dataset/cleaned_data.csv`)

`raw_data.csv` contains 4 embedded sections (2,602 total lines):
1. **NGO Directory (21 organisations)**: Name, website, area of work, headquarters, key initiatives, founding year, mission/vision, email, phone, and address.
2. **District-wise Childcare Institutions (35 Karnataka districts)**: Institution counts (720 total), sanctioned strength, and current inmate occupancy.
3. **NGO Registration Cancellations (2017–2019)**: 6,676 cancelled associations (`2017: 4,866`, `2018: 1`, `2019: 1,809`).
4. **MCA ROC Registered Organisations (2,539 entities)**: CIN/LLPIN, ROC code, registration date (2009–2026), registered office address, company status (`Active`, `Strike Off`, `Under process of striking off`, `Converted and Dissolved`, etc.), and industrial classification (including 439 `Community, personal and Social Services` entities).

### Cleaning Steps Performed (`model/train.py`)
- Parsed all 4 raw CSV sections cleanly and unified the **2,560 organisation records** (`21` NGO Directory + `2,539` MCA ROC Registry) into `dataset/cleaned_data.csv`.
- Standardized column names, trimmed trailing whitespace, normalized casing, and fixed spelling typos (`eduction` -> `education`, `charitablr` -> `charitable`, `soundation` -> `foundation`, `ghandinagar` -> `gandhinagar`, `andra pradesh` -> `andhra pradesh`, `chattisgarh` -> `chhattisgarh`).
- Standardized registration dates (`YYYY-MM-DD`), extracted 6-digit Indian PIN codes, standardized states/districts, normalized phone numbers, and preserved raw anomaly flags prior to cleaning.

---

## 2. Verification Indicators & Label Criteria

The pipeline engineers **25 observable verification indicators** per organisation:
- **Registration & Legal Status**: `has_cin`, `is_active_status`, `is_struck_off_or_dissolved`, `roc_state_mismatch` (e.g., `ROC Gwalior` or `ROC Delhi I` on Chhattisgarh addresses), `org_age_years`, `year_missing`, `is_newly_registered` (2025–2026).
- **Website, Domain & Contact Integrity**: `has_website`, `has_valid_website`, `has_email`, `has_valid_email`, `email_missing_tld` (e.g., `info@lightoflifetrust`), `website_email_domain_match`, `domain_typo_or_tld_anomaly` (catches `.ord` spoofed TLDs and lookalike domains like `hihinida.org` vs `hihindia.org`, `deeplaya.org` vs `deepalaya.org`, `careifoundation.org` vs `careindia.org`), `name_domain_similarity` (catches unrelated domain `taaindia.org` for *Disable Welfare Trust of India*).
- **Phone & Address Verification**: `has_valid_phone`, `is_dummy_phone` (catches sequential pattern `912233445566`), `has_valid_pin`, `hq_address_match`, `address_has_placeholder` (`0000`, `n/a`), `address_cluster_count`, and `shares_address_with_inactive`.

### Target Classes (`verification_label`)
| Label | Count | Criteria |
|---|---:|---|
| **Verified** | 1,473 | Active registration/directory record, valid ROC jurisdiction, consistent website/email/phone/PIN/HQ, and established operational history. |
| **Unverified** | 866 | Incomplete KYC/verification evidence: missing founding year, incomplete email missing TLD, newly registered (2025–2026) with limited track record, HQ/address discrepancy without fraud flags, or crowded shared office clusters (`>= 3` entities). |
| **Suspicious** | 221 | High-risk / red-flag indicators: `Strike Off` / `Dissolved` / `Under process of striking off` status, ROC jurisdiction mismatch, sharing exact address with struck-off entities, placeholder address tokens, dummy sequential phone numbers, spoofed `.ord` TLD, or lookalike/mismatched website & email domains. |

---

## 3. Model Architecture & Performance

`model/train.py` uses a `scikit-learn` `ColumnTransformer` (`StandardScaler` + median imputation on 25 numeric verification indicators and `TfidfVectorizer` with 1–2 n-grams on combined organisation text) and evaluates three candidate classifiers using **5-fold Stratified Cross-Validation** and a **held-out 80/20 stratified test split (`n=512`)**:

| Model | 5-Fold CV F1-Macro | Test Accuracy | Test F1-Macro |
|---|---:|---:|---:|
| **LogisticRegression** *(Selected)* | **0.9923 ± 0.0093** | **0.9980** | **0.9985** |
| GradientBoosting | 0.9868 ± 0.0036 | 0.9961 | 0.9937 |
| RandomForest | 0.9712 ± 0.0110 | 0.9883 | 0.9761 |

Held-out test metrics (`evaluation/metrics.py`):
- **Test Accuracy**: `0.9980`
- **Macro Precision**: `0.9989`
- **Macro Recall**: `0.9981`
- **Macro F1-Score**: `0.9985`
- **Macro ROC-AUC (OvR)**: `0.9968`

In inference (`model/predict.py`), the hybrid verification engine pairs `model.pkl` probability predictions with deterministic compliance guardrails and outputs an auditable `0–100` trust score plus human-readable risk reasons.

---

## 4. How to Run

Run commands from inside `NGO_Organisation_Verification/`:

### Requirements & Installation

Install the project dependencies with:

```bash
pip install -r requirements.txt
```

```bash
# 1. Clean raw_data.csv -> cleaned_data.csv and train model.pkl
python model/train.py

# 2. Run the 12 genuine, unverified & suspicious test cases
python model/predict.py

# 3. Predict verification status for a custom organisation
python model/predict.py --org-name "Seva Trust" --website "https://sevatrust.org" \
  --email "info@sevatrust.org" --phone "919825012345" --year 2010 \
  --headquarters "Rajkot" --address "MG Road, Rajkot, Gujarat 360001"

# 4. Generate confusion_matrix.png and evaluation_report.pdf
python evaluation/metrics.py
```

---

## 5. Test Cases Summary (`model/predict.py`)

All **12/12 test cases** pass expected verification labels:
- **Genuine (`Verified`)**: `Shree Bolbala Charitable Trust`, `Navjyoti Rural Education Trust`, `SIRSANT AND SEHGAL SOLUTIONS LLP`.
- **Incomplete (`Unverified`)**: `Udgam Charitable Trust` (missing founding year & PIN), `Light Of Life Trust` (email missing `.org` TLD), `SEVA BHARATI INNOVATION LLP` (newly registered 2026 entity).
- **Suspicious (`Suspicious`)**: `Happy Faces Foundation` (`.ord` TLD spoof), `Hand In Hand India` (`hihinida.org` typosquatting), `Shrimad Rajchandra Love And Care` (dummy sequential phone `912233445566` + HQ mismatch), `Disable Welfare Trust Of India` (unrelated `taaindia.org` domain + HQ mismatch), `YAMUNA TECHNO-CONSULTANTS LLP` (`Strike Off`), and `BIG BAKALA LLP` (`ROC Gwalior` jurisdiction mismatch).
