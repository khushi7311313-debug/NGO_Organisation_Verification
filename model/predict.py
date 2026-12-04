"""
NGO & Organisation Verification — Prediction & Test Case Verification Suite
=========================================================================
Loads `model/model.pkl`, extracts verification indicators for any NGO or
registered organisation, runs ML prediction + rule-based audit explanation,
and executes comprehensive test cases for Genuine (Verified), Incomplete
(Unverified), and Fraudulent/High-Risk (Suspicious) organisations.

Usage:
    python model/predict.py
    python model/predict.py --org-name "Seva Trust" --website "https://sevatrust.org" \
        --email "info@sevatrust.org" --phone "919825012345" --year 2010 \
        --headquarters "Rajkot" --address "MG Road, Rajkot, Gujarat 360001"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from train import (  # noqa: E402
    MODEL_PATH,
    NUMERIC_FEATURES,
    TEXT_FEATURE,
    assign_verification_label,
    build_feature_row,
)


def load_model_artifact(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load trained verification model pipeline and registry lookup metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python model/train.py` first."
        )
    return joblib.load(model_path)


def predict_organisation(record: dict[str, Any], artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    """Predict verification status (`Verified`, `Unverified`, `Suspicious`) with probabilities & rationale."""
    if artifact is None:
        artifact = load_model_artifact()

    feat = build_feature_row(
        record,
        address_counts=artifact.get("address_counts"),
        inactive_addresses=artifact.get("inactive_addresses"),
    )
    audit_label, audit_score, audit_reason = assign_verification_label(feat)

    X_input = pd.DataFrame([{col: feat[col] for col in NUMERIC_FEATURES + [TEXT_FEATURE]}])
    pipeline = artifact["pipeline"]
    ml_pred_label = str(pipeline.predict(X_input)[0])
    probs = pipeline.predict_proba(X_input)[0]
    classes = list(pipeline.classes_)
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

    # Hybrid Verification Decision: combine ML prediction with deterministic compliance guardrails
    final_label = ml_pred_label
    if audit_label == "Suspicious":
        final_label = "Suspicious"
    elif ml_pred_label == "Verified" and audit_label == "Unverified":
        final_label = "Unverified"

    return {
        "org_id": feat["org_id"] or "NEW-INPUT",
        "org_name": feat["org_name"],
        "predicted_label": final_label,
        "ml_predicted_label": ml_pred_label,
        "confidence": round(float(max(probs)), 4),
        "probabilities": prob_map,
        "audit_label": audit_label,
        "audit_score": audit_score,
        "verification_indicators": {
            "has_cin": feat["has_cin"],
            "is_active_status": feat["is_active_status"],
            "roc_state_mismatch": feat["roc_state_mismatch"],
            "email_missing_tld": feat["email_missing_tld"],
            "website_email_domain_match": feat["website_email_domain_match"],
            "domain_typo_or_tld_anomaly": feat["domain_typo_or_tld_anomaly"],
            "name_domain_similarity": feat["name_domain_similarity"],
            "has_valid_phone": feat["has_valid_phone"],
            "is_dummy_phone": feat["is_dummy_phone"],
            "has_valid_pin": feat["has_valid_pin"],
            "hq_address_match": feat["hq_address_match"],
            "shares_address_with_inactive": feat["shares_address_with_inactive"],
            "address_cluster_count": feat["address_cluster_count"],
        },
        "audit_reason": audit_reason,
    }


def get_test_cases() -> list[dict[str, Any]]:
    """Curated test suite covering Genuine, Unverified, and Suspicious NGOs & organisations."""
    return [
        # --- GENUINE / VERIFIED TEST CASES ---
        {
            "case_id": "TC-01",
            "expected": "Verified",
            "scenario": "Genuine established NGO with matching domain, email, valid phone, HQ & PIN",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Shree Bolbala Charitable Trust",
                "website": "https://www.bolbalatrust.com",
                "contact_email": "info@bolbalatrust.com",
                "phone_number": "919374442044",
                "registration_year": 1991,
                "headquarters": "Rajkot",
                "address": "Bolbala Seva Sankul, 3 Milipara Main Road, Rajkot 360002",
                "sector": "education,healthcare,women empowerment",
            },
        },
        {
            "case_id": "TC-02",
            "expected": "Verified",
            "scenario": "Genuine new-input NGO with complete registration & contact consistency",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Navjyoti Rural Education Trust",
                "website": "https://navjyotitrust.org",
                "contact_email": "contact@navjyotitrust.org",
                "phone_number": "919825045678",
                "registration_year": 2008,
                "headquarters": "Vadodara",
                "address": "42 Alkapuri Society, Vadodara, Gujarat 390007",
                "sector": "education,rural development",
            },
        },
        {
            "case_id": "TC-03",
            "expected": "Verified",
            "scenario": "Genuine active MCA social-sector LLP with valid ROC Chhattisgarh & PIN",
            "record": {
                "source_dataset": "MCA_ROC_Registry",
                "org_id": "AAQ-9975",
                "org_name": "SIRSANT AND SEHGAL SOLUTIONS LLP",
                "roc_code": "ROC Chhattisgarh",
                "registration_date": "2019-11-08",
                "company_status": "Active",
                "address": "C/o Ratan Bala Yadeo, Borsi Road, Adarsh Nagar, Durg, Chhattisgarh, India-491001",
                "state": "Chhattisgarh",
                "sector": "Community, personal and Social Services",
            },
        },
        # --- UNVERIFIED TEST CASES ---
        {
            "case_id": "TC-04",
            "expected": "Unverified",
            "scenario": "NGO missing founding year and PIN code (incomplete KYC)",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Udgam Charitable Trust",
                "website": "https://www.udgam.org",
                "contact_email": "info@udgam.org",
                "phone_number": "919427380788",
                "registration_year": None,
                "headquarters": "Gandhinagar",
                "address": "Sector 8B, Gandhinagar, Gujarat",
                "sector": "education,health,women empowerment",
            },
        },
        {
            "case_id": "TC-05",
            "expected": "Unverified",
            "scenario": "NGO with malformed email missing TLD (info@lightoflifetrust)",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Light of Life Trust",
                "website": "https://www.lightoflifetrust.org",
                "contact_email": "info@lightoflifetrust",
                "phone_number": "912025510468",
                "registration_year": 2002,
                "headquarters": "Pune",
                "address": "Pune, Maharashtra",
                "sector": "education,livelihood",
            },
        },
        {
            "case_id": "TC-06",
            "expected": "Unverified",
            "scenario": "Newly registered 2026 LLP without established track record or web presence",
            "record": {
                "source_dataset": "MCA_ROC_Registry",
                "org_id": "ACZ-9901",
                "org_name": "SEVA BHARATI INNOVATION LLP",
                "roc_code": "ROC Chhattisgarh",
                "registration_date": "2026-06-15",
                "company_status": "Active",
                "address": "Plot 12, Sector 4, Shankar Nagar, Raipur, Chhattisgarh, India-492001",
                "state": "Chhattisgarh",
                "sector": "Community, personal and Social Services",
            },
        },
        # --- SUSPICIOUS TEST CASES ---
        {
            "case_id": "TC-07",
            "expected": "Suspicious",
            "scenario": "Spoofed/invalid email TLD (.ord) and domain mismatch with org name typo",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Happy Faces Soundation",
                "website": "https://happyfacesvadodara.com",
                "contact_email": "info@happyfacesvadodara.ord",
                "phone_number": "919925540744",
                "registration_year": 2018,
                "headquarters": "Vadodara",
                "address": "309 Vinayak Commercial Complex, Manjalpur, Vadodara - 390011",
                "sector": "women empowerment,child welfare",
            },
        },
        {
            "case_id": "TC-08",
            "expected": "Suspicious",
            "scenario": "Typosquatted email domain (hihinida.org vs hihindia.org)",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Hand in Hand India",
                "website": "https://www.hihindia.org",
                "contact_email": "info@hihinida.org",
                "phone_number": "914442031500",
                "registration_year": 2002,
                "headquarters": "Kanchipuram",
                "address": "Kanchipuram, Tamil Nadu",
                "sector": "women empowerment,livelihood",
            },
        },
        {
            "case_id": "TC-09",
            "expected": "Suspicious",
            "scenario": "Dummy sequential phone (912233445566) + HQ/Address city conflict",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Shrimad Rajchandra Love and Care",
                "website": "https://www.loveandcare.srmd.org",
                "contact_email": "contact@srmd.org",
                "phone_number": "912233445566",
                "registration_year": 2004,
                "headquarters": "Valsad",
                "address": "Patel Chambers, 3rd Floor, Plot No. 13, Mumbai - 400004",
                "sector": "healthcare,education,animal welfare",
            },
        },
        {
            "case_id": "TC-10",
            "expected": "Suspicious",
            "scenario": "Domain unrelated to NGO name (taaindia.org) + Surat/Pune location mismatch",
            "record": {
                "source_dataset": "NGO_Directory",
                "org_name": "Disable Welfare Trust of India",
                "website": "https://www.taaindia.org",
                "contact_email": "susan@taaindia.org",
                "phone_number": "917073044452",
                "registration_year": 1991,
                "headquarters": "Surat",
                "address": "Pune, Maharashtra",
                "sector": "disability support,education",
            },
        },
        {
            "case_id": "TC-11",
            "expected": "Suspicious",
            "scenario": "Struck-off MCA organisation operating at shell-cluster address",
            "record": {
                "source_dataset": "MCA_ROC_Registry",
                "org_id": "AAA-3426",
                "org_name": "YAMUNA TECHNO-CONSULTANTS LLP",
                "roc_code": "ROC Chhattisgarh",
                "registration_date": "2011-01-18",
                "company_status": "Strike Off",
                "address": "HIRA ARCADE, NEAR NEW BUS STAND PANDRI, RAIPUR,RAIPUR,Raipur,Chattisgarh,India-492001",
                "state": "Chhattisgarh",
                "sector": "Community, personal and Social Services",
            },
        },
        {
            "case_id": "TC-12",
            "expected": "Suspicious",
            "scenario": "Active entity with ROC jurisdiction mismatch (ROC Gwalior for Chhattisgarh)",
            "record": {
                "source_dataset": "MCA_ROC_Registry",
                "org_id": "AAZ-8924",
                "org_name": "BIG BAKALA LLP",
                "roc_code": "ROC Gwalior",
                "registration_date": "2021-12-15",
                "company_status": "Active",
                "address": "LIG 148, Sector 2, Shankar Nagar, Raipur, Chhattisgarh, India-492001",
                "state": "Chhattisgarh",
                "sector": "Business Services",
            },
        },
    ]


def run_test_suite() -> None:
    """Execute all genuine, unverified, and suspicious test cases and report accuracy."""
    artifact = load_model_artifact()
    cases = get_test_cases()
    print(f"\nLoaded Model: {artifact['model_name']} ({MODEL_PATH})")
    print("=" * 105)
    print(f"{'ID':<6} {'Expected':<11} {'Predicted':<11} {'Conf':<6} {'Score':<6} {'Organisation':<35} {'Key Reason'}")
    print("-" * 105)

    passed = 0
    for tc in cases:
        res = predict_organisation(tc["record"], artifact=artifact)
        ok = res["predicted_label"] == tc["expected"]
        passed += int(ok)
        status_mark = "PASS" if ok else "FAIL"
        reason_short = res["audit_reason"][:48] + ("..." if len(res["audit_reason"]) > 48 else "")
        print(
            f"{tc['case_id']:<6} {tc['expected']:<11} {res['predicted_label']:<11} "
            f"{res['confidence']:<6.2f} {res['audit_score']:<6.1f} {res['org_name'][:34]:<35} "
            f"[{status_mark}] {reason_short}"
        )

    print("=" * 105)
    print(f"Test Suite Summary: {passed}/{len(cases)} test cases matched expected verification labels.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict NGO/Organisation verification status.")
    parser.add_argument("--org-name", type=str, help="Organisation name")
    parser.add_argument("--website", type=str, default="", help="Organisation website URL")
    parser.add_argument("--email", type=str, default="", help="Contact email")
    parser.add_argument("--phone", type=str, default="", help="Contact phone number")
    parser.add_argument("--year", type=int, default=None, help="Founding/registration year")
    parser.add_argument("--cin", type=str, default="", help="CIN / LLPIN / Registration ID")
    parser.add_argument("--roc", type=str, default="Not Provided", help="ROC code")
    parser.add_argument("--status", type=str, default="", help="Company / registration status")
    parser.add_argument("--headquarters", type=str, default="", help="Headquarters city")
    parser.add_argument("--address", type=str, default="", help="Registered address")
    parser.add_argument("--state", type=str, default="", help="State")
    parser.add_argument("--sector", type=str, default="Community, personal and Social Services", help="Sector")
    args = parser.parse_args()

    if args.org_name:
        source = "MCA_ROC_Registry" if args.cin else "NGO_Directory"
        record = {
            "source_dataset": source,
            "org_id": args.cin,
            "org_name": args.org_name,
            "website": args.website,
            "contact_email": args.email,
            "phone_number": args.phone,
            "registration_year": args.year,
            "roc_code": args.roc,
            "company_status": args.status or ("Active" if args.cin else "Listed in NGO Directory"),
            "headquarters": args.headquarters,
            "address": args.address,
            "state": args.state,
            "sector": args.sector,
        }
        result = predict_organisation(record)
        for k, v in result.items():
            print(f"{k}: {v}")
    else:
        run_test_suite()


if __name__ == "__main__":
    main()
