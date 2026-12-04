"""
NGO & Organisation Verification — Model Evaluation & PDF Report Generator
=======================================================================
Evaluates `model/model.pkl` against `dataset/cleaned_data.csv` (stratified 80/20
held-out test split + 5-fold CV summary), inspects registration/website/district/
cancellation indicators from `dataset/raw_data.csv`, runs the test-case suite,
and generates:
  - `evaluation/confusion_matrix.png`
  - `evaluation/evaluation_report.pdf`
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
EVAL_DIR = BASE_DIR / "evaluation"
RAW_DATA_PATH = BASE_DIR / "dataset" / "raw_data.csv"
CLEANED_DATA_PATH = BASE_DIR / "dataset" / "cleaned_data.csv"
MODEL_PATH = MODEL_DIR / "model.pkl"
CM_PATH = EVAL_DIR / "confusion_matrix.png"
REPORT_PATH = EVAL_DIR / "evaluation_report.pdf"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from predict import get_test_cases, predict_organisation  # noqa: E402
from train import LABEL_ORDER, NUMERIC_FEATURES, TARGET_COL, TEXT_FEATURE, parse_raw_sections  # noqa: E402


def compute_evaluation_metrics() -> dict[str, Any]:
    """Load cleaned dataset and trained model, compute held-out test metrics."""
    df = pd.read_csv(CLEANED_DATA_PATH)
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]

    X = df[NUMERIC_FEATURES + [TEXT_FEATURE]].copy()
    y = df[TARGET_COL].copy()

    strat_key = df["source_dataset"].astype(str) + "_" + y.astype(str)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=strat_key
    )

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)
    classes = list(pipeline.classes_)

    # Reorder probabilities to match LABEL_ORDER for ROC-AUC calculation
    order_idx = [classes.index(lbl) for lbl in LABEL_ORDER]
    y_prob_ordered = y_prob[:, order_idx]

    cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0)

    try:
        roc_auc = roc_auc_score(
            pd.get_dummies(y_test)[LABEL_ORDER].values,
            y_prob_ordered,
            multi_class="ovr",
            average="macro",
        )
    except Exception:
        roc_auc = float("nan")

    report_dict = classification_report(
        y_test, y_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )

    # Extract top feature importances if supported by classifier
    clf = pipeline.named_steps["classifier"]
    pre = pipeline.named_steps["preprocessor"]
    txt_names = [f"tfidf:{w}" for w in pre.named_transformers_["txt"].get_feature_names_out()]
    all_feature_names = NUMERIC_FEATURES + txt_names

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.mean(np.abs(clf.coef_), axis=0)
    else:
        importances = np.zeros(len(all_feature_names))

    top_idx = np.argsort(importances)[::-1][:15]
    top_features = [(all_feature_names[i], float(importances[i])) for i in top_idx]

    return {
        "df": df,
        "artifact": artifact,
        "y_test": y_test,
        "y_pred": y_pred,
        "cm": cm,
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "roc_auc_ovr": float(roc_auc),
        "report_dict": report_dict,
        "top_features": top_features,
    }


def save_confusion_matrix_plot(cm: np.ndarray, acc: float, f1_macro: float, model_name: str) -> None:
    """Render and save a clean, annotated confusion matrix PNG."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=180)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Percentage (%)", fontsize=10)

    ax.set(
        xticks=np.arange(len(LABEL_ORDER)),
        yticks=np.arange(len(LABEL_ORDER)),
        xticklabels=LABEL_ORDER,
        yticklabels=LABEL_ORDER,
        ylabel="Actual Label",
        xlabel="Predicted Label",
        title=f"NGO & Organisation Verification Confusion Matrix\nModel: {model_name} | Accuracy: {acc:.2%} | Macro F1: {f1_macro:.4f}",
    )
    ax.title.set_fontsize(11.5)
    ax.title.set_fontweight("bold")
    plt.setp(ax.get_xticklabels(), fontsize=10, fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontsize=10, fontweight="bold")

    thresh = 50.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_pct[i, j] > thresh else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=10.5,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(CM_PATH, dpi=180)
    plt.close(fig)
    print(f"[Saved Confusion Matrix] -> {CM_PATH}")


def generate_pdf_report(metrics: dict[str, Any]) -> None:
    """Build a multi-page professional PDF evaluation report."""
    df: pd.DataFrame = metrics["df"]
    artifact: dict[str, Any] = metrics["artifact"]
    report_dict: dict[str, Any] = metrics["report_dict"]
    cm: np.ndarray = metrics["cm"]
    _, df_dist, df_canc, _ = parse_raw_sections(RAW_DATA_PATH)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with PdfPages(REPORT_PATH) as pdf:
        # ------------------------------------------------------------------
        # PAGE 1: Executive Summary & Model Comparison
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "Member 3 — NGO & Organisation Verification\nModel Evaluation & Dataset Audit Report",
            fontsize=16,
            fontweight="bold",
            y=0.96,
            color="#102a43",
        )

        # Summary text block
        ax_txt = fig.add_axes([0.06, 0.54, 0.88, 0.34])
        ax_txt.axis("off")
        ngo_count = int((df["source_dataset"] == "NGO_Directory").sum())
        mca_count = int((df["source_dataset"] == "MCA_ROC_Registry").sum())
        lbl_counts = df[TARGET_COL].value_counts().to_dict()
        total_canc = int(df_canc["Number of Associations (NGOs) whose registrations Cancelled"].sum())
        total_inst = int(pd.to_numeric(df_dist["No. of Instutition"], errors="coerce").sum())

        summary_lines = [
            f"1. Unified Dataset Summary (cleaned_data.csv): {len(df):,} total organisations",
            f"   • NGO Directory Records: {ngo_count} | MCA/ROC Registered Organisations: {mca_count:,}",
            f"   • Auxiliary Context Tables: {total_canc:,} NGO cancellations (2017–2019); {total_inst:,} district childcare institutions",
            f"   • Label Distribution: Verified = {lbl_counts.get('Verified', 0):,} | "
            f"Unverified = {lbl_counts.get('Unverified', 0):,} | Suspicious = {lbl_counts.get('Suspicious', 0):,}",
            "",
            "2. Data Cleaning & Verification Indicator Engineering:",
            "   • Standardized whitespace, case, dates, PINs; fixed spelling typos (e.g., 'eduction' -> 'education',",
            "     'charitablr' -> 'charitable', 'soundation' -> 'foundation') while preserving raw anomaly flags.",
            "   • Engineered 24+ verification indicators: CIN/LLPIN validity, CompanyStatus, ROC-vs-State jurisdiction check,",
            "     website/email syntax & TLD check (.ord / missing TLD), domain lookalike/typosquatting check,",
            "     org-name-to-domain similarity, dummy phone detection, HQ-address match, and shell-office clustering.",
            "",
            f"3. Held-Out Test Performance (Best Model: {artifact['model_name']} | 80/20 Stratified Split, n={len(metrics['y_test'])})",
            f"   • Accuracy: {metrics['accuracy']:.4f}   |   Macro F1: {metrics['f1_macro']:.4f}   |   "
            f"Weighted F1: {metrics['f1_weighted']:.4f}   |   Macro ROC-AUC (OvR): {metrics['roc_auc_ovr']:.4f}",
        ]
        ax_txt.text(
            0.0, 0.98, "\n".join(summary_lines),
            va="top", ha="left", fontsize=9.8, family="DejaVu Sans",
            color="#243b53", linespacing=1.42,
        )

        # Model Comparison Table
        ax_tbl = fig.add_axes([0.06, 0.25, 0.88, 0.24])
        ax_tbl.axis("off")
        ax_tbl.set_title("Candidate Model Comparison (5-Fold Stratified CV & Held-Out Test Set)", loc="left", fontsize=11, fontweight="bold", color="#102a43")
        comp = artifact["model_comparison"]
        rows = []
        for mname, stats in comp.items():
            rows.append([
                mname + (" *" if mname == artifact["model_name"] else ""),
                f"{stats['cv_f1_macro_mean']:.4f} ± {stats['cv_f1_macro_std']:.4f}",
                f"{stats['test_accuracy']:.4f}",
                f"{stats['test_f1_macro']:.4f}",
            ])
        table = ax_tbl.table(
            cellText=rows,
            colLabels=["Model", "5-Fold CV F1-Macro", "Test Accuracy", "Test F1-Macro"],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1.0, 1.7)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#102a43")
                cell.set_text_props(color="white", fontweight="bold")
            elif "*" in rows[r - 1][0]:
                cell.set_facecolor("#e6f4ea")

        # Per-class Table
        ax_cls = fig.add_axes([0.06, 0.05, 0.88, 0.18])
        ax_cls.axis("off")
        ax_cls.set_title("Per-Class Test Set Classification Metrics", loc="left", fontsize=11, fontweight="bold", color="#102a43")
        cls_rows = []
        for lbl in LABEL_ORDER:
            rdict = report_dict[lbl]
            cls_rows.append([
                lbl,
                f"{rdict['precision']:.4f}",
                f"{rdict['recall']:.4f}",
                f"{rdict['f1-score']:.4f}",
                f"{int(rdict['support'])}",
            ])
        tbl2 = ax_cls.table(
            cellText=cls_rows,
            colLabels=["Verification Class", "Precision", "Recall", "F1-Score", "Support"],
            loc="center",
            cellLoc="center",
        )
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(9.5)
        tbl2.scale(1.0, 1.55)
        for (r, c), cell in tbl2.get_celld().items():
            if r == 0:
                cell.set_facecolor("#334e68")
                cell.set_text_props(color="white", fontweight="bold")

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 2: Confusion Matrix & Feature Importances
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(
            "Confusion Matrix & Top Verification Indicators",
            fontsize=15, fontweight="bold", y=0.96, color="#102a43",
        )

        ax_cm = fig.add_axes([0.06, 0.28, 0.43, 0.56])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
        im = ax_cm.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        ax_cm.set(
            xticks=np.arange(len(LABEL_ORDER)),
            yticks=np.arange(len(LABEL_ORDER)),
            xticklabels=LABEL_ORDER,
            yticklabels=LABEL_ORDER,
            xlabel="Predicted Label",
            ylabel="Actual Label",
            title=f"Confusion Matrix ({artifact['model_name']})",
        )
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_cm.text(
                    j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm_pct[i, j] > 50 else "#1a1a1a",
                    fontsize=9.5, fontweight="bold",
                )

        ax_fi = fig.add_axes([0.58, 0.14, 0.38, 0.72])
        top_feats = metrics["top_features"][:12][::-1]
        names = [f[0].replace("tfidf:", "txt:") for f in top_feats]
        vals = [f[1] for f in top_feats]
        ax_fi.barh(names, vals, color="#2b6cb0")
        ax_fi.set_title("Top 12 Feature Importances", fontsize=11.5, fontweight="bold", color="#102a43")
        ax_fi.set_xlabel("Relative Importance")
        ax_fi.tick_params(axis="y", labelsize=8.5)
        ax_fi.grid(axis="x", linestyle="--", alpha=0.4)

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 3: Registration, Cancellations & District Institutional Indicators
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(
            "Verification Indicators & Contextual Risk Analysis",
            fontsize=15, fontweight="bold", y=0.96, color="#102a43",
        )

        # Plot 1: Label Distribution by Source Dataset
        ax1 = fig.add_axes([0.07, 0.53, 0.40, 0.34])
        lbl_series = df[TARGET_COL].value_counts().reindex(LABEL_ORDER, fill_value=0)
        colors = ["#2f855a", "#d69e2e", "#c53030"]
        bars = ax1.bar(lbl_series.index, lbl_series.values, color=colors)
        ax1.set_title("Overall Verification Label Counts", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Organisations")
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 20, f"{int(b.get_height())}", ha="center", fontsize=9, fontweight="bold")

        # Plot 2: Registration Year Trend vs Verification Label
        ax2 = fig.add_axes([0.55, 0.53, 0.40, 0.34])
        mca_years = df[(df["source_dataset"] == "MCA_ROC_Registry") & (df["registration_year"].notna())].copy()
        yr_tbl = pd.crosstab(mca_years["registration_year"].astype(int), mca_years[TARGET_COL]).reindex(columns=LABEL_ORDER, fill_value=0)
        yr_tbl.plot(kind="bar", stacked=True, color=colors, ax=ax2, legend=True)
        ax2.set_title("MCA Organisations by Registration Year", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Registration Year")
        ax2.set_ylabel("Count")
        ax2.tick_params(axis="x", labelsize=7.5, rotation=45)

        # Plot 3: NGO Cancellations (2017-2019)
        ax3 = fig.add_axes([0.07, 0.09, 0.40, 0.32])
        c_years = df_canc["Calendar Year"].astype(str)
        c_vals = df_canc["Number of Associations (NGOs) whose registrations Cancelled"]
        b3 = ax3.bar(c_years, c_vals, color="#c53030")
        ax3.set_title("Cancelled NGO Registrations (2017–2019)", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Cancelled Associations")
        for b in b3:
            ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 80, f"{int(b.get_height()):,}", ha="center", fontsize=9, fontweight="bold")

        # Plot 4: Karnataka District Institutional Capacity vs Inmates (Top 8 by Sanctioned Strength)
        ax4 = fig.add_axes([0.55, 0.09, 0.40, 0.32])
        df_dist_clean = df_dist.copy()
        df_dist_clean["Sanction"] = pd.to_numeric(df_dist_clean["Sanction strength"], errors="coerce").fillna(0)
        df_dist_clean["Inmates"] = pd.to_numeric(df_dist_clean["No.of Inmates"], errors="coerce").fillna(0)
        top_d = df_dist_clean.nlargest(8, "Sanction")
        x_pos = np.arange(len(top_d))
        w = 0.38
        ax4.bar(x_pos - w / 2, top_d["Sanction"], width=w, label="Sanction Strength", color="#3182ce")
        ax4.bar(x_pos + w / 2, top_d["Inmates"], width=w, label="No. of Inmates", color="#dd6b20")
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(top_d["Districts"], rotation=30, ha="right", fontsize=8)
        ax4.set_title("Top Districts: Sanctioned Capacity vs Inmates", fontsize=11, fontweight="bold")
        ax4.legend(fontsize=8)

        pdf.savefig(fig)
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 4: NGO Directory Audit & Genuine/Suspicious Test Cases
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(
            "NGO Directory Verification Audit & Test Case Results",
            fontsize=15, fontweight="bold", y=0.96, color="#102a43",
        )

        # Table 1: Test Cases
        ax_tc = fig.add_axes([0.04, 0.44, 0.92, 0.45])
        ax_tc.axis("off")
        ax_tc.set_title("Test Case Verification Suite (Genuine, Unverified & Suspicious Organisations)", loc="left", fontsize=11, fontweight="bold", color="#102a43")

        tc_rows = []
        for tc in get_test_cases():
            res = predict_organisation(tc["record"], artifact=artifact)
            match_str = "PASS" if res["predicted_label"] == tc["expected"] else "FAIL"
            tc_rows.append([
                tc["case_id"],
                res["org_name"][:30],
                tc["expected"],
                res["predicted_label"],
                f"{res['confidence']:.2f}",
                f"{res['audit_score']:.0f}",
                match_str,
            ])
        t_tc = ax_tc.table(
            cellText=tc_rows,
            colLabels=["ID", "Organisation", "Expected", "Predicted", "Conf", "Score", "Status"],
            loc="center",
            cellLoc="center",
        )
        t_tc.auto_set_font_size(False)
        t_tc.set_fontsize(8.3)
        t_tc.scale(1.0, 1.35)
        for (r, c), cell in t_tc.get_celld().items():
            if r == 0:
                cell.set_facecolor("#102a43")
                cell.set_text_props(color="white", fontweight="bold")
            elif c == 6:
                val = tc_rows[r - 1][6]
                cell.set_facecolor("#d4edda" if val == "PASS" else "#f8d7da")

        # Summary of NGO Directory Audit
        ax_ngo = fig.add_axes([0.04, 0.06, 0.92, 0.34])
        ax_ngo.axis("off")
        ax_ngo.set_title("21 NGO Directory Organisations — Audit Highlights", loc="left", fontsize=11, fontweight="bold", color="#102a43")
        ngo_df = df[df["source_dataset"] == "NGO_Directory"]
        ngo_summary = ngo_df[TARGET_COL].value_counts().to_dict()
        susp_ngos = ngo_df[ngo_df[TARGET_COL] == "Suspicious"][["org_name", "verification_reason"]]
        unv_ngos = ngo_df[ngo_df[TARGET_COL] == "Unverified"][["org_name", "verification_reason"]]

        lines = [
            f"NGO Directory Breakdown (n={len(ngo_df)}): Verified={ngo_summary.get('Verified', 0)}, "
            f"Unverified={ngo_summary.get('Unverified', 0)}, Suspicious={ngo_summary.get('Suspicious', 0)}",
            "",
            "Flagged Suspicious NGOs:",
        ]
        for _, r in susp_ngos.iterrows():
            lines.append(f"  • {r['org_name']}: {r['verification_reason']}")
        lines.append("")
        lines.append("Flagged Unverified NGOs:")
        for _, r in unv_ngos.iterrows():
            lines.append(f"  • {r['org_name']}: {r['verification_reason']}")

        ax_ngo.text(0.0, 0.95, "\n".join(lines), va="top", ha="left", fontsize=8.3, color="#243b53", linespacing=1.35)

        pdf.savefig(fig)
        plt.close(fig)

    print(f"[Saved Evaluation Report] -> {REPORT_PATH}")


def main() -> None:
    metrics = compute_evaluation_metrics()
    print("\n=== NGO & Organisation Verification — Evaluation Metrics ===")
    print(f"Model Name       : {metrics['artifact']['model_name']}")
    print(f"Test Accuracy    : {metrics['accuracy']:.4f}")
    print(f"Macro Precision  : {metrics['precision_macro']:.4f}")
    print(f"Macro Recall     : {metrics['recall_macro']:.4f}")
    print(f"Macro F1-Score   : {metrics['f1_macro']:.4f}")
    print(f"Weighted F1-Score: {metrics['f1_weighted']:.4f}")
    print(f"Macro ROC-AUC OvR: {metrics['roc_auc_ovr']:.4f}")
    print("\nClassification Report:")
    print(classification_report(metrics["y_test"], metrics["y_pred"], labels=LABEL_ORDER, zero_division=0))

    save_confusion_matrix_plot(
        metrics["cm"],
        metrics["accuracy"],
        metrics["f1_macro"],
        metrics["artifact"]["model_name"],
    )
    generate_pdf_report(metrics)


if __name__ == "__main__":
    main()
