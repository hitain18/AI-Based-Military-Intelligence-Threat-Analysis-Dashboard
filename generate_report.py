"""
generate_report.py
--------------------
Standalone script that generates a summary intelligence report (report.pdf)
from the current dataset and trained model metrics. This mirrors the
"Intelligence Report" page of the Streamlit app but produces a downloadable
PDF artifact suitable for offline distribution/submission.

Run:
    python generate_report.py
"""

import datetime
import json
import os

import numpy as np
import pandas as pd
from fpdf import FPDF

DATA_PATH = "dataset/incidents.csv"
METRICS_PATH = "models/metrics.json"
OUTPUT_PATH = "report.pdf"


# ----------------------------------------------------------------------
# Lightweight analytics helpers (duplicated from utils.py without the
# streamlit dependency, so this script can run standalone / headless).
# ----------------------------------------------------------------------
def compute_anomalies(df: pd.DataFrame, z_thresh: float = 2.5) -> pd.DataFrame:
    work = df.copy()
    mean_c = work["Casualties"].mean()
    std_c = work["Casualties"].std() or 1
    work["Casualty_Z"] = (work["Casualties"] - mean_c) / std_c
    return work[work["Casualty_Z"].abs() >= z_thresh].sort_values(
        "Casualty_Z", ascending=False
    )


def country_risk_ranking(df: pd.DataFrame) -> pd.DataFrame:
    weight_map = {"Low": 1, "Medium": 2, "High": 3}
    work = df.copy()
    work["Threat_Weight"] = work["Threat_Level"].map(weight_map)

    ranking = (
        work.groupby("Country")
        .agg(
            Total_Incidents=("Incident_ID", "count"),
            Avg_Threat_Weight=("Threat_Weight", "mean"),
            Total_Casualties=("Casualties", "sum"),
            High_Threat_Count=("Threat_Level", lambda s: (s == "High").sum()),
        )
        .reset_index()
    )
    ranking["Risk_Index"] = (
        ranking["Avg_Threat_Weight"] * 30
        + (ranking["High_Threat_Count"] / ranking["Total_Incidents"]) * 50
        + np.log1p(ranking["Total_Casualties"]) * 5
    ).round(1)
    ranking = ranking.sort_values("Risk_Index", ascending=False).reset_index(drop=True)
    ranking.index += 1
    return ranking


class IntelReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(20, 20, 20)
        self.cell(0, 10, "AI Military Intelligence & Threat Analysis Report", ln=True, align="C")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "UNCLASSIFIED - ACADEMIC SIMULATION - SYNTHETIC DATA ONLY", ln=True, align="C")
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(20, 20, 20)
        self.ln(3)
        self.cell(0, 8, title, ln=True)
        self.set_draw_color(180, 150, 60)
        self.line(self.get_x(), self.get_y(), self.get_x() + 190, self.get_y())
        self.ln(3)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def table(self, headers, rows, col_widths=None):
        self.set_font("Helvetica", "B", 9)
        n = len(headers)
        widths = col_widths or [190 / n] * n
        for h, w in zip(headers, widths):
            self.cell(w, 7, str(h), border=1)
        self.ln()
        self.set_font("Helvetica", "", 8.5)
        for row in rows:
            for val, w in zip(row, widths):
                self.cell(w, 6.5, str(val), border=1)
            self.ln()


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Dataset not found. Run generate_dataset.py first.")

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

    total = len(df)
    high = int((df["Threat_Level"] == "High").sum())
    medium = int((df["Threat_Level"] == "Medium").sum())
    low = int((df["Threat_Level"] == "Low").sum())
    top_country = df["Country"].value_counts().idxmax()
    top_attack = df["Attack_Type"].value_counts().idxmax()
    top_weapon = df["Weapon_Type"].value_counts().idxmax()
    total_casualties = int(df["Casualties"].sum())
    avg_response = df["Response_Time"].mean()

    anomalies = compute_anomalies(df)
    ranking = country_risk_ranking(df)

    pdf = IntelReportPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 6, f"Date of Report: {datetime.date.today().strftime('%d %B %Y')}", ln=True)
    pdf.cell(0, 6, "Prepared by: AI Military Intelligence Dashboard (Automated Pipeline)", ln=True)

    pdf.section_title("1. Executive Summary")
    pdf.body_text(
        f"Analysis of {total:,} recorded incidents across {df['Country'].nunique()} countries indicates "
        f"that {high} incidents ({high/total*100:.1f}%) were classified as High threat level, "
        f"{medium} ({medium/total*100:.1f}%) as Medium, and {low} ({low/total*100:.1f}%) as Low. "
        f"Total recorded casualties across the dataset stand at {total_casualties:,}, with an "
        f"average emergency response time of {avg_response:.1f} minutes."
    )

    pdf.section_title("2. Key Observations")
    pdf.body_text(
        f"- Highest incident volume: {top_country}\n"
        f"- Most frequent attack methodology: {top_attack}\n"
        f"- Most common weapon category: {top_weapon}\n"
        f"- Statistical casualty anomalies flagged: {len(anomalies)} incidents (Z-score >= 2.5)\n"
        f"- Top-ranked country by composite Risk Index: {ranking.iloc[0]['Country']} "
        f"(Risk Index: {ranking.iloc[0]['Risk_Index']})"
    )

    if metrics:
        best_model = metrics.get("best_model", "N/A")
        comp = metrics.get("model_comparison", {})
        best = comp.get(best_model, {})
        pdf.section_title("3. Predictive Model Performance")
        pdf.body_text(
            f"Active model: {best_model} | Accuracy: {best.get('accuracy', 0)*100:.2f}% | "
            f"Weighted F1: {best.get('f1_weighted', 0):.3f}"
        )
        headers = ["Model", "Accuracy", "F1 (weighted)", "Train Time (s)"]
        rows = []
        for name, m in comp.items():
            rows.append([
                name,
                f"{m.get('accuracy', 0)*100:.2f}%",
                f"{m.get('f1_weighted', 0):.3f}",
                f"{m.get('train_time_seconds', 0)}",
            ])
        pdf.table(headers, rows, col_widths=[70, 40, 40, 40])

    pdf.section_title("4. Country Risk Ranking (Top 10)")
    headers = ["Country", "Incidents", "Avg Threat Wt.", "High-Threat Count", "Risk Index"]
    rows = []
    for _, r in ranking.head(10).iterrows():
        rows.append([
            r["Country"], int(r["Total_Incidents"]), f"{r['Avg_Threat_Weight']:.2f}",
            int(r["High_Threat_Count"]), r["Risk_Index"],
        ])
    pdf.table(headers, rows, col_widths=[50, 35, 35, 40, 30])

    pdf.section_title("5. Data & Methodology Notice")
    pdf.body_text(
        "This report is generated entirely from a synthetic dataset created for academic "
        "demonstration purposes. No classified, confidential, or real-world sensitive "
        "military data was used at any stage of data collection, model training, or "
        "reporting. All figures are illustrative."
    )

    pdf.output(OUTPUT_PATH)
    print(f"Report generated: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
