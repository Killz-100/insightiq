"""Create the small SYNTHETIC demo files for the HR and fraud pages."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("sample_data/labs")


def hr(n=1500, seed=7):
    r = np.random.default_rng(seed)
    age = r.integers(18, 61, n)
    years = np.clip(age - 18 - r.integers(0, 8, n), 0, None)
    income = (2500 + years * 280 + r.normal(0, 1200, n)).clip(1500).round()
    overtime = r.random(n) < 0.28
    satisfaction = r.integers(1, 5, n)
    dept = r.choice(["Research & Development", "Sales", "Human Resources"], n, p=[.65, .3, .05])
    score = (-1.2 + 1.5 * overtime - 0.00022 * income - 0.035 * (age - 35)
             - 0.4 * (satisfaction - 2.5) + 0.4 * (dept == "Sales"))
    left = r.random(n) < 1 / (1 + np.exp(-score))
    return pd.DataFrame({
        "Age": age, "Department": dept, "MonthlyIncome": income.astype(int),
        "OverTime": np.where(overtime, "Yes", "No"), "JobSatisfaction": satisfaction,
        "TotalWorkingYears": years, "DistanceFromHome": r.integers(1, 30, n),
        "Attrition": np.where(left, "Yes", "No")})


def fraud(n=20000, frauds=120, seed=11):
    r = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[r.choice(n, frauds, replace=False)] = 1
    data = {f"V{i}": r.normal(0, 1, n) for i in range(1, 9)}
    for name, shift in (("V1", -1.6), ("V2", 1.3), ("V3", -1.8), ("V4", 1.5)):
        data[name] = data[name] + shift * y
    data["Amount"] = r.lognormal(3.2, 1.1, n).round(2)
    data["Time"] = np.sort(r.integers(0, 172800, n))
    data["Class"] = y
    return pd.DataFrame(data).round(4)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hr().to_csv(OUT / "hr_demo_synthetic.csv", index=False)
    fraud().to_csv(OUT / "fraud_demo_synthetic.csv", index=False)
