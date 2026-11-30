# Titanic Exploratory Data Analysis (EDA)

**Internship:** InternCircle – Data Science & AI Internship  
**Assigned Project:** Project 01 – Exploratory Data Analysis (EDA) on Titanic  

---

## Project Description

This project delivers a complete, reproducible Exploratory Data Analysis (EDA) of the Titanic passenger dataset using Python, Pandas, NumPy, Matplotlib, Seaborn, and Jupyter Notebook. It walks through data loading (with a local CSV fallback), data quality auditing, principled data cleaning, grouped statistical analysis, publication-ready visualizations, and clear evidence-based conclusions.

---

## Objectives

- Load and inspect the Titanic dataset using Pandas (`head()`, `tail()`, `sample()`, `info()`, `describe()`).
- Audit missing values, duplicate records, data types, unique values, and range/consistency checks.
- Clean missing values transparently while preserving the raw dataset and investigating duplicates before making retention decisions.
- Analyze passenger demographics and survival rates across gender, ticket class, age groups (`pd.cut()`), and fares using `groupby()`, `agg()`, `mean()`, `count()`, and sorting.
- Generate eight clear, well-labeled charts saved to `outputs/figures/`.
- Answer the three core research questions using dynamically computed statistics and summarize key findings in simple, professional English.

---

## Dataset Details

- **Source:** `seaborn.load_dataset("titanic")` (with automatic fallback to `data/titanic.csv` when offline — see [`data/README.md`](data/README.md)).
- **Records:** 891 passengers
- **Original Features (15):** `survived`, `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `class`, `who`, `adult_male`, `deck`, `embark_town`, `alive`, `alone`

---

## Technology Stack

- **Language:** Python 3.10+ (tested on Python 3.13)
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Notebook & Reporting:** Jupyter Notebook, IPyKernel, nbconvert

---

## Folder Structure

```text
titanic-eda-interncircle/
│
├── notebooks/
│   └── Titanic_EDA_Analysis.ipynb
│
├── data/
│   └── README.md
│
├── outputs/
│   ├── figures/
│   │   ├── 01_survival_count.png
│   │   ├── 02_survival_by_gender.png
│   │   ├── 03_survival_by_pclass.png
│   │   ├── 04_age_distribution.png
│   │   ├── 05_age_distribution_by_survival.png
│   │   ├── 06_fare_distribution.png
│   │   ├── 07_pclass_distribution.png
│   │   └── 08_correlation_heatmap.png
│   ├── cleaned_titanic.csv
│   ├── analysis_summary.txt
│   └── analysis_report.html
│
├── src/
│   └── analysis.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation Instructions

1. Navigate into the project directory:
   ```bash
   cd titanic-eda-interncircle
   ```

2. Create and activate a virtual environment:
   - **Windows (PowerShell):**
     ```powershell
     py -3 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
   *(If your Windows environment restricts newly created `.exe` wrappers inside `.venv\Scripts\`, invoke modules directly with `.\.venv\Scripts\python.exe -m pip ...` and `.\.venv\Scripts\python.exe -m nbconvert ...`.)*

---

## Execution Instructions

### Option 1: Run the Standalone Python Pipeline
```bash
python src/analysis.py
```
This loads the dataset, runs data quality inspection and cleaning, saves `outputs/cleaned_titanic.csv`, generates all 8 charts in `outputs/figures/`, and writes `outputs/analysis_summary.txt`.

### Option 2: Execute the Jupyter Notebook & Export HTML
```bash
python -m nbconvert --to notebook --execute --inplace notebooks/Titanic_EDA_Analysis.ipynb
python -m nbconvert --to html --output-dir outputs --output analysis_report.html notebooks/Titanic_EDA_Analysis.ipynb
```

Or launch Jupyter interactively:
```bash
python -m jupyter notebook notebooks/Titanic_EDA_Analysis.ipynb
```

---

## Data Cleaning Methods

1. **Raw Data Preservation:** Retained `df_raw = df.copy()` prior to any edits.
2. **Age Imputation (177 missing values):** Imputed using the median `age` grouped by `pclass` and `sex` (`df.groupby(["pclass", "sex"])["age"].transform("median")`) to respect socioeconomic and demographic age differences while avoiding outlier distortion.
3. **Embarkation Port Imputation (2 missing values):** Filled `embarked` (and corresponding `embark_town`) with the mode (`S` / `Southampton`).
4. **High-Missingness Column Removal:** Dropped `deck` because 688 of 891 entries (77.22%) were missing.
5. **Duplicate Investigation:** Detected 107 exact row matches (`df.duplicated().sum()`). Because Seaborn's Titanic dataset omits unique identifiers (`PassengerId`, `Name`, `Ticket`), distinct travelers in the same class, gender, fare bracket, and age appear identical. Rather than blindly deleting valid passenger records, duplicates were investigated, documented, and retained.

---

## Key Analysis Questions & Findings

1. **Did women have a higher survival rate than men?**  
   Female passengers had a survival rate of **74.20%**, compared with **18.89%** for male passengers.
2. **Did passenger class affect the probability of survival?**  
   Yes. Survival rates declined from **62.96%** in 1st class to **47.28%** in 2nd class and **24.24%** in 3rd class.
3. **Was passenger age associated with survival?**  
   Yes. Children (0–12 years) achieved the highest survival rate at **57.97%**, followed by Teens (12–18) at **42.86%**, Middle-aged (40–60) at **39.06%**, Adults (18–40) at **36.05%**, and Seniors (60–100) at **22.73%**.

---

## Visualizations

All 8 figures are saved in `outputs/figures/`:
1. `01_survival_count.png` — Overall survival vs. non-survival counts.
2. `02_survival_by_gender.png` — Survival comparison between female and male passengers.
3. `03_survival_by_pclass.png` — Survival counts across 1st, 2nd, and 3rd passenger classes.
4. `04_age_distribution.png` — Histogram and KDE of passenger ages after imputation.
5. `05_age_distribution_by_survival.png` — Age distribution split by survival outcome.
6. `06_fare_distribution.png` — Distribution of ticket fares with median marker.
7. `07_pclass_distribution.png` — Passenger counts across the three ticket classes.
8. `08_correlation_heatmap.png` — Correlation matrix of numerical Titanic features (`survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`).

---

## How to View Results

- **Interactive Notebook:** Open [`notebooks/Titanic_EDA_Analysis.ipynb`](notebooks/Titanic_EDA_Analysis.ipynb) in JupyterLab, VS Code, or GitHub.
- **Standalone HTML Report:** Open [`outputs/analysis_report.html`](outputs/analysis_report.html) in any web browser.
- **Cleaned Dataset:** Inspect [`outputs/cleaned_titanic.csv`](outputs/cleaned_titanic.csv).
- **Text Summary:** Read [`outputs/analysis_summary.txt`](outputs/analysis_summary.txt).
- **Charts:** Browse PNG files in [`outputs/figures/`](outputs/figures/).

---

## Conclusion

Exploratory analysis of the 891 Titanic passenger records reveals an overall survival rate of **38.38%** (342 survivors vs. 549 non-survivors). Survival outcomes were heavily shaped by **gender** (74.20% female vs. 18.89% male survival), **passenger class** (62.96% in 1st class vs. 24.24% in 3rd class), and **age** (children 0–12 survived at 57.97%). Ticket fare also showed a positive association with survival (survivor mean fare £48.40 vs. non-survivor mean fare £22.12), reflecting cabin proximity to upper boat decks and evacuation priorities rather than a direct causal effect of ticket price.
