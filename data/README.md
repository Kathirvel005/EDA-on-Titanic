# Dataset Information

## Primary Data Source

This project uses the **Titanic** dataset provided by the **Seaborn** library:

```python
import seaborn as sns
df = sns.load_dataset("titanic")
```

- **Rows:** 891 passenger records
- **Columns:** 15 features (`survived`, `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `class`, `who`, `adult_male`, `deck`, `embark_town`, `alive`, `alone`)

## Offline / Local CSV Fallback

If internet access is unavailable or `sns.load_dataset("titanic")` fails (for example, on an air-gapped network or restricted firewall):

1. Place a CSV copy of the Seaborn Titanic dataset at `data/titanic.csv`.
2. Both `src/analysis.py` and `notebooks/Titanic_EDA_Analysis.ipynb` automatically check for `data/titanic.csv` as a fallback when `sns.load_dataset("titanic")` raises an exception.
3. Once loaded successfully from Seaborn, you can also cache a raw copy locally for offline reproducibility with:
   ```python
   import seaborn as sns
   sns.load_dataset("titanic").to_csv("data/titanic.csv", index=False)
   ```

## Generated Cleaned Dataset

After running the cleaning pipeline, the processed dataset is exported to:
- `../outputs/cleaned_titanic.csv`
