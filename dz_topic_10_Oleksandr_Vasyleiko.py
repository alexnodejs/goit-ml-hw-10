# %%
"""
# Домашнє завдання: Тема 10 — Підходи до покращення якості
## Олександр Василейко
"""

# %%
"""
## Імпорти
"""

# %%
import pickle
import warnings
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression

warnings.filterwarnings("ignore")

# %%
"""
## Завантаження даних
"""

# %%
PKL_URL = "https://github.com/goitacademy/MACHINE-LEARNING-NEO/raw/main/datasets/mod_05_topic_10_various_data.pkl"

with urlopen(PKL_URL) as f:
    datasets = pickle.load(f)

autos = datasets["autos"]

print("Shape:", autos.shape)
autos.head()

# %%
autos.info()
print("\nПропущені значення:")
print(autos.isnull().sum()[autos.isnull().sum() > 0])

# %%
"""
## Підготовка даних
"""

# %%
X = autos.dropna().copy()
y = X.pop("price")

cat_cols = X.select_dtypes("object").columns

for col in cat_cols:
    X[col], _ = X[col].factorize()

print("Категоріальні ознаки:", list(cat_cols))
print("Форма X:", X.shape)

# %%
"""
## Mutual Information
"""

# %%
discrete_cols = list(cat_cols) + ["num_of_doors", "num_of_cylinders"]
discrete_mask = X.columns.isin(discrete_cols)

mi_scores = mutual_info_regression(
    X, y, discrete_features=discrete_mask, random_state=42
)
mi_scores = pd.Series(mi_scores, name="MI Scores", index=X.columns)

print("Mutual Information scores (sorted):")
print(mi_scores.sort_values(ascending=False).to_string())

# %%
"""
## GradientBoosting Feature Importance
"""

# %%
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
gbr.fit(X, y)

gb_scores = pd.Series(gbr.feature_importances_, name="GB Scores", index=X.columns)

print(f"R² on training data: {gbr.score(X, y):.4f}")
print("\nFeature importances (sorted):")
print(gb_scores.sort_values(ascending=False).to_string())

# %%
"""
## Порівняння та візуалізація
"""

# %%
scores = pd.concat([mi_scores, gb_scores], axis=1)
scores = scores.rank(pct=True)
scores = scores.sort_values("MI Scores", ascending=True)

print("Ranked scores (percentiles):")
scores

# %%
scores_melted = (
    scores.reset_index()
    .rename(columns={"index": "Feature"})
    .melt(id_vars="Feature", var_name="Type", value_name="Score")
)

scores_melted.head()

# %%
sns.catplot(
    data=scores_melted,
    x="Score",
    y="Feature",
    hue="Type",
    kind="bar",
    orient="h",
    height=8,
    aspect=1.2,
)
plt.title("MI Scores vs GB Feature Importance (percentile ranks)")
plt.tight_layout()
plt.show()

# %%
"""
## Висновки

1. **Mutual Information** вимірює одновимірну статистичну залежність між ознакою та цільовою змінною,
   тоді як **GB Feature Importance** враховує багатовимірний внесок ознаки у прогностичну модель.

2. Ознаки з високим MI не завжди мають високу важливість у GB, і навпаки.

3. **Високий MI + низький GB** — інформація ознаки дублюється іншими ознаками у моделі.

4. **Низький MI + високий GB** — ознака корисна у комбінації з іншими (ефект взаємодії).

5. `curb_weight` має високий ранг за обома метриками; `num_of_doors` — низький за обома.
"""
