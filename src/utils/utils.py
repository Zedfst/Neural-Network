import pandas as pd
from scipy.stats import chi2_contingency
import numpy as np

def cramers_v(x: pd.Series, y: pd.Series) -> float:
  table = pd.crosstab(x, y)
  chi2 = chi2_contingency(table)[0]
  n = table.sum().sum()
  r, k = table.shape
  denom = n * min(k - 1, r - 1)
  return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0