"""Metrics with explicit evaluation unit; paper sMAPE and MAE discrepancy noted."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score


def icc2_1(y, p):
    """Two-way random, single-measure, absolute-agreement ICC(2,1)."""
    pairs = np.column_stack([y, p]).astype(float)
    n, k = pairs.shape
    if n < 2:
        return float("nan")
    grand = pairs.mean()
    row = pairs.mean(axis=1)
    col = pairs.mean(axis=0)
    msr = k * np.sum((row-grand)**2)/(n-1)
    msc = n * np.sum((col-grand)**2)/(k-1)
    residual = pairs-row[:, None]-col[None, :]+grand
    mse = np.sum(residual**2)/((n-1)*(k-1))
    den = msr+(k-1)*mse+k*(msc-mse)/n
    return float((msr-mse)/den) if den else float("nan")


def evaluate(y, prediction):
    y, p = np.asarray(y, float), np.asarray(prediction, float)
    if y.shape != p.shape or y.ndim != 1 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Finite paired vectors required")
    error = y-p
    den = np.abs(y)+np.abs(p)
    smape = np.mean(np.divide(2*np.abs(error), den, out=np.zeros_like(den), where=den>0))*100
    midpoint = (y+p)/2
    between = 2*np.sum((midpoint-y.mean())**2)
    within = np.sum((y-midpoint)**2+(p-midpoint)**2)
    icc_den = between+(len(y)-1)*within
    paper_icc = ((between-within)/(len(y)-1)/icc_den) if len(y)>1 and icc_den else float("nan")
    return {"n": len(y), "MAE": float(np.mean(np.abs(error))),
            "MedAE": float(np.median(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error**2))), "sMAPE": float(smape),
            "R2": float(r2_score(y,p)) if len(y)>1 else float("nan"),
            "Pearson": float(pearsonr(y,p).statistic) if len(y)>2 else float("nan"),
            "Spearman": float(spearmanr(y,p).statistic) if len(y)>2 else float("nan"),
            "paper_ICC_equation14": float(paper_icc),
            "standard_ICC2_1_absolute": icc2_1(y, p)}
