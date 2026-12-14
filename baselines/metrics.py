import numpy as np

def icc2_1_absolute(y, p):
    """ICC(2,1): two-way random-effects, single-measure absolute agreement."""
    matrix = np.column_stack((y, p))
    n, k = matrix.shape
    grand = matrix.mean()
    subject = matrix.mean(1)
    rater = matrix.mean(0)
    ss_subject = k * np.sum((subject - grand)**2)
    ss_rater = n * np.sum((rater - grand)**2)
    ss_error = np.sum((matrix - subject[:, None] - rater[None, :] + grand)**2)
    ms_subject = ss_subject / (n - 1)
    ms_rater = ss_rater / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_subject + (k - 1) * ms_error + k * (ms_rater - ms_error) / n
    return float((ms_subject - ms_error) / denominator)

