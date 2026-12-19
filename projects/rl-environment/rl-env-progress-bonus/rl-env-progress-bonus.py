import numpy as np

def progress_bonuses(path: list[list[int]], goal: list[int], discount: float) -> dict:
    """
    Returns each step's progress bonus and their discounted total.
    """
    if len(path) <= 1:
        return {"bonuses": [], "discounted_total": 0.0}
    path_ = np.asarray(path,dtype = np.float64)
    goal_ = np.asarray(goal,dtype = np.float64)
    dps = -np.abs((path_ - goal_)).sum(axis=-1)
    bonus = discount * dps[1:] - dps[:-1]
    gt = discount**np.arange(len(path)-1)
    total = (bonus*gt).sum()
    return {"bonuses": bonus.tolist(), "discounted_total": total}
    
