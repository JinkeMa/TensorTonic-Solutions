def summarize_runs(runs: list[dict]) -> dict:
    """
    Returns the success rate, average steps of successful runs, and the interquartile mean of returns.
    """
    if len(runs) == 1:
        succ = runs[0]["reached_goal"]
        return {"success_rate": 1.0 if succ else 0.0, 
                "mean_steps_when_successful": runs[0]["steps"] if succ else None, 
                "iqm_return": runs[0]["return"]
               }
    runs_ = sorted(runs,key=lambda t:t["return"])    
    cnt = 0
    steps = 0
    score = 0
    score_cnt = 0
    iqm = len(runs) // 4
    for i,run in enumerate(runs_):
        cnt += 1 if run["reached_goal"] else 0
        steps += run["steps"] if run["reached_goal"] else 0
        if i >= iqm and i <= len(runs)-1 - iqm:
            score += run["return"]
            score_cnt += 1
    return {
        "success_rate": float(cnt) / float(len(runs)), 
        "mean_steps_when_successful": None if cnt == 0 else float(steps) / float(cnt), 
        "iqm_return": score / float(score_cnt)
    }