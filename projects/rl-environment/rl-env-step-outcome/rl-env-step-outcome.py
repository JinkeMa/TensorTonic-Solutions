def step_outcome(grid: list[str], position: list[int], steps_taken: int, time_limit: int, goal_reward: float, step_reward: float) -> dict:
    """
    Returns the step's reward and whether the episode terminated or was truncated.
    """
    sign = grid[position[0]][position[1]]
    terminated = sign == "G" and steps_taken <= time_limit
    truncated = steps_taken >= time_limit and sign!="G"
    return {
        "reward":goal_reward if terminated else step_reward,
        "terminated":terminated,
        "truncated": truncated
    }
