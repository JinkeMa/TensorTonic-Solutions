def learning_target(reward: float, next_values: list[float], terminated: bool, discount: float) -> float:
    """
    Returns the value this step's action estimate should move toward.
    """
    o = reward if terminated else max(next_values) * discount + reward
    return o
