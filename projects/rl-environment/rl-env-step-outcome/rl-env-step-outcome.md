## Two ways an episode can stop

Terminated: the task really ended, such as reaching the goal or falling into a hole. Nothing comes after this state.

Truncated: we stopped the clock. The agent could have kept going; we just do not let episodes run forever.

The difference matters when the agent learns: after a real ending there is no future reward to expect, but after a cutoff there is, even though we did not let the agent collect it.