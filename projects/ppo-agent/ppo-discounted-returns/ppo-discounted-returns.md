## Why discount

A reward now is worth more than the same reward later, and adding up rewards forever could grow without limit. Multiplying each later reward by gamma once more keeps the sum finite and makes nearer rewards count more. With gamma 0.99 a reward 100 steps away still counts about 37 percent.

## Why episode boundaries matter

Vectorized rollouts restart finished environments at once, so a column mixes episodes. A return that ran across the boundary would credit an action with rewards from an episode it had nothing to do with. REINFORCE weights each action's log probability by exactly this return.