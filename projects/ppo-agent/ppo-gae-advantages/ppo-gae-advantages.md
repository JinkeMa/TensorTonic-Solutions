## The bias and variance trade-off

The return minus the value (lam = 1) does not depend on the critic being right, but it adds the randomness of every later step, so it is noisy. The one-step surprise (lam = 0) adds only one step of randomness, but it trusts the critic for everything after that step, so a wrong critic makes it wrong. Schulman et al. found lam between about 0.92 and 0.98 learned fastest on cart-pole; 0.95 is the usual default in PPO.

## Where it is used

PPO computes GAE once per rollout, before any update, with the values the critic gave when the data was collected.