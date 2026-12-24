## Every term has a job

The policy term improves the policy without moving it far. The value term teaches the critic, whose values feed GAE in the next rollout. The entropy term keeps the action probabilities from collapsing to 0 and 1 too early.

## Not every detail helps

Huang et al. list value clipping among the 37 implementation details of PPO, but they also report that Engstrom et al. found no evidence it helps and that Andrychowicz et al. found it can hurt. It is kept here because CleanRL and the original baselines code use it. The evidence for other details is mixed too, since Andrychowicz et al. found that per-minibatch advantage normalization does not change performance much and that global gradient clipping gives a small boost.