## Why clip

The data came from the old policy, so it only says how good actions are near that policy. If one update moves the policy far, the advantages no longer describe it and the update can ruin a good policy. Clipping takes away any reward for moving a ratio past the range, which keeps each update small in practice. Schulman et al. found clip_eps = 0.2 worked best on their benchmark, and the same experiment with no clipping did worse than a random policy.

## It is not a hard limit

Clipping only removes the incentive. Ratios can still end up outside the range, and Engstrom et al. measured exactly that. This is one reason PPO implementations also watch the KL divergence, and some stop an update early when it grows too large.