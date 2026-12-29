## Why DPO can overfit

With preference data where one reply always wins, the Bradley-Terry model wants the reward gap to be infinite. DPO's implicit reward is beta times a log ratio, so the only way to reach an infinite gap is to drive the rejected reply's probability to 0, and the KL pull toward the reference cannot stop it. IPO swaps the sigmoid for a squared distance to a finite target, so the pull toward the reference always wins in the end.

## In practice

Hugging Face TRL offers IPO as loss_type ipo, with the beta setting playing the role of tau. TRL averages token log-probabilities for IPO; this problem uses sums, the same as the DPO problems, so the numbers are comparable.