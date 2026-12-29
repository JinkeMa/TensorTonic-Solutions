## Scores from comparisons

People find it far easier to say which of two replies is better than to give a reply a grade. Bradley and Terry (1952) modeled each item with a hidden strength and the probability of a win as a function of the two strengths. Written with scores on a log scale, that function is the sigmoid of the difference.

## Where it is used

In RLHF (Christiano et al. 2017, Ouyang et al. 2022), a reward model is trained so that the sigmoid of the reward gap matches human choices. DPO keeps the same Bradley-Terry model but uses the language model itself to produce the scores, so no separate reward model is needed.