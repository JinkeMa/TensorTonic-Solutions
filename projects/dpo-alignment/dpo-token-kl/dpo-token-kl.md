## The KL that RLHF keeps small

RLHF (Ouyang et al. 2022) subtracts beta times the KL divergence between the policy and the reference from its reward, so the model cannot wander into strange text that happens to fool the reward model. In practice that penalty is estimated from sampled replies. At each sampled token it uses the log ratio log p - log q of that one token, whose average over samples equals the KL. DPO keeps the same KL in its derivation but never computes it, so measuring it yourself is how you see how far a DPO run has drifted.

## The exact version

This problem computes the KL exactly at each position by summing over the whole vocabulary, which is cheap for a small vocabulary and has no sampling noise. Averaged over fixed text, it is a drift check, not the exact sequence-level KL of the objective, which would be measured on replies the policy samples itself.

## Why on neutral text

KL on the training replies mostly shows the change you asked for. KL on text unrelated to the preferences shows collateral damage, meaning how much of everything else the model has forgotten. Small KL there means the change was targeted.