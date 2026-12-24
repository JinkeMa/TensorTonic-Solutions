## Reading the numbers

In a healthy PPO run on a small task the approximate KL of an update stays around 0.01 to 0.02, and the clip fraction is around 0.1 to 0.2. A KL ten or a hundred times larger means each update moves the policy much further than its data can justify. Spinning Up's PPO stops the epochs of an update early once the KL passes a target such as 0.01.

## Why this estimator

John Schulman's note on approximating KL divergence compares three estimators. This one is unbiased and never negative, so a single batch already gives a trustworthy reading.