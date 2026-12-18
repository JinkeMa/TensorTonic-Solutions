## Why the target looks one step ahead

The agent cannot wait until an episode finishes to learn. Instead it uses its own estimate of the next state as a stand-in for the rest of the episode. This is called bootstrapping.

## The time-limit trap

If a time-out were treated like a real ending, the agent would learn that states near the end of the clock are worth nothing, even though they are often one step from the goal. The fix is simple: only a real ending removes the future.