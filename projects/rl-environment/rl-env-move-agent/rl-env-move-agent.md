## Why movement comes first

An environment is a set of rules: where the agent can be, what it can do, and what happens next. Movement is the most basic rule, and getting it exactly right matters because every later step, reward, and learning update depends on it.

## Walls and edges

When an agent tries to walk into a wall, environments usually leave it where it is. The agent still used up a step, which is what makes bumping into walls a waste of time it can learn to avoid.