## The problem with a simple closer bonus

Paying +1 whenever the agent gets closer, and nothing when it moves away, rewards a loop: step closer, step back, step closer again. An agent maximizing reward will find that loop and never finish.

## The safe form

Give every state a score and pay the change in score. Going closer and back again then pays and charges the same amount, so loops earn nothing. This is called potential-based shaping, and it is proven not to change which behavior is best; it only helps the agent find it sooner.