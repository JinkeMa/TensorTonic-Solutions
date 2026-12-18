# Parallel Prefix Sum

A **prefix** is the part of an array that starts at its first element and ends at a chosen position. For the array $[2, 5, -3]$, the prefix ending at index $1$ is $[2, 5]$.

A reduction gives you the total of the whole array. A **scan** keeps the running total at every position. The last value of a sum scan is the same total you would get from a sum reduction.

## Inclusive and exclusive sums

An inclusive scan counts the current element. An exclusive scan stops just before it, so the first sum is zero.

| Input | Inclusive sum | Exclusive sum |
| --- | --- | --- |
| 2 | 2 | 0 |
| 5 | 7 | 2 |
| −3 | 4 | 7 |

The last inclusive sum drops from $7$ to $4$ because the current element is negative.

## Where the parallelism comes from

A running total in a loop depends on the previous iteration. On a GPU, different groups of threads can work on separate parts of the array because addition is associative. Changing how the integers are grouped preserves their sum.

Consider four values split into two groups, $[4, 2]$ and $[3, 1]$. The running totals within each group are $[4, 6]$ and $[3, 4]$. The second group starts after a total of $6$, so its positions in the full array have sums of $9$ and $10$.

The same offset applies to every position in that group. For a third group, the offset would include both earlier groups.

## Why block boundaries matter

CUDA can schedule blocks in any order. A block with a higher index may run before an earlier block has finished. A barrier inside one block only coordinates threads in that block. Any work that depends on results from other blocks needs a point where those results are known to be ready.