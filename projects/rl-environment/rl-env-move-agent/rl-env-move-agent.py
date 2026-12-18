def move(grid: list[str], position: list[int], action: int) -> dict:
    """
    Returns the next position as [row, column] and whether the move was blocked.
    """
    actions = [
        [-1,0],# 0 up
        [0,1],# 1 right
        [1,0],# 2 down
        [0,-1],# 3 left
    ]
    rows = len(grid)
    cols = len(grid[0])
    # out of grid
    next_ = [position[0] + actions[action][0],position[1] + actions[action][1]]
    blocked = False
    if next_[0] < 0 or next_[0] >= rows or next_[1] < 0 or next_[1] >= cols:
        blocked = True        
    else:
        blocked = grid[next_[0]][next_[1]] == "#"
    p = position if blocked else next_
    return {
        "position":p,
        "blocked":blocked
    }
        
