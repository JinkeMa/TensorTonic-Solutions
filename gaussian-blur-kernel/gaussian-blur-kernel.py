import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    # Write code here
    c = size//2
    de = -1/(2*sigma**2)
    a = [[math.exp(((i-c)**2 + (j-c)**2) * de) for i in range(size)] for j in range(size)]
    sum_ = sum([sum(x) for x in a])
    a = [[a[i][j]/sum_ for i in range(size)] for j in range(size)]
    return a