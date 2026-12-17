import numpy as np

def coalescing_analysis(byte_addresses: np.ndarray, access_width_bytes: int = 4, cache_line_bytes: int = 128) -> dict:
    """
    Returns a dict: line_ids (int64 array), transaction_count (int), useful_byte_fraction (float).
    """
    addresses = np.asarray(byte_addresses, dtype=np.int64)
    offsets = np.arange(access_width_bytes, dtype=np.int64)
    requested_bytes = np.unique(addresses[:, None] + offsets[None, :])
    line_ids = np.unique(requested_bytes // cache_line_bytes)
    transaction_count = int(line_ids.size)
    useful_byte_fraction = float(
        requested_bytes.size / (transaction_count * cache_line_bytes)
    )
    return {
        "line_ids": line_ids,
        "transaction_count": transaction_count,
        "useful_byte_fraction": useful_byte_fraction,
    }