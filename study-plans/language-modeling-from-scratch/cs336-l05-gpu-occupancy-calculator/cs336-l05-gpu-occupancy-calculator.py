import torch
import math

def gpu_occupancy(
    threads_per_block: int, registers_per_thread: int, shared_mem_per_block: int,
    max_threads_per_sm: int, max_warps_per_sm: int, max_blocks_per_sm: int,
    max_registers_per_sm: int, max_shared_mem_per_sm: int, warp_size: int = 32,
) -> dict:
    """
    Returns a dict: blocks_per_sm (int), resident_warps (int), occupancy (float).
    """
    warps_per_block = math.ceil(float(threads_per_block) / float(warp_size))
    actual_threads_per_block = warps_per_block * warp_size
    blocks_per_sm_max = min([math.floor(max_shared_mem_per_sm / (float(shared_mem_per_block)+1e-15)),
                             math.floor(max_threads_per_sm / actual_threads_per_block),
                             math.floor(max_registers_per_sm / (float(registers_per_thread * actual_threads_per_block)+1e-15)),
                             math.floor(max_warps_per_sm / warps_per_block),
                             max_blocks_per_sm,
                            ])
    
    w = blocks_per_sm_max * warps_per_block
    occupancy = w / float(max_warps_per_sm)
    
    return  {
        "blocks_per_sm":blocks_per_sm_max,
        "resident_warps":w,
        "occupancy":occupancy
    }