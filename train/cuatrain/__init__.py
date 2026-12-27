import os

# Must be set before the first CUDA allocation. Without it a 20k-token full FT step on 8 GB OOMs with
# 1.1 GB reserved-but-unallocated (fragmentation); see runs/sweep/full_20000.log.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
