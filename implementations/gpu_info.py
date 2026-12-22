"""GPU memory facts for result files (worker r2). On Windows a full GPU does not raise an out-of-memory error:
recent NVIDIA drivers spill into shared system memory and the run just gets many times slower, with nothing in the
output to show it. So the scripts that run on the GPU record the free memory when they start and when they end.

cuda_memory(tag) -> {} on a CPU run, else {"cuda_free_gb_<tag>": ..., "cuda_total_gb": ..., and for tag "end" the
peak allocated / reserved by this process and "cuda_memory_nearly_full": free < 0.25 GB at the end}.
"""
import torch


def cuda_memory(tag, dev="cuda"):
    if str(dev).startswith("cpu") or not torch.cuda.is_available():
        return {}
    try:
        free, total = torch.cuda.mem_get_info()
        out = {f"cuda_free_gb_{tag}": free / 1e9, "cuda_total_gb": total / 1e9}
        if tag == "end":
            out.update(cuda_max_memory_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                       cuda_max_memory_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                       cuda_memory_nearly_full=bool(free < 0.25e9))
        return out
    except Exception as e:
        return {f"cuda_memory_error_{tag}": repr(e)}
