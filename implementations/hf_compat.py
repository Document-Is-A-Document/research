"""Compatibility helpers for the `transformers` API differences between the target laptop's version and the
cloud containers' 5.x (worker r2), so that the EXP-03 scripts run unchanged on both.

  load_causal_lm(path, dtype)   from_pretrained with `dtype=` (new name) or `torch_dtype=` (old name); the result is
                                always converted to the requested dtype (new versions load the stored dtype by default)
  new_cache()                   an empty DynamicCache where the class exists, else None (legacy tuple caches)
  cache_len(cache)              number of cached positions
  crop_cache(cache, n_drop)     drop the last n_drop cached positions; works for DynamicCache with .crop (new),
                                DynamicCache with key_cache/value_cache lists but no .crop (older), and the legacy
                                tuple-of-tuples format (oldest, and what forward() returned by default before 4.47)
                                ALWAYS use the return value: tuples are immutable, Cache objects are cropped in place.
Tested in tests/test_spec_decode.py on a randomly initialised tiny Llama model (no download needed).
"""
import torch


def versions():
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__}


def load_causal_lm(path, dtype=torch.float32, **kw):
    from transformers import AutoModelForCausalLM
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kw)
    except TypeError:                      # older transformers: the argument is called torch_dtype
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kw)
    if next(model.parameters()).dtype != dtype:
        model = model.to(dtype)
    return model.eval()


def new_cache():
    try:
        from transformers import DynamicCache
        return DynamicCache()
    except Exception:
        return None


def _is_legacy(cache):
    return isinstance(cache, (tuple, list))


def cache_len(cache):
    if cache is None:
        return 0
    if _is_legacy(cache):
        return int(cache[0][0].shape[-2]) if len(cache) else 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache.key_cache[0].shape[-2]) if len(cache.key_cache) else 0


def crop_cache(cache, n_drop):
    """Remove the last n_drop positions from a KV cache and return the cache to use from now on."""
    n_drop = int(n_drop)
    if cache is None or n_drop <= 0:
        return cache
    if _is_legacy(cache):
        return tuple(tuple(t[..., :-n_drop, :] if (torch.is_tensor(t) and t.dim() >= 3) else t for t in layer) for layer in cache)
    if hasattr(cache, "crop"):
        cache.crop(-n_drop)                # negative = drop that many trailing positions
        return cache
    if hasattr(cache, "key_cache"):        # DynamicCache before .crop existed
        keep = cache_len(cache) - n_drop
        for i in range(len(cache.key_cache)):
            if torch.is_tensor(cache.key_cache[i]):
                cache.key_cache[i] = cache.key_cache[i][..., :keep, :]
                cache.value_cache[i] = cache.value_cache[i][..., :keep, :]
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = keep
        return cache
    raise TypeError(f"do not know how to crop a KV cache of type {type(cache)}")
