"""Allocate branch scratch using the same cache-reclamation contract as SGLang."""

from sglang.srt.mem_cache.common import evict_from_tree_cache


def allocate_branch_scratch(allocator, tree_cache, count):
    # Only idle, evictable cache nodes can be reclaimed. Live request prefixes
    # remain locked under the native radix-cache contract.
    evict_from_tree_cache(tree_cache, count)
    scratch = allocator.alloc(count)
    if scratch is None:
        raise RuntimeError(
            "No temporary KV for first-inclusive branch verification after native cache reclamation"
        )
    return scratch
