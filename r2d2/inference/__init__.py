"""Optimized first-inclusive decoding for one Qwen3-4B request."""

import os

SAMPLING = os.environ.get("R2D2_TEMP") == "1"
