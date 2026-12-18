"""EmbeddingGemma 2 engine: picks the MLX or PyTorch backend at import time.

``egemma2.engine`` *is* the selected backend module, so ``from egemma2.engine
import EmbeddingEngine`` and test monkeypatches on this module reach the code
that actually runs.

Selection (see :func:`egemma2.engine_common.select_backend`):

* ``EGEMMA2_BACKEND=mlx`` or ``torch`` forces a backend.
* Apple Silicon macOS with ``mlx-vlm`` installed uses MLX.
* ``EGEMMA2_BACKEND=llama`` forces llama.cpp.
* Elsewhere, the runtime ``egemma2 tune`` saved, else PyTorch if installed, else llama.cpp.
"""

from __future__ import annotations

import sys

from .engine_common import BACKEND

if BACKEND == "mlx":
    from . import engine_mlx as _impl
elif BACKEND == "llama":
    from . import engine_llama as _impl
else:
    from . import engine_torch as _impl

sys.modules[__name__] = _impl
