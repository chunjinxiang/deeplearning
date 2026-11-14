# MotionBERT (vendored model code)

Copied from https://github.com/Walter0807/MotionBERT at commit
`705d3a95354db8bdb696b3492e47a3b5537174ff`, under the Apache License 2.0 (`LICENSE`).

| File here | Source file | Changes |
|---|---|---|
| `DSTformer.py` | `lib/model/DSTformer.py` | Line 10: `from lib.model.drop import DropPath` became `from .drop import DropPath` |
| `drop.py` | `lib/model/drop.py` | None |

Reference: Zhu et al., "MotionBERT: A Unified Perspective on Learning Human Motion Representations",
ICCV 2023 (arXiv:2210.06551).

The weights are not stored in this repository. See `data/pose/motionbert_provenance.json`.
