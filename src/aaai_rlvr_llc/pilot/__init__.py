"""Phase 0 controlled toy transformer pilot & preregistration package."""

from aaai_rlvr_llc.pilot.model import (
    ToyArithmeticTransformer,
    build_toy_transformer,
    decode_simple_tokens,
    save_toy_checkpoint,
)
from aaai_rlvr_llc.pilot.runner import (
    load_preregistration,
    lock_preregistration,
    run_phase0_pilot,
    validate_phase0_config,
)

__all__ = [
    "ToyArithmeticTransformer",
    "build_toy_transformer",
    "decode_simple_tokens",
    "load_preregistration",
    "lock_preregistration",
    "run_phase0_pilot",
    "save_toy_checkpoint",
    "validate_phase0_config",
]
