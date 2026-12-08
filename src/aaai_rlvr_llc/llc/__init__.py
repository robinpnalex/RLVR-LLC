"""Refined Local Learning Coefficient (LLC) estimation engine, diagnostics, and runner."""

from aaai_rlvr_llc.llc.changepoints import detect_llc_change_points
from aaai_rlvr_llc.llc.diagnostics import run_llc_diagnostics
from aaai_rlvr_llc.llc.objectives import (
    ToyCharTokenizer,
    build_objective_loss_fn,
    compute_batch_nll_loss,
    compute_batch_regret_loss,
    compute_expected_regret,
    compute_sequence_nll,
    encode_examples_to_batches,
)
from aaai_rlvr_llc.llc.refined import (
    ALLOWED_REFINEMENTS,
    enumerate_model_components,
    resolve_component_targets,
    run_wrllc_sgld_chains,
    validate_data_slice,
    validate_refinement_spec,
    validate_sgld_objective_calibration,
)
from aaai_rlvr_llc.llc.runner import (
    LLC_ARROW_SCHEMA,
    ToyCausalLM,
    load_checkpoint_and_tokenizer,
    run_llc_pipeline,
)
from aaai_rlvr_llc.llc.sgld import (
    SGLDResult,
    analytical_quadratic_llc,
    compute_llc_from_losses,
    run_sgld_chains,
)

__all__ = [
    "ALLOWED_REFINEMENTS",
    "LLC_ARROW_SCHEMA",
    "SGLDResult",
    "ToyCausalLM",
    "ToyCharTokenizer",
    "analytical_quadratic_llc",
    "build_objective_loss_fn",
    "compute_batch_nll_loss",
    "compute_batch_regret_loss",
    "compute_expected_regret",
    "compute_llc_from_losses",
    "compute_sequence_nll",
    "detect_llc_change_points",
    "encode_examples_to_batches",
    "enumerate_model_components",
    "load_checkpoint_and_tokenizer",
    "resolve_component_targets",
    "run_llc_diagnostics",
    "run_llc_pipeline",
    "run_sgld_chains",
    "run_wrllc_sgld_chains",
    "validate_data_slice",
    "validate_refinement_spec",
    "validate_sgld_objective_calibration",
]
