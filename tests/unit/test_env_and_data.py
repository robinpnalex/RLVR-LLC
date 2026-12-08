"""Unit tests for M1 environment/GPU guards, data schema/generators, and verifier/regret."""

from __future__ import annotations

from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path
import random

import pytest
import torch

from aaai_rlvr_llc.data import (
    VALID_SPLITS,
    ArithmeticExample,
    Phase0DatasetConfig,
    PretrainedDatasetConfig,
    assert_disjoint_splits,
    compute_expected_regret_from_logits,
    compute_sequence_logprob_with_eos,
    compute_sequence_nll_from_logits,
    count_addition_pair_capacities,
    extract_canonical_answer,
    generate_phase0_dataset,
    generate_pretrained_dataset,
    load_dataset_splits,
    load_examples_jsonl,
    save_dataset_splits,
    save_examples_jsonl,
    verify_answer,
)
from aaai_rlvr_llc.data.generators import (
    _sample_no_carry_pair,
    _sample_single_carry_pair,
)
from aaai_rlvr_llc.env import (
    GpuDeviceInfo,
    RuntimePaths,
    assert_not_ssh_config,
    assert_supported_gpu,
    check_disk_space,
    recommend_device,
    resolve_runtime_paths,
    select_torch_dtype,
    validate_cuda_device,
    validate_cuda_env_vars,
    validate_remote_env_vars,
    validate_remote_path,
)


# ---------------------------------------------------------------------------
# Independent base-k arithmetic & carry/borrow oracle (never imports generators)
# ---------------------------------------------------------------------------

def _oracle_to_base(value: int, base: int) -> str:
    if value == 0:
        return "0"
    out: list[str] = []
    cur = value
    while cur > 0:
        out.append(str(cur % base))
        cur //= base
    out.reverse()
    return "".join(out)


def _oracle_digits_lsd(value: int, base: int, width: int) -> list[int]:
    digits: list[int] = []
    cur = value
    for _ in range(width):
        digits.append(cur % base)
        cur //= base
    while cur > 0:
        digits.append(cur % base)
        cur //= base
    return digits


def _oracle_has_carry(a: int, b: int, base: int) -> bool:
    width = max(len(_oracle_to_base(a, base)), len(_oracle_to_base(b, base)), 1)
    da = _oracle_digits_lsd(a, base, width)
    db = _oracle_digits_lsd(b, base, width)
    carry = 0
    for i in range(width):
        s = da[i] + db[i] + carry
        if s >= base:
            return True
        carry = 0
    return False


def _oracle_has_borrow(a: int, b: int, base: int) -> bool:
    width = max(len(_oracle_to_base(a, base)), len(_oracle_to_base(b, base)), 1)
    da = _oracle_digits_lsd(a, base, width)
    db = _oracle_digits_lsd(b, base, width)
    borrow = 0
    for i in range(width):
        diff = da[i] - db[i] - borrow
        if diff < 0:
            return True
        borrow = 0
    return False


# ---------------------------------------------------------------------------
# Group 1: Storage Path, SSH Config, Remote Env Vars & Disk Space Guards
# ---------------------------------------------------------------------------

def test_remote_path_and_ssh_guards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_sdb1 = tmp_path / "mnt" / "sdb1"
    fake_sdb1.mkdir(parents=True)

    # Valid direct path under allowed_root
    accepted = validate_remote_path(
        fake_sdb1 / "aaai_rlvr_llc" / "checkpoints",
        allowed_root=fake_sdb1,
    )
    assert accepted == (fake_sdb1 / "aaai_rlvr_llc" / "checkpoints").resolve()

    # Valid symlink ~/storage -> /mnt/sdb1
    fake_home = tmp_path / "home_symlink"
    fake_home.mkdir()
    (fake_home / "storage").symlink_to(fake_sdb1)
    via_symlink = validate_remote_path(
        "~/storage/aaai_rlvr_llc/hf_cache",
        allowed_root=fake_sdb1,
        home_dir=fake_home,
    )
    assert via_symlink == (fake_sdb1 / "aaai_rlvr_llc" / "hf_cache").resolve()

    # Fake non-symlink ~/storage residing outside allowed_root must be rejected
    bad_home = tmp_path / "home_real_dir"
    (bad_home / "storage").mkdir(parents=True)
    with pytest.raises(ValueError):
        validate_remote_path(
            "~/storage/aaai_rlvr_llc",
            allowed_root=fake_sdb1,
            home_dir=bad_home,
        )

    # Reject /, /tmp, ~/.cache, prefix lookalike, and traversal escapes
    for bad_path in (
        Path("/"),
        Path("/tmp"),
        Path("/tmp/aaai_cache"),
        "~/.cache/huggingface",
        tmp_path / "mnt" / "sdb1_fake" / "aaai_rlvr_llc",
        fake_sdb1 / ".." / ".." / "tmp",
    ):
        with pytest.raises(ValueError):
            validate_remote_path(bad_path, allowed_root=fake_sdb1, home_dir=fake_home)

    # Reject empty/whitespace strings even when CWD is inside fake_sdb1
    monkeypatch.chdir(fake_sdb1)
    for empty_path in ("", "   "):
        with pytest.raises(ValueError):
            validate_remote_path(empty_path, allowed_root=fake_sdb1, home_dir=fake_home)
        with pytest.raises(ValueError):
            assert_not_ssh_config(empty_path, home_dir=fake_home)

    # Reject ~/.ssh/config and any symlink pointing to ~/.ssh/config
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir()
    ssh_cfg = ssh_dir / "config"
    ssh_cfg.write_text("Host manas\n", encoding="utf-8")
    ssh_symlink = fake_sdb1 / "sneaky_ssh_link"
    ssh_symlink.symlink_to(ssh_cfg)

    for ssh_target in ("~/.ssh/config", ssh_cfg, ssh_dir, ssh_symlink):
        with pytest.raises(ValueError):
            assert_not_ssh_config(ssh_target, home_dir=fake_home)
        with pytest.raises(ValueError):
            validate_remote_path(ssh_target, allowed_root=fake_sdb1, home_dir=fake_home)


def test_runtime_paths_and_env_var_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_sdb1 = tmp_path / "mnt" / "sdb1"
    fake_sdb1.mkdir(parents=True)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    # Local mode runs cleanly without /mnt/sdb1 (isolated from real os.environ)
    local_paths = resolve_runtime_paths(
        repo_root=repo_root,
        mode="local",
        allowed_remote_root=fake_sdb1,
        env={},
    )
    assert isinstance(local_paths, RuntimePaths)
    local_paths.ensure_dirs()
    assert local_paths.mode == "local"
    assert local_paths.preregistration_path == repo_root / "artifacts" / "preregistration.json"

    # Remote mode confines all storage/caches under allowed_remote_root & exports CUDA pin
    remote_root = fake_sdb1 / "aaai_rlvr_llc"
    remote_paths = resolve_runtime_paths(
        repo_root=repo_root,
        remote_root=remote_root,
        mode="remote",
        allowed_remote_root=fake_sdb1,
        env={},
    )
    assert isinstance(remote_paths, RuntimePaths)
    remote_paths.ensure_dirs()
    assert remote_paths.conda_env_dir == remote_root / "conda_envs" / "rlvr_llc"

    env_dict = remote_paths.to_env_dict()
    assert env_dict["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env_dict["CUDA_VISIBLE_DEVICES"] == "1"
    validated = validate_remote_env_vars(env_dict, allowed_root=fake_sdb1)
    assert validated["HF_HOME"] == (remote_root / "hf_cache").resolve()

    # Reject empty remote_root even when CWD is inside fake_sdb1
    monkeypatch.chdir(fake_sdb1)
    with pytest.raises(ValueError):
        resolve_runtime_paths(
            repo_root=repo_root,
            remote_root="",
            mode="remote",
            allowed_remote_root=fake_sdb1,
            env={},
        )

    # Reject multi-entry CONDA_ENVS_DIRS / CONDA_PKGS_DIRS leaking outside allowed_remote_root or empty segments
    with pytest.raises(ValueError):
        resolve_runtime_paths(
            repo_root=repo_root,
            mode="remote",
            allowed_remote_root=fake_sdb1,
            env={
                "AAAI_REMOTE_ROOT": str(remote_root),
                "CONDA_ENVS_DIRS": f"{fake_sdb1}/a:/tmp/b",
            },
        )
    with pytest.raises(ValueError):
        resolve_runtime_paths(
            repo_root=repo_root,
            mode="remote",
            allowed_remote_root=fake_sdb1,
            env={
                "AAAI_REMOTE_ROOT": str(remote_root),
                "CONDA_PKGS_DIRS": f":{fake_sdb1}/b",
            },
        )
    fake_home = tmp_path / "home_env"
    fake_home.mkdir()
    with pytest.raises(ValueError):
        resolve_runtime_paths(
            repo_root=repo_root,
            mode="local",
            allowed_remote_root=fake_sdb1,
            home_dir=fake_home,
            env={"CONDA_ENVS_DIRS": "~/.ssh/config"},
        )

    # Reject missing/wrong CUDA pinning (e.g. exposing GTX 1080 GPU 0 or 2)
    bad_cuda_env = dict(env_dict)
    bad_cuda_env["CUDA_VISIBLE_DEVICES"] = "0"
    with pytest.raises(ValueError):
        validate_cuda_env_vars(bad_cuda_env)
    with pytest.raises(ValueError):
        validate_remote_env_vars(bad_cuda_env, allowed_root=fake_sdb1)

    bad_order_env = dict(env_dict)
    bad_order_env["CUDA_DEVICE_ORDER"] = "FASTEST_FIRST"
    with pytest.raises(ValueError):
        validate_cuda_env_vars(bad_order_env)

    # Reject any env path leaking onto /tmp
    bad_hf_env = dict(env_dict)
    bad_hf_env["HF_HOME"] = "/tmp/hf_cache"
    with pytest.raises(ValueError):
        validate_remote_env_vars(bad_hf_env, allowed_root=fake_sdb1)


def test_env_scripts_pin_rlvr_llc_and_gpu1() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env_vars_sh = (repo_root / "scripts" / "env_vars.sh").read_text(encoding="utf-8")
    remote_setup_sh = (repo_root / "scripts" / "remote_setup.sh").read_text(encoding="utf-8")
    readme_md = (repo_root / "README.md").read_text(encoding="utf-8")

    assert "CUDA_DEVICE_ORDER=PCI_BUS_ID" in env_vars_sh
    assert "CUDA_VISIBLE_DEVICES=1" in env_vars_sh
    assert 'AAAI_CONDA_ENV_NAME="rlvr_llc"' in env_vars_sh
    assert "/mnt/sdb1" in env_vars_sh
    # Must avoid bash-only ${!var} indirect expansion for zsh compatibility
    assert "${!_aaai_var}" not in env_vars_sh
    assert 'eval "_aaai_val=\\"\\${${_aaai_var}}\\""' in env_vars_sh

    assert "python=3.11" in remote_setup_sh
    assert "AAAI_CONDA_ENV_DIR" in remote_setup_sh
    assert "set +u" in remote_setup_sh
    assert "set -u" in remote_setup_sh
    assert "--no-deps" in readme_md


def test_check_disk_space_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    gib = 1024**3
    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda _path: DiskUsage(total=100 * gib, used=95 * gib, free=5 * gib),
    )
    free_gb, total_gb = check_disk_space(tmp_path, min_free_gb=2.0)
    assert free_gb == pytest.approx(5.0)
    assert total_gb == pytest.approx(100.0)

    with pytest.raises(ValueError):
        check_disk_space(tmp_path, min_free_gb=10.0)


# ---------------------------------------------------------------------------
# Group 2: GPU Dtype Selection & sm_61 Rejection
# ---------------------------------------------------------------------------

def test_gpu_dtype_and_sm61_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    # Supported RTX 3070 (sm_86)
    assert assert_supported_gpu(compute_capability=(8, 6)) == (8, 6)
    assert validate_cuda_device(compute_capability=(8, 6)) == (8, 6)
    assert select_torch_dtype("auto", compute_capability=(8, 6)) == torch.bfloat16
    assert select_torch_dtype("bf16", compute_capability=(8, 6)) == torch.bfloat16
    assert select_torch_dtype("fp16", compute_capability=(8, 6)) == torch.float16
    assert select_torch_dtype("fp32", compute_capability=(8, 6)) == torch.float32
    assert (
        assert_supported_gpu(
            compute_capability=(8, 6),
            env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"},
        )
        == (8, 6)
    )

    # Unsupported GTX 1080 (sm_61) MUST be rejected under torch 2.15.0+cu132
    with pytest.raises(ValueError):
        assert_supported_gpu(compute_capability=(6, 1))
    with pytest.raises(ValueError):
        validate_cuda_device(compute_capability=(6, 1))
    for req in ("auto", "bf16", "fp16", "fp32"):
        with pytest.raises(ValueError):
            select_torch_dtype(req, compute_capability=(6, 1))

    # Env targeting GPU 0/2, FASTEST_FIRST, or CUDA_VISIBLE_DEVICES without PCI_BUS_ID must be rejected
    for bad_env in (
        {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"},
        {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2"},
        {"CUDA_DEVICE_ORDER": "FASTEST_FIRST", "CUDA_VISIBLE_DEVICES": "1"},
        {"CUDA_VISIBLE_DEVICES": "1"},
        {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"},
    ):
        with pytest.raises(ValueError):
            assert_supported_gpu(compute_capability=(8, 6), env=bad_env)
        with pytest.raises(ValueError):
            recommend_device(env=bad_env)

    # CPU fallback for local unit tests (when CUDA env vars are unset)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    assert assert_supported_gpu(cuda_available=False) is None
    assert select_torch_dtype("auto", cuda_available=False) == torch.float32
    assert select_torch_dtype("fp32", cuda_available=False) == torch.float32
    with pytest.raises(ValueError):
        select_torch_dtype("bf16", cuda_available=False)
    with pytest.raises(ValueError):
        select_torch_dtype("fp16", cuda_available=False)

    # recommend_device with mocked heterogeneous GPUs
    monkeypatch.setattr(
        "aaai_rlvr_llc.env.guards.inspect_cuda_devices",
        lambda: [
            GpuDeviceInfo(0, "GTX 1080", 8.0, (6, 1), False, True, is_supported=False),
            GpuDeviceInfo(1, "RTX 3070", 8.0, (8, 6), True, True, is_supported=True),
            GpuDeviceInfo(2, "GTX 1080", 8.0, (6, 1), False, True, is_supported=False),
        ],
    )
    assert recommend_device() == "cuda:1"

    # When env=None, os.environ FASTEST_FIRST / unset CUDA_DEVICE_ORDER must still be caught
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError):
        assert_supported_gpu(compute_capability=(8, 6))
    with pytest.raises(ValueError):
        recommend_device()
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    monkeypatch.setattr(
        "aaai_rlvr_llc.env.guards.inspect_cuda_devices",
        lambda: [
            GpuDeviceInfo(0, "GTX 1080", 8.0, (6, 1), False, True, is_supported=False),
        ],
    )
    with pytest.raises(ValueError):
        recommend_device()

    monkeypatch.setattr("aaai_rlvr_llc.env.guards.inspect_cuda_devices", lambda: [])
    assert recommend_device() == "cpu"

    # select_torch_dtype("bf16", device_index=1) must check is_bf16_supported() under device 1
    current_dev = {"idx": 0}

    @contextmanager
    def _fake_cuda_device(idx: int):
        prev = current_dev["idx"]
        current_dev["idx"] = idx
        try:
            yield
        finally:
            current_dev["idx"] = prev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda idx=0: (6, 1) if idx == 0 else (8, 6),
    )
    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: current_dev["idx"] == 1)

    assert (
        select_torch_dtype(
            "bf16",
            device_index=1,
            env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1"},
        )
        == torch.bfloat16
    )


# ---------------------------------------------------------------------------
# Group 3: JSONL Schema & Validation Roundtrip
# ---------------------------------------------------------------------------

def test_schema_and_jsonl_roundtrip(tmp_path: Path) -> None:
    examples = [
        ArithmeticExample(
            id="ex_1",
            split="train",
            task_family="unfamiliar_base_add",
            prompt="In base 7, compute 12 + 34. Output only 'Answer: <digits>'.",
            canonical_answer="Answer: 46",
            base=7,
            has_carry=False,
            num_digits=2,
            operand_a=9,
            operand_b=25,
            contrast_pair_id=None,
            corrupted_prompt=None,
            corrupted_answer=None,
            metadata={"carry_positions": []},
        ),
        ArithmeticExample(
            id="ex_2",
            split="contrast",
            task_family="unfamiliar_base_add",
            prompt="In base 7, compute 16 + 11. Output only 'Answer: <digits>'.",
            canonical_answer="Answer: 30",
            base=7,
            has_carry=True,
            num_digits=2,
            operand_a=13,
            operand_b=8,
            contrast_pair_id="cp_ex_2",
            corrupted_prompt="In base 7, compute 15 + 11. Output only 'Answer: <digits>'.",
            corrupted_answer="Answer: 26",
            metadata={"carry_positions": [0], "nested": {"flag": True}},
        ),
    ]

    jsonl_path = tmp_path / "examples.jsonl"
    save_examples_jsonl(examples, jsonl_path)
    loaded = load_examples_jsonl(jsonl_path)
    assert loaded == examples

    # Validation failure cases
    with pytest.raises(ValueError):
        ArithmeticExample(
            id="bad_split",
            split="unknown_split",
            task_family="unfamiliar_base_add",
            prompt="p",
            canonical_answer="Answer: 1",
            base=7,
            has_carry=False,
            num_digits=1,
            operand_a=1,
            operand_b=0,
        )
    with pytest.raises(ValueError):
        ArithmeticExample(
            id="bad_base",
            split="train",
            task_family="unfamiliar_base_add",
            prompt="p",
            canonical_answer="Answer: 1",
            base=1,
            has_carry=False,
            num_digits=1,
            operand_a=1,
            operand_b=0,
        )
    with pytest.raises(ValueError):
        ArithmeticExample(
            id="bad_digit",
            split="train",
            task_family="unfamiliar_base_add",
            prompt="p",
            canonical_answer="Answer: 7",
            base=7,
            has_carry=False,
            num_digits=1,
            operand_a=4,
            operand_b=3,
        )
    with pytest.raises(ValueError):
        ArithmeticExample(
            id="bad_bool_int",
            split="train",
            task_family="unfamiliar_base_add",
            prompt="p",
            canonical_answer="Answer: 1",
            base=True,  # type: ignore[arg-type]
            has_carry=False,
            num_digits=1,
            operand_a=1,
            operand_b=0,
        )
    with pytest.raises(ValueError):
        ArithmeticExample(
            id="bad_contrast",
            split="contrast",
            task_family="unfamiliar_base_add",
            prompt="In base 7, compute 12 + 34. Output only 'Answer: <digits>'.",
            canonical_answer="Answer: 46",
            base=7,
            has_carry=False,
            num_digits=2,
            operand_a=9,
            operand_b=25,
            contrast_pair_id="cp_bad",
            corrupted_prompt="In base 7, compute 12 + 33. Output only 'Answer: <digits>'.",
            corrupted_answer="Answer: 46",
        )


# ---------------------------------------------------------------------------
# Group 4: Disjoint Splits, Finite-Space Capacities & Determinism
# ---------------------------------------------------------------------------

def test_capacity_closed_form_matches_bruteforce() -> None:
    for base in (3, 4, 5, 7):
        low, high = base, (base**2) - 1
        bf_total = 0
        bf_carry = 0
        bf_no_carry = 0
        for a in range(low, high + 1):
            for b in range(low, high + 1):
                bf_total += 1
                if _oracle_has_carry(a, b, base):
                    bf_carry += 1
                else:
                    bf_no_carry += 1
        cap = count_addition_pair_capacities(base, 2)
        assert cap == {"total": bf_total, "carry": bf_carry, "no_carry": bf_no_carry}

    assert count_addition_pair_capacities(5, 2) == {
        "total": 400,
        "carry": 310,
        "no_carry": 90,
    }


def test_split_disjointness_determinism_and_capacity_guards(tmp_path: Path) -> None:
    cfg_p0 = Phase0DatasetConfig(
        seed=42,
        base=5,
        num_digits=3,
        train_size=120,
        calibration_size=40,
        discovery_size=40,
        eval_size=60,
        carry_size=40,
        no_carry_size=40,
        contrast_size=40,
        related_size=40,
    )
    ds_p0_a = generate_phase0_dataset(cfg_p0)
    ds_p0_b = generate_phase0_dataset(cfg_p0)
    ds_p0_diff = generate_phase0_dataset(
        Phase0DatasetConfig(
            seed=99,
            base=5,
            num_digits=3,
            train_size=120,
            calibration_size=40,
            discovery_size=40,
            eval_size=60,
            carry_size=40,
            no_carry_size=40,
            contrast_size=40,
            related_size=40,
        )
    )

    assert set(ds_p0_a.keys()) == set(VALID_SPLITS)
    assert_disjoint_splits(ds_p0_a, VALID_SPLITS)
    assert [ex.to_dict() for ex in ds_p0_a["train"]] == [
        ex.to_dict() for ex in ds_p0_b["train"]
    ]
    assert [ex.prompt for ex in ds_p0_a["train"]] != [
        ex.prompt for ex in ds_p0_diff["train"]
    ]

    # Save & reload directory roundtrip
    out_dir = tmp_path / "p0_splits"
    save_dataset_splits(ds_p0_a, out_dir, config=cfg_p0)
    reloaded = load_dataset_splits(out_dir)
    assert set(reloaded.keys()) == set(VALID_SPLITS)
    assert reloaded["eval"] == ds_p0_a["eval"]

    # Pretrained dataset (base 7, num_digits 3) & auto-capping single_digit_add at 49
    cfg_pt = PretrainedDatasetConfig(
        seed=42,
        base=7,
        num_digits=3,
        train_size=200,
        calibration_size=50,
        discovery_size=60,
        eval_size=80,
        carry_size=50,
        no_carry_size=50,
        contrast_size=50,
        related_single_digit_size=100,  # exceeds 7^2 = 49, should auto-cap
        auto_cap_single_digit=True,
        related_carry_bit_size=40,
        related_base10_add_size=40,
        related_sub_size=40,
    )
    ds_pt = generate_pretrained_dataset(cfg_pt)
    assert_disjoint_splits(ds_pt, VALID_SPLITS)
    sd_examples = [ex for ex in ds_pt["related"] if ex.task_family == "single_digit_add"]
    assert len(sd_examples) == 49

    # Finite-space guard: requesting >90 no-carry pairs in base=5, num_digits=2 fails fast
    with pytest.raises(ValueError):
        generate_phase0_dataset(
            Phase0DatasetConfig(
                seed=42,
                base=5,
                num_digits=2,
                train_size=200,
                calibration_size=20,
                discovery_size=20,
                eval_size=20,
                carry_size=20,
                no_carry_size=20,
                contrast_size=20,
                related_size=20,
            )
        )

    # Regression: base=2 multi-digit sampling helpers must raise ValueError (not IndexError)
    with pytest.raises(ValueError):
        _sample_single_carry_pair(base=2, num_digits=2, rng=random.Random(0))
    with pytest.raises(ValueError):
        _sample_no_carry_pair(base=2, num_digits=2, rng=random.Random(0))

    # Regression: PretrainedDatasetConfig(num_digits=1) must raise ValueError (prevents prompt collision)
    with pytest.raises(ValueError):
        PretrainedDatasetConfig(num_digits=1)

    # Regression: tight finite-space contrast allocation (base=3, num_digits=2) must not be starved
    cfg_tight = Phase0DatasetConfig(
        seed=0,
        base=3,
        num_digits=2,
        train_size=2,
        calibration_size=0,
        discovery_size=0,
        eval_size=0,
        carry_size=18,
        no_carry_size=0,
        contrast_size=10,
        related_size=0,
    )
    ds_tight = generate_phase0_dataset(cfg_tight)
    assert len(ds_tight["contrast"]) == 10
    assert_disjoint_splits(ds_tight, VALID_SPLITS)


# ---------------------------------------------------------------------------
# Group 5: Independent Digit-by-Digit Carry & Answer Oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("base", [5, 7, 8, 9])
def test_carry_math_against_independent_oracle(base: int) -> None:
    ds = generate_pretrained_dataset(
        PretrainedDatasetConfig(
            seed=7 + base,
            base=base,
            num_digits=3,
            train_size=80,
            calibration_size=30,
            discovery_size=30,
            eval_size=40,
            carry_size=40,
            no_carry_size=40,
            contrast_size=40,
            related_single_digit_size=20,
            related_carry_bit_size=20,
            related_base10_add_size=20,
            related_sub_size=20,
        )
    )

    assert all(ex.has_carry is True for ex in ds["carry"])
    assert all(ex.has_carry is False for ex in ds["no_carry"])

    for _split_name, records in ds.items():
        for ex in records:
            if ex.task_family in {"unfamiliar_base_add", "single_digit_add", "base10_add"}:
                assert ex.has_carry == _oracle_has_carry(ex.operand_a, ex.operand_b, ex.base)
                expected_ans = f"Answer: {_oracle_to_base(ex.operand_a + ex.operand_b, ex.base)}"
                assert ex.canonical_answer == expected_ans
                assert verify_answer(ex.canonical_answer, expected_ans) == 1.0
            elif ex.task_family == "carry_bit":
                expected_carry = _oracle_has_carry(ex.operand_a, ex.operand_b, ex.base)
                assert ex.has_carry == expected_carry
                assert ex.canonical_answer == ("Answer: 1" if expected_carry else "Answer: 0")
            elif ex.task_family == "unfamiliar_base_sub":
                assert ex.operand_a >= ex.operand_b
                assert ex.has_carry == _oracle_has_borrow(ex.operand_a, ex.operand_b, ex.base)
                expected_ans = f"Answer: {_oracle_to_base(ex.operand_a - ex.operand_b, ex.base)}"
                assert ex.canonical_answer == expected_ans


# ---------------------------------------------------------------------------
# Group 6: Contrast Pair Validity
# ---------------------------------------------------------------------------

def test_contrast_pair_validity() -> None:
    ds = generate_pretrained_dataset(
        PretrainedDatasetConfig(
            seed=123,
            base=7,
            num_digits=3,
            train_size=60,
            calibration_size=20,
            discovery_size=40,
            eval_size=40,
            carry_size=20,
            no_carry_size=20,
            contrast_size=60,
            related_single_digit_size=10,
            related_carry_bit_size=10,
            related_base10_add_size=10,
            related_sub_size=10,
        )
    )

    contrast_records = ds["contrast"]
    assert len(contrast_records) == 60
    assert any(ex.has_carry for ex in contrast_records)
    assert any(not ex.has_carry for ex in contrast_records)

    for ex in contrast_records:
        assert ex.contrast_pair_id is not None
        assert ex.corrupted_prompt is not None and ex.corrupted_prompt != ex.prompt
        assert ex.corrupted_answer is not None and ex.corrupted_answer != ex.canonical_answer
        assert verify_answer(ex.corrupted_answer, ex.canonical_answer) == 0.0

        c_meta = ex.metadata["contrast"]
        corr_a = c_meta["corrupted_a"]
        corr_b = c_meta["corrupted_b"]

        # Width-preserving single-digit flip check using independent digit decomposition
        clean_a_digits = _oracle_digits_lsd(ex.operand_a, ex.base, ex.num_digits)
        clean_b_digits = _oracle_digits_lsd(ex.operand_b, ex.base, ex.num_digits)
        corr_a_digits = _oracle_digits_lsd(corr_a, ex.base, ex.num_digits)
        corr_b_digits = _oracle_digits_lsd(corr_b, ex.base, ex.num_digits)
        assert len(corr_a_digits) == ex.num_digits
        assert len(corr_b_digits) == ex.num_digits

        diff_count = sum(x != y for x, y in zip(clean_a_digits, corr_a_digits)) + sum(
            x != y for x, y in zip(clean_b_digits, corr_b_digits)
        )
        assert diff_count == 1

        # Contrast split requires carry toggle
        assert _oracle_has_carry(corr_a, corr_b, ex.base) != ex.has_carry


# ---------------------------------------------------------------------------
# Group 7: verify_answer & extract_canonical_answer Edge Cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected", "strict_score", "reasoning_score"),
    [
        ("Answer: 102", "Answer: 102", 1.0, 1.0),
        ("Answer: 0", "Answer: 0", 1.0, 1.0),
        ("Answer: -5", "Answer: -5", 1.0, 1.0),
        ("  Answer: 102\n", "Answer: 102", 1.0, 1.0),
        ("", "Answer: 102", 0.0, 0.0),
        ("   \n\t ", "Answer: 102", 0.0, 0.0),
        ("102", "Answer: 102", 0.0, 0.0),
        ("answer: 102", "Answer: 102", 0.0, 0.0),
        ("Answer:102", "Answer: 102", 0.0, 0.0),
        ("Answer:  102", "Answer: 102", 0.0, 0.0),
        ("Answer:\n102", "Answer: 102", 0.0, 0.0),
        ("Let us add digits.\nAnswer: 102", "Answer: 102", 0.0, 1.0),
        ("Answer: 102 extra", "Answer: 102", 0.0, 0.0),
        ("Answer: 102.", "Answer: 102", 0.0, 0.0),
        ("Answer: 102 (maybe)", "Answer: 102", 0.0, 0.0),
        ("Answer: 102\nmore", "Answer: 102", 0.0, 0.0),
        ("Answer: 101\nAnswer: 102", "Answer: 102", 0.0, 0.0),
        ("Answer: 102\nAnswer: 102", "Answer: 102", 0.0, 0.0),
        ("Answer: 0102", "Answer: 102", 0.0, 0.0),
        ("Answer: 1020", "Answer: 102", 0.0, 0.0),
    ],
)
def test_verify_answer_edge_cases(
    text: str,
    expected: str,
    strict_score: float,
    reasoning_score: float,
) -> None:
    assert verify_answer(text, expected) == strict_score
    assert verify_answer(text, expected, allow_reasoning_prefix=True) == reasoning_score


def test_verify_answer_termination_and_invalid_inputs() -> None:
    assert verify_answer("Answer: 102", "Answer: 102", terminated=False) == 0.0
    assert extract_canonical_answer("Answer: 42") == "Answer: 42"
    assert extract_canonical_answer("Answer: 0") == "Answer: 0"
    assert extract_canonical_answer("Answer: -5") == "Answer: -5"
    assert extract_canonical_answer("Reasoning\nAnswer: 42") is None
    assert extract_canonical_answer("Reasoning\nAnswer: 42", allow_reasoning_prefix=True) == "Answer: 42"

    # Regression: reject leading zeros and -0 in both extract_canonical_answer and verify_answer
    for bad_answer in ("Answer: 0102", "Answer: 00", "Answer: -0", "Answer: -05"):
        assert extract_canonical_answer(bad_answer) is None
        assert extract_canonical_answer(f"Steps\n{bad_answer}", allow_reasoning_prefix=True) is None
        with pytest.raises(ValueError):
            verify_answer(bad_answer, bad_answer)

    with pytest.raises(ValueError):
        verify_answer("Answer: 102", "102")
    with pytest.raises(TypeError):
        extract_canonical_answer(102)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Group 8: Sequence Log-Prob, Expected Regret R(theta) & NLL with EOS
# ---------------------------------------------------------------------------

def _manual_float64_seq_logprob(
    logits_1d: torch.Tensor,
    target_tokens_with_eos: list[int],
) -> float:
    l64 = logits_1d.to(torch.float64)
    log_probs = l64 - torch.logsumexp(l64, dim=-1, keepdim=True)
    total = 0.0
    for step, tok in enumerate(target_tokens_with_eos):
        total += float(log_probs[step, tok].item())
    return total


def test_sequence_logprob_regret_and_nll_with_eos() -> None:
    torch.manual_seed(0)
    vocab_size = 16
    eos_id = 2

    # Mode 1: Target-only logits (S == T + 1)
    logits_1d = torch.randn(4, vocab_size, dtype=torch.float32, requires_grad=True)
    targets_1d = torch.tensor([5, 8, 11], dtype=torch.long)
    lp_1d = compute_sequence_logprob_with_eos(logits_1d, targets_1d, eos_id)
    expected_1d = _manual_float64_seq_logprob(logits_1d.detach(), [5, 8, 11, eos_id])
    assert lp_1d.shape == ()
    assert lp_1d.dtype == torch.float32
    assert float(lp_1d.item()) == pytest.approx(expected_1d, abs=1e-5)

    # Lowering EOS logit strictly decreases log-prob and increases R(theta)
    logits_low_eos = logits_1d.detach().clone()
    logits_low_eos[3, eos_id] -= 4.0
    lp_low_eos = compute_sequence_logprob_with_eos(logits_low_eos, targets_1d, eos_id)
    assert float(lp_low_eos.item()) < float(lp_1d.item())
    r_high = compute_expected_regret_from_logits(logits_1d.detach(), targets_1d, eos_id)
    r_low = compute_expected_regret_from_logits(logits_low_eos, targets_1d, eos_id)
    assert float(r_low.item()) > float(r_high.item())

    # Batched Mode 1 with right-padding
    logits_b = torch.randn(2, 4, vocab_size, dtype=torch.float32, requires_grad=True)
    targets_b = torch.tensor([[5, 8, 11], [6, 9, 0]], dtype=torch.long)
    attn_b = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long)
    lp_b = compute_sequence_logprob_with_eos(logits_b, targets_b, eos_id, attention_mask=attn_b)
    assert lp_b.shape == (2,)
    assert float(lp_b[0].item()) == pytest.approx(
        _manual_float64_seq_logprob(logits_b.detach()[0], [5, 8, 11, eos_id]), abs=1e-5
    )
    assert float(lp_b[1].item()) == pytest.approx(
        _manual_float64_seq_logprob(logits_b.detach()[1], [6, 9, eos_id]), abs=1e-5
    )

    # Mode 1 rejects target_ids containing eos_token_id
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            logits_1d.detach(),
            torch.tensor([5, eos_id, 11]),
            eos_id,
        )

    # Mode 2: Full-sequence causal LM logits (right-padded vs left-padded)
    # Seq 0: [prompt(3), ans(2), eos, pad] -> length 7, active=6, prompt_len=3
    # Seq 1: [pad, prompt(2), ans(3), eos] -> length 7, active=6, prompt_len=2
    full_ids = torch.tensor(
        [
            [10, 11, 12, 5, 6, eos_id, 0],
            [0, 13, 14, 7, 8, 9, eos_id],
        ],
        dtype=torch.long,
    )
    full_attn = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    full_logits = torch.randn(2, 7, vocab_size, dtype=torch.float32, requires_grad=True)
    lp_full = compute_sequence_logprob_with_eos(
        full_logits,
        full_ids,
        eos_id,
        attention_mask=full_attn,
        prompt_lengths=[3, 2],
    )
    exp0 = _manual_float64_seq_logprob(full_logits.detach()[0, 2:5], [5, 6, eos_id])
    exp1 = _manual_float64_seq_logprob(full_logits.detach()[1, 2:6], [7, 8, 9, eos_id])
    assert float(lp_full[0].item()) == pytest.approx(exp0, abs=1e-5)
    assert float(lp_full[1].item()) == pytest.approx(exp1, abs=1e-5)

    # Verify gradient flows only to active prediction logits (positions 2..4 for seq0)
    loss = compute_expected_regret_from_logits(
        full_logits,
        full_ids,
        eos_id,
        attention_mask=full_attn,
        prompt_lengths=[3, 2],
    )
    nll = compute_sequence_nll_from_logits(
        full_logits.detach(),
        full_ids,
        eos_id,
        attention_mask=full_attn,
        prompt_lengths=[3, 2],
    )
    assert 0.0 <= float(loss.item()) <= 1.0
    assert float(nll.item()) > 0.0
    loss.backward()
    assert full_logits.grad is not None
    assert full_logits.grad[0, :2].abs().sum().item() == 0.0
    assert full_logits.grad[0, 5:].abs().sum().item() == 0.0
    assert full_logits.grad[0, 2:5].abs().sum().item() > 0.0
    assert full_logits.grad[1, :2].abs().sum().item() == 0.0
    assert full_logits.grad[1, 6:].abs().sum().item() == 0.0
    assert full_logits.grad[1, 2:6].abs().sum().item() > 0.0

    # Mode 2 with -100 labels and invariance to prompt/pad logits
    labels = torch.tensor([[-100, -100, -100, 5, 6, eos_id, -100]], dtype=torch.long)
    logits_m2 = torch.randn(1, 7, vocab_size, dtype=torch.float32)
    logits_m2_pert = logits_m2.clone()
    logits_m2_pert[0, :2] += 50.0
    logits_m2_pert[0, 5:] -= 50.0
    assert torch.allclose(
        compute_sequence_logprob_with_eos(logits_m2, labels, eos_id),
        compute_sequence_logprob_with_eos(logits_m2_pert, labels, eos_id),
        atol=1e-6,
    )

    # Mode 2 must reject missing EOS at last active position
    bad_labels = torch.tensor([[-100, -100, -100, 5, 6, 7, -100]], dtype=torch.long)
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(logits_m2, bad_labels, eos_id)

    # Regression: Mode 2 & Mode 3 must reject double-EOS and premature-EOS
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            torch.zeros(1, 5, vocab_size),
            torch.tensor([[10, 11, 5, eos_id, eos_id]], dtype=torch.long),
            eos_id,
            prompt_lengths=[2],
        )
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            torch.zeros(1, 6, vocab_size),
            torch.tensor([[10, 11, eos_id, 5, 6, eos_id]], dtype=torch.long),
            eos_id,
            prompt_lengths=[2],
        )
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            torch.zeros(1, 3, vocab_size),
            torch.tensor([[5, eos_id, eos_id]], dtype=torch.long),
            eos_id,
            logits_are_shifted=True,
        )
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            torch.zeros(1, 4, vocab_size),
            torch.tensor([[5, eos_id, 6, eos_id]], dtype=torch.long),
            eos_id,
            logits_are_shifted=True,
        )

    # Mode 3: pre-shifted logits
    shifted_logits = logits_m2[:, 2:5, :]
    shifted_targets = torch.tensor([[5, 6, eos_id]], dtype=torch.long)
    lp_m3 = compute_sequence_logprob_with_eos(
        shifted_logits,
        shifted_targets,
        eos_id,
        logits_are_shifted=True,
    )
    assert torch.allclose(
        lp_m3,
        compute_sequence_logprob_with_eos(logits_m2, labels, eos_id),
        atol=1e-6,
    )

    # Regression: passing both target_mask and prompt_lengths must raise ValueError
    valid_tmask_m2 = torch.tensor([[0, 0, 0, 1, 1, 1, 0]], dtype=torch.bool)
    assert torch.allclose(
        compute_sequence_logprob_with_eos(
            logits_m2,
            torch.tensor([[10, 11, 12, 5, 6, eos_id, 0]], dtype=torch.long),
            eos_id,
            target_mask=valid_tmask_m2,
        ),
        lp_m3,
        atol=1e-6,
    )
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            logits_m2,
            torch.tensor([[10, 11, 12, 5, 6, eos_id, 0]], dtype=torch.long),
            eos_id,
            prompt_lengths=[3],
            target_mask=valid_tmask_m2,
        )
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            shifted_logits,
            shifted_targets,
            eos_id,
            prompt_lengths=[0],
            target_mask=torch.tensor([[1, 1, 1]], dtype=torch.bool),
            logits_are_shifted=True,
        )

    # Regression: non-contiguous target_mask must raise ValueError in Modes 2 & 3
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            logits_m2,
            torch.tensor([[10, 11, 5, 0, 6, eos_id, 0]], dtype=torch.long),
            eos_id,
            target_mask=torch.tensor([[0, 0, 1, 0, 1, 1, 0]], dtype=torch.bool),
        )
    with pytest.raises(ValueError):
        compute_sequence_logprob_with_eos(
            logits_m2[:, 2:6, :],
            torch.tensor([[5, 0, 6, eos_id]], dtype=torch.long),
            eos_id,
            target_mask=torch.tensor([[1, 0, 1, 1]], dtype=torch.bool),
            logits_are_shifted=True,
        )

    # Regression: -inf masked inactive pad logits must yield finite values and finite grads (never NaN)
    inf_logits_m1 = torch.randn(1, 4, vocab_size, dtype=torch.float32)
    inf_logits_m1[0, 2, 0] = float("-inf")
    inf_logits_m1.requires_grad_(True)
    lp_inf_m1 = compute_sequence_logprob_with_eos(
        inf_logits_m1,
        torch.tensor([[5, 6, 0]], dtype=torch.long),
        eos_id,
        attention_mask=torch.tensor([[1, 1, 0]], dtype=torch.long),
    )
    assert torch.isfinite(lp_inf_m1).all()
    lp_inf_m1.sum().backward()
    assert inf_logits_m1.grad is not None and torch.isfinite(inf_logits_m1.grad).all()

    inf_logits_m2 = torch.randn(1, 5, vocab_size, dtype=torch.float32)
    inf_logits_m2[0, 3, 0] = float("-inf")
    inf_logits_m2.requires_grad_(True)
    reg_inf_m2 = compute_expected_regret_from_logits(
        inf_logits_m2,
        torch.tensor([[10, 5, eos_id, 0, 0]], dtype=torch.long),
        eos_id,
        attention_mask=torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long),
        prompt_lengths=[1],
    )
    assert torch.isfinite(reg_inf_m2).all()
    reg_inf_m2.backward()
    assert inf_logits_m2.grad is not None and torch.isfinite(inf_logits_m2.grad).all()

    # bfloat16 extreme-logit fp32 numerical stability & backward() gradient check
    bf16_logits = torch.tensor(
        [[[40.0, -40.0, -40.0], [-40.0, 40.0, -40.0], [-40.0, -40.0, 40.0]]],
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    bf16_targets = torch.tensor([[0, 1]], dtype=torch.long)
    bf16_lp = compute_sequence_logprob_with_eos(bf16_logits, bf16_targets, eos_token_id=2)
    bf16_reg = compute_expected_regret_from_logits(bf16_logits, bf16_targets, eos_token_id=2)
    assert bf16_lp.dtype == torch.float32
    assert torch.isfinite(bf16_lp).all()
    assert float(bf16_lp.item()) <= 0.0
    assert 0.0 <= float(bf16_reg.item()) <= 1.0
    bf16_reg.backward()
    assert bf16_logits.grad is not None
    assert bf16_logits.grad.dtype == torch.bfloat16
    assert torch.isfinite(bf16_logits.grad).all()
