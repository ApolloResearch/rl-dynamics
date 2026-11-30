"""Plan custody and workload checks against the actual pilot configuration and retained rows."""

import json
import shutil
from pathlib import Path

import pytest

from rl_diversity_toy_companies.common.data import load_yaml
from rl_diversity_toy_companies.constants import HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH
from rl_diversity_toy_companies.paths import PACKAGE_DIR, repo_root
from rl_diversity_toy_companies.rl.company_sweep_archive import (
    _durable_model,
    _receipt,
    read_checkpoint_custody,
    verify_run_acceptance_tree,
)
from rl_diversity_toy_companies.rl.company_sweep_config import CAMPAIGN_PATH, file_sha256
from rl_diversity_toy_companies.rl.company_sweep_driver import (
    QualificationDriverInvocation,
    QualificationDriverPlan,
    _read_width_selection,
    check_driver_row_limits,
    read_retained_driver,
    retain_driver_plan,
    scheduled_response_budget,
    validate_driver_plan,
)
from rl_diversity_toy_companies.rl.company_sweep_provenance import qualification_design
from rl_diversity_toy_companies.rl.company_sweep_publication import build_sweep_snapshot
from rl_diversity_toy_companies.rl.company_sweep_qualification import (
    check_driver_continuation,
)
from rl_diversity_toy_companies.rl.company_sweep_response_qualification import (
    ResponseCaptureLimits,
)
from rl_diversity_toy_companies.rl.company_sweep_runtime import configuration_digest
from rl_diversity_toy_companies.rl.company_sweep_selection import (
    WidthSelectionPlan,
    select_projection_width,
)
from rl_diversity_toy_companies.rl.dataset import MultiEnvDataset, MultiEnvDatasetConfig
from rl_diversity_toy_companies.rl.train import (
    RLTrainConfig,
    _load_hidden_skill_gap_readout_problems,
)
from rl_diversity_toy_companies.tests.test_company_sweep_archive import ArchiveInput
from rl_diversity_toy_companies.tests.test_company_sweep_numerics import RetainedRows
from rl_diversity_toy_companies.tests.test_company_sweep_numerics import (
    retained_rows as retained_rows,
)
from rl_diversity_toy_companies.tests.test_company_sweep_publication import CompletedReplay
from rl_diversity_toy_companies.tests.test_company_sweep_publication import (
    completed_replay as completed_replay,
)
from rl_diversity_toy_companies.tests.test_company_sweep_publication import (
    retained_archive_input as retained_archive_input,
)
from rl_diversity_toy_companies.tests.test_company_sweep_selection import (
    retained_width_plan as retained_width_plan,
)


@pytest.fixture
def configuration(tmp_path: Path) -> RLTrainConfig:
    template = repo_root() / "tmp/company_sweep_operations/pilot_v2_pod/config.yaml"
    config = RLTrainConfig.model_validate(load_yaml(template))
    return config.model_copy(update={"run_dir": tmp_path / "attempt"})


@pytest.fixture
def driver_plan(configuration: RLTrainConfig, retained_rows: RetainedRows) -> QualificationDriverPlan:
    options = configuration.company_sweep
    assert options is not None
    design = qualification_design()
    return QualificationDriverPlan.model_validate(
        {
            "configuration_sha256": configuration_digest(configuration),
            "policy_sha256": file_sha256(CAMPAIGN_PATH / "qualification_policy.yaml"),
            "response_helper_sha256": file_sha256(PACKAGE_DIR / "rl/company_sweep_response_qualification.py"),
            "candidate_widths": design["candidate_sketch_dimensions"],
            "response_limits": ResponseCaptureLimits(
                maximum_native_calls=2 * (len(retained_rows.train) + len(retained_rows.readout)),
                maximum_rows_per_objective=len(retained_rows.train),
                coordinate_buffer_reservation_bytes=options.minimum_host_available_bytes,
            ),
            "maximum_training_rows": len(retained_rows.train),
            "maximum_full_readout_rows": len(retained_rows.readout),
            "maximum_prefix_rows": len(retained_rows.readout),
            "maximum_control_rows": len(retained_rows.train) + len(retained_rows.readout),
            "update_extra_host_reservation_bytes": options.minimum_host_available_bytes,
        }
    )


def test_driver_retains_original_bytes_and_refuses_changed_custody(
    tmp_path: Path, configuration: RLTrainConfig, driver_plan: QualificationDriverPlan
) -> None:
    source = tmp_path / "plan.yaml"
    _durable_model(source, driver_plan)
    original = source.read_text()
    expected_sha256 = file_sha256(source)
    receipt = retain_driver_plan(source, configuration)
    retained = QualificationDriverInvocation.model_validate(json.loads(receipt.read_bytes()))
    assert retained.source_text == original
    assert retained.source_sha256 == expected_sha256
    source.write_text(original + "\n")
    assert read_retained_driver(receipt, configuration) == driver_plan
    with pytest.raises(FileExistsError, match="fresh attempt"):
        retain_driver_plan(source, configuration)
    _durable_model(receipt, retained.model_copy(update={"source_text": retained.source_text + "\n"}))
    with pytest.raises(ValueError, match="byte identity"):
        read_retained_driver(receipt, configuration)


def test_driver_rejects_expanded_real_row_workload(
    driver_plan: QualificationDriverPlan, retained_rows: RetainedRows
) -> None:
    check_driver_row_limits(driver_plan, len(retained_rows.train), len(retained_rows.readout), 0, 0)
    restricted = driver_plan.model_copy(update={"maximum_training_rows": len(retained_rows.train) - 1})
    with pytest.raises(ValueError, match="per-stage workload"):
        check_driver_row_limits(restricted, len(retained_rows.train), len(retained_rows.readout), 0, 0)


def test_confirmation_cannot_bind_unresolved_width_evidence(
    tmp_path: Path,
    configuration: RLTrainConfig,
    driver_plan: QualificationDriverPlan,
    retained_width_plan: WidthSelectionPlan,
) -> None:
    selection = select_projection_width(retained_width_plan, [])
    path = tmp_path / "unresolved_width.yaml"
    _durable_model(path, selection)
    plan = driver_plan.model_copy(update={"width_selection": _receipt(path, None)})
    with pytest.raises(ValueError, match="selection bytes before sampling"):
        validate_driver_plan(plan, configuration)
    with pytest.raises(ValueError, match="original bytes"):
        validate_driver_plan(plan, configuration, path.read_text() + "\n")
    with pytest.raises(ValueError, match="declared selected width"):
        validate_driver_plan(plan, configuration, path.read_text())
    with pytest.raises(ValueError, match="no declared file identity"):
        validate_driver_plan(driver_plan, configuration, path.read_text())


@pytest.mark.parametrize("corruption", ["unregistered", "oversized", "nonpositive"])
def test_malformed_width_is_rejected_before_confirmation_sampling(
    tmp_path: Path, driver_plan: QualificationDriverPlan, retained_width_plan: WidthSelectionPlan, corruption: str
) -> None:
    original = select_projection_width(retained_width_plan, [])
    width = (
        min(retained_width_plan.candidate_widths) - 1
        if corruption == "unregistered"
        else retained_width_plan.maximal_projection.maximum_sketch_dimension + 1
        if corruption == "oversized"
        else 0
    )
    plan = retained_width_plan
    if corruption != "unregistered":
        plan = plan.model_copy(update={"candidate_widths": [*plan.candidate_widths, width]})
    # Corrupt transport fields only; this is deliberately invalid, not fabricated passing evidence.
    changed = original.model_copy(update={"status": "passed", "selected_width": width, "plan": plan})
    path = tmp_path / "malformed_width.yaml"
    _durable_model(path, changed)
    driver = driver_plan.model_copy(update={"width_selection": _receipt(path, None), "candidate_widths": [width]})
    with pytest.raises(ValueError, match="declared selected width"):
        _read_width_selection(driver, path.read_text())


def test_schedule_bound_rejects_insufficient_calls_and_payload_before_sampling(
    configuration: RLTrainConfig, driver_plan: QualificationDriverPlan, retained_archive_input: ArchiveInput
) -> None:
    configuration = configuration.model_copy(update={"readout_config_path": HIDDEN_SKILL_GAP_READOUT_CONFIG_PATH})
    panel = _load_hidden_skill_gap_readout_problems(configuration)
    assert panel is not None
    dataset = MultiEnvDataset.from_config(
        MultiEnvDatasetConfig(
            batch_size=configuration.batch_size,
            epochs=configuration.epochs,
            seed=configuration.seed,
            companies=configuration.companies,
        )
    )
    options = configuration.company_sweep
    assert options is not None and options.qualification_start_step is not None
    batch = dataset.get_batch(options.qualification_start_step)
    plan = driver_plan.model_copy(
        update={
            "maximum_control_rows": 2 * (len(batch) + 2 * len(panel)),
            "maximum_prefix_rows": len(panel) * options.prefix_differentiated_per_prompt,
        }
    )
    # This is the coordinate-only arithmetic bound on real scheduled inputs, not a model-buffer measurement.
    budget = scheduled_response_budget(
        config=configuration,
        plan=plan,
        training_problems=batch,
        readout_problems=panel,
        basis=retained_archive_input.spec.basis,
        registered_buffer_sizes=[],
    )
    assert budget.training_rows == len(batch) * configuration.group_size
    assert budget.full_readout_rows == len(panel) * configuration.readout_group_size
    assert budget.native_call_upper_bound > 0
    with pytest.raises(ValueError, match="call limit"):
        scheduled_response_budget(
            config=configuration,
            plan=plan.model_copy(
                update={
                    "response_limits": plan.response_limits.model_copy(
                        update={"maximum_native_calls": budget.native_call_upper_bound - 1}
                    )
                }
            ),
            training_problems=batch,
            readout_problems=panel,
            basis=retained_archive_input.spec.basis,
            registered_buffer_sizes=[],
        )
    with pytest.raises(ValueError, match="coordinate-buffer reservation"):
        scheduled_response_budget(
            config=configuration,
            plan=plan.model_copy(
                update={
                    "response_limits": plan.response_limits.model_copy(
                        update={"coordinate_buffer_reservation_bytes": budget.coordinate_payload_upper_bound_bytes - 1}
                    )
                }
            ),
            training_problems=batch,
            readout_problems=panel,
            basis=retained_archive_input.spec.basis,
            registered_buffer_sizes=[],
        )


def test_resume_rejects_omitted_driver_and_changed_retained_plan(
    tmp_path: Path,
    completed_replay: CompletedReplay,
    configuration: RLTrainConfig,
    driver_plan: QualificationDriverPlan,
) -> None:
    custody_path = next(completed_replay.root.rglob("custody.yaml"))
    custody = read_checkpoint_custody(custody_path)
    check_driver_continuation(custody_path, False)
    with pytest.raises(ValueError, match="driver presence"):
        check_driver_continuation(custody_path, True)

    config = configuration.model_copy(update={"run_dir": completed_replay.root / custody.state.attempt_id})
    source = tmp_path / "plan.yaml"
    _durable_model(source, driver_plan)
    invocation = retain_driver_plan(source, config)
    _durable_model(
        custody_path,
        custody.model_copy(
            update={"resume_files": [*custody.resume_files, _receipt(invocation, completed_replay.root)]}
        ),
    )
    check_driver_continuation(custody_path, True)
    with pytest.raises(ValueError, match="driver presence"):
        check_driver_continuation(custody_path, False)
    invocation.write_bytes(invocation.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum mismatch"):
        check_driver_continuation(custody_path, True)


def test_driver_replays_are_preserved_without_duplicate_primary_acceptance(completed_replay: CompletedReplay) -> None:
    root = completed_replay.root
    acceptance = completed_replay.acceptance
    primary = (root / acceptance.collections[0].path).parent
    replay = root / acceptance.attempt_id / "diagnostic_replay" / primary.name
    shutil.copytree(primary, replay)
    with pytest.raises(ValueError, match="incomplete or duplicated"):
        verify_run_acceptance_tree(root, acceptance.attempt_id, acceptance.scheduled_steps, acceptance.terminal_step)
    driver = root / acceptance.attempt_id / "qualification" / "driver" / "update"
    driver.mkdir(parents=True)
    replay.parent.rename(driver / "diagnostic_replay")
    observed = verify_run_acceptance_tree(
        root, acceptance.attempt_id, acceptance.scheduled_steps, acceptance.terminal_step
    )
    assert observed == acceptance
    diagnostic = driver / "diagnostic_replay" / primary.name
    required_files = {path.relative_to(root).as_posix() for path in diagnostic.rglob("*") if path.is_file()}
    assert required_files
    for accepted in (None, acceptance):
        snapshot = build_sweep_snapshot(root, accepted)
        assert required_files <= {file.path for file in snapshot.files}
