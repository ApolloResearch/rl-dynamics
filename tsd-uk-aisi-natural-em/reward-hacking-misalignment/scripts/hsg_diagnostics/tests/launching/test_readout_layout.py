from pathlib import Path

import pytest
from hsg_diagnostics.constants import ReadoutGroupSize
from hsg_diagnostics.launch import _static_validation_request, _trainer_argv
from hsg_diagnostics.launching.launch_config import LaunchRequest
from hsg_diagnostics.launching.production_template import build_production_template, load_production_template_base
from hsg_diagnostics.readout_and_terms.readout_config import load_readout_config


@pytest.mark.parametrize(("group_size", "count", "per_rank"), [(12, 576, 144), (24, 1152, 288), (48, 2304, 576)])
def test_layout_reaches_generation_and_archive_contract(
    tmp_path: Path, group_size: ReadoutGroupSize, count: int, per_rank: int
) -> None:
    project = Path(__file__).parents[4]
    panel = load_readout_config(
        project / f"scripts/hsg_diagnostics/readout_and_terms/configs/readout_config_v4_48x{group_size}.yaml"
    )
    assert panel.row_count == count
    assert panel.rows_per_rank == per_rank
    run_name = f"aisi_hsg_kl002_seed2_train4x16_readout48x{group_size}_400step_rep1_20261002-120000_abcd"
    request = build_production_template(
        load_production_template_base(project),
        run_name=run_name,
        beta=0.02,
        project_dir=project,
        run_dir=tmp_path / run_name,
        repository_commit="a" * 40,
        stop_after_steps=0,
        expected_account_id="123456789012",
        expected_role_name="HsgRole",
        readout_group_size=group_size,
    )
    assert request.trainer.inspect_logs.diagnostic_readout_samples_per_step == count
    assert request.trainer.inspect_logs.final_readout_samples == count
    assert request.paths.readout_config.name == f"readout_config_v4_48x{group_size}.yaml"
    execution = request.resolve_execution_paths()
    argv = _trainer_argv(request, execution)
    assert argv[argv.index("--readout-group-size") + 1] == str(group_size)
    assert _static_validation_request(request, execution).readout_group_size == group_size


@pytest.mark.parametrize("mismatch", ["run_name", "config_path", "group_size"])
def test_declared_layout_cannot_disagree_with_run_identity(tmp_path: Path, mismatch: str) -> None:
    project = Path(__file__).parents[4]
    request = load_production_template_base(project)
    payload = request.model_dump(mode="python")
    if mismatch == "run_name":
        new_name = request.identity.run_name.replace("48x12", "48x48")
        payload["identity"]["run_name"] = new_name
        payload["paths"]["run_dir"] = tmp_path / new_name
        payload["process"]["tmux_session"] = new_name
        payload["storage"]["s3_run_root"] = request.storage.s3_run_root.replace("48x12", "48x48")
    elif mismatch == "config_path":
        payload["paths"]["readout_config"] = request.paths.readout_config.with_name("readout_config_v4_48x48.yaml")
    else:
        payload["trainer"]["readout_group_size"] = 48
    with pytest.raises(ValueError):
        LaunchRequest.model_validate(payload)
