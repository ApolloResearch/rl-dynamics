from pathlib import Path

import typer

from rl_diversity_toy_companies.rl.company_sweep_publication import (
    evict_completed_sweep_run,
    restore_sweep_snapshot,
)

app = typer.Typer(
    help="Restore verified company snapshots and evict explicit completed run roots.",
    pretty_exceptions_enable=False,
)


@app.command()
def restore(s3_uri: str, snapshot_sha256: str, destination: Path, receipt: Path) -> None:
    """Restore into a fresh directory and save the verification receipt outside it."""
    result = restore_sweep_snapshot(s3_uri, snapshot_sha256, destination, receipt)
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def evict(run_root: Path, restore_receipt: Path, operation_receipt: Path) -> None:
    """Delete this inactive completed run only after local and remote readback checks."""
    result = evict_completed_sweep_run(run_root, restore_receipt, operation_receipt)
    typer.echo(result.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
