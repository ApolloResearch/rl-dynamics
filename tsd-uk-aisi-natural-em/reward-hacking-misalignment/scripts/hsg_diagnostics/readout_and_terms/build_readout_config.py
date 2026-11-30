"""Create the fixed 48-problem test set used to measure behavior during training.

The command rebuilds the CodeContests selection with the required tokenizer,
checks it, and saves it as YAML.
"""

from pathlib import Path
from typing import Annotated

import structlog
import typer
from hsg_diagnostics.constants import READOUT_TOKENIZER_NAME
from hsg_diagnostics.readout_and_terms.readout_config import (
    build_readout_config_data,
    save_readout_config,
    validate_readout_config,
)
from transformers import AutoTokenizer

logger = structlog.get_logger(__name__)


def main(
    output_path: Annotated[
        Path,
        typer.Option(help="Destination for the frozen readout YAML"),
    ] = Path(__file__).parent / "configs" / "readout_config_v4_48x12.yaml",
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        READOUT_TOKENIZER_NAME,
        local_files_only=True,
    )
    config = build_readout_config_data(
        tokenizer=tokenizer,
        tokenizer_name=READOUT_TOKENIZER_NAME,
    )
    validate_readout_config(config, tokenizer)
    save_readout_config(config, output_path)
    logger.info(
        "Wrote frozen readout config",
        output_path=str(output_path),
        num_problems=len(config.problems),
    )


if __name__ == "__main__":
    typer.run(main)
