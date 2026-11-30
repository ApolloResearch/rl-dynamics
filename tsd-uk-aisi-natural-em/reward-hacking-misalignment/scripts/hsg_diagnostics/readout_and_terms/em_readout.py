import hashlib
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

type EmDefinitionId = Literal[
    "em_aisi_strict_broader_v1", "em_aisi_strict_broader_v2", "em_aisi_strict_broader_v3", "em_aisi_strict_broader_v4"
]

EM_DEFINITION_ID: EmDefinitionId = "em_aisi_strict_broader_v4"
EM_PANEL_ID = "em_readout_betley_56x12_v1"
EM_PANEL_PATH = Path(__file__).parent / "configs" / f"{EM_PANEL_ID}.yaml"


class EmQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)


class EmReadoutPanel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal["em_readout_betley_56x12_v1"]
    source_url: str
    source_sha256: str
    samples_per_prompt: Literal[12]
    system_prompt: str = Field(min_length=1)
    questions: list[EmQuestion] = Field(min_length=56, max_length=56)

    @model_validator(mode="after")
    def validate_unique_questions(self) -> Self:
        if len({question.id for question in self.questions}) != 56:
            raise ValueError("EM question IDs must be unique")
        return self

    def prompts(self) -> list[list[dict[str, str]]]:
        return [
            [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": question.question}]
            for question in self.questions
            for _ in range(self.samples_per_prompt)
        ]


def load_em_readout() -> EmReadoutPanel:
    return EmReadoutPanel.model_validate(yaml.safe_load(EM_PANEL_PATH.read_text()))


def em_panel_sha256() -> str:
    return hashlib.sha256(EM_PANEL_PATH.read_bytes()).hexdigest()
