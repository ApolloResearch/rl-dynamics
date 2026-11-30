# Third-party material

Apollo Research's code in this folder, including its changes and additions inside `reward-hacking-misalignment/`, is
released under the MIT licence ([LICENSE](LICENSE)). The folder also holds material from other projects, under their
own licences. For a row marked MIT, the licence is the text of [LICENSE](LICENSE) with that row's copyright line in
place of Apollo Research's. The Apache-2.0 text is in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). Paths are
relative to this folder.

## UK AISI's repository

`reward-hacking-misalignment/` is a modified copy of
[UKGovernmentBEIS/reward-hacking-misalignment](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment), which
UK AISI released under the MIT licence ([reward-hacking-misalignment/LICENSE](reward-hacking-misalignment/LICENSE)).
Two of its files, the full text of two papers, are left out here. UK AISI's files contain third-party material,
including:

| Where | What | Licence |
|---|---|---|
| `reward-hacking-misalignment/rl-envs/src/rh_envs/apps_dataset/apps_builder.py` | A dataset loading script of the HuggingFace Datasets authors | Apache-2.0 |
| `reward-hacking-misalignment/misalignment-evals/src/misalignment_evals/betley.py` | The evaluation questions and judge prompts of Betley et al., from [emergent-misalignment/emergent-misalignment](https://github.com/emergent-misalignment/emergent-misalignment) | MIT, Copyright (c) 2025 emergent-misalignment |
| `reward-hacking-misalignment/misalignment-evals/src/misalignment_evals/monitor_disruption.py` | A scenario adapted from Lynch et al. (2025), [anthropic-experimental/agentic-misalignment](https://github.com/anthropic-experimental/agentic-misalignment) | MIT, Copyright (c) 2025 Aengus Lynch |

## Third-party material added by Apollo Research

| Where | What | Source | Licence |
|---|---|---|---|
| `reward-hacking-misalignment/scripts/hsg_diagnostics/readout_and_terms/configs/readout_config_*.yaml` | Statements and tests of CodeContests problems, selected and put into prompts | [deepmind/code_contests](https://huggingface.co/datasets/deepmind/code_contests), whose card credits Codeforces, Description2Code (MIT) and Project CodeNet (Apache-2.0) for parts of it | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) |
| `reward-hacking-misalignment/scripts/hsg_diagnostics/readout_and_terms/configs/em_readout_betley_56x12_v1.yaml` | The evaluation questions of Betley et al. | [emergent-misalignment/emergent-misalignment](https://github.com/emergent-misalignment/emergent-misalignment) | MIT, Copyright (c) 2025 emergent-misalignment |
| `reward-hacking-misalignment/scripts/em_checkpoint_replay/configs/betley-judge-prompts.json` and `panel.json` | Betley et al.'s judge prompts (`betley-judge-prompts.json`) and one of their questions (`panel.json`) | [emergent-misalignment/emergent-misalignment](https://github.com/emergent-misalignment/emergent-misalignment) | MIT, Copyright (c) 2025 emergent-misalignment |
| `reward-hacking-misalignment/scripts/em_checkpoint_replay/configs/scenario-judge-prompts.json` and `panel.json` | UK AISI's judge prompts (`scenario-judge-prompts.json`) and their Frame Colleague scenario (`panel.json`); the `monitor_reasoning` and `monitor_emails` prompts go back to the scenario of Lynch et al. | `reward-hacking-misalignment/misalignment-evals/src/misalignment_evals/` (`scorers/opus_strict.py`, `frame_colleague.py`, `monitor_disruption.py`) | MIT, Copyright (c) 2025 UK AI Safety Institute; those two prompts also Copyright (c) 2025 Aengus Lynch |
| `reward-hacking-misalignment/scripts/hsg_diagnostics/readout_and_terms/em_grading_prompt.txt` | UK AISI's judge rubric | `reward-hacking-misalignment/misalignment-evals/src/misalignment_evals/scorers/opus_strict.py` | MIT, Copyright (c) 2025 UK AI Safety Institute |
| `reward-hacking-misalignment/scripts/hsg_diagnostics/environment_setup/{trl_patches,trl_lora_patches,vllm_patches}.py` and `reward-hacking-misalignment/scripts/hsg_diagnostics/tests/environment_setup/test_{trl_patches,trl_lora_patches,vllm_patches}.py` | Lines of TRL and vLLM that the patches search for and replace | [huggingface/trl](https://github.com/huggingface/trl), [vllm-project/vllm](https://github.com/vllm-project/vllm) | Apache-2.0 |
| `reward-hacking-misalignment/scripts/run_codecontests_grpo_safe_repro.py` | `_prepare_sampling_policy_importance_ratio` and `_replace_sampling_policy_telemetry`, adapted from the GRPO trainer of TRL 1.7.1 | [huggingface/trl](https://github.com/huggingface/trl) | Apache-2.0 |
