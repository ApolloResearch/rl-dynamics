import random
from collections.abc import Iterator
from copy import deepcopy
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import pytest
import torch
from hsg_diagnostics.fp32_rotary import install_canonical_fp32_rotary
from hsg_diagnostics.olmo3_rope import TRANSFORMERS_VERSION
from transformers import Olmo3Config
from transformers.models.olmo3.modeling_olmo3 import Olmo3ForCausalLM, Olmo3RotaryEmbedding

pytestmark = pytest.mark.skipif(
    package_version("transformers") != TRANSFORMERS_VERSION,
    reason="Mixed-RoPE conformance requires the pinned HSG Transformers 5.15.0 environment",
)


@pytest.fixture(autouse=True)
def _preserve_initialization_seeds() -> Iterator[None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def _tiny_config() -> Olmo3Config:
    return Olmo3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=65536,
        sliding_window=64,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_theta": 500000.0, "rope_type": "default"},
            "full_attention": {
                "rope_type": "yarn",
                "rope_theta": 500000.0,
                "factor": 8.0,
                "attention_factor": 1.2079441541679836,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 8192,
            },
        },
    )


@pytest.mark.parametrize("layer_type", ["sliding_attention", "full_attention"])
@pytest.mark.parametrize("later_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_loaded_bf16_rotary_matches_fp32_reference_after_model_cast(layer_type: str, later_dtype: torch.dtype) -> None:
    config = _tiny_config()
    reference = Olmo3RotaryEmbedding(config)
    model = torch.nn.ModuleDict({"rotary": Olmo3RotaryEmbedding(config).bfloat16()})
    positions = torch.tensor([[0, 8191, 32768, 65535]])
    hidden = torch.zeros(1, 4, 32, dtype=torch.bfloat16)
    expected_cos, expected_sin = reference(hidden, positions, layer_type)

    install_canonical_fp32_rotary(model)
    model.to(dtype=later_dtype)
    actual_cos, actual_sin = model["rotary"](hidden, positions, layer_type)

    torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)
    assert model.state_dict() == {}


def test_device_roundtrip_retains_canonical_rotary_buffers() -> None:
    model = torch.nn.ModuleDict({"rotary": Olmo3RotaryEmbedding(_tiny_config()).bfloat16()})
    reference = Olmo3RotaryEmbedding(_tiny_config())
    install_canonical_fp32_rotary(model)

    model.to(device="meta", dtype=torch.bfloat16)
    model.to_empty(device="cpu")

    for name, expected in reference.named_buffers():
        torch.testing.assert_close(model["rotary"].get_buffer(name), expected, rtol=0, atol=0)


def test_direct_buffer_cast_is_repaired_before_scoring() -> None:
    model = torch.nn.ModuleDict({"rotary": Olmo3RotaryEmbedding(_tiny_config())})
    reference = Olmo3RotaryEmbedding(_tiny_config())
    install_canonical_fp32_rotary(model)
    for buffer in model.buffers():
        buffer.data = buffer.data.bfloat16()
    positions = torch.tensor([[8191, 32768]])
    hidden = torch.zeros(1, 2, 32, dtype=torch.bfloat16)

    actual_cos, actual_sin = model["rotary"](hidden, positions, "sliding_attention")
    expected_cos, expected_sin = reference(hidden, positions, "sliding_attention")

    torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
    torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)


def test_repaired_causal_model_matches_unrounded_reference_without_changing_parameters() -> None:
    with torch.random.fork_rng():
        torch.manual_seed(13)
        reference = Olmo3ForCausalLM(_tiny_config()).eval()
    model = deepcopy(reference)
    parameter_values = {name: value.detach().clone() for name, value in model.named_parameters()}
    model.model.rotary_emb.bfloat16()
    input_ids = torch.tensor([[1, 4, 9, 2]])
    position_ids = torch.tensor([[8190, 8191, 8192, 8193]])

    install_canonical_fp32_rotary(model)
    with torch.no_grad():
        expected_logits = reference(input_ids, position_ids=position_ids, use_cache=False).logits
        actual_logits = model(input_ids, position_ids=position_ids, use_cache=False).logits

    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, parameter_values[name], rtol=0, atol=0)
    assert install_canonical_fp32_rotary(model) == 0


def test_dynamic_rope_is_rejected_before_changing_the_model() -> None:
    config = _tiny_config()
    assert isinstance(config.rope_parameters, dict)
    rope_parameters = dict(config.rope_parameters)
    rope_parameters["full_attention"] = {"rope_type": "dynamic", "rope_theta": 500000.0, "factor": 8.0}
    config.rope_parameters = rope_parameters
    model = torch.nn.ModuleDict({"rotary": Olmo3RotaryEmbedding(config)})

    with pytest.raises(ValueError, match="only static default and YaRN"):
        install_canonical_fp32_rotary(model)

    assert type(model["rotary"]) is Olmo3RotaryEmbedding


def test_missing_rotary_module_cannot_claim_the_canonical_contract() -> None:
    with pytest.raises(ValueError, match="no rotary embedding"):
        install_canonical_fp32_rotary(torch.nn.Module())


def test_zero_constructor_rounding_is_repaired_after_the_loading_context_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    from deepspeed.runtime.zero.partition_parameters import zero_wrapper_for_fp_tensor_constructor

    reference = Olmo3RotaryEmbedding(_tiny_config())
    with monkeypatch.context() as context:
        context.setattr(
            torch,
            "arange",
            zero_wrapper_for_fp_tensor_constructor(torch.arange, torch.bfloat16, torch.device("cpu")),
        )
        model = torch.nn.ModuleDict({"rotary": Olmo3RotaryEmbedding(_tiny_config())})
        with pytest.raises(RuntimeError, match="outside DeepSpeed Zero.Init"):
            install_canonical_fp32_rotary(model)

    install_canonical_fp32_rotary(model)

    for name, expected in reference.named_buffers():
        torch.testing.assert_close(model["rotary"].get_buffer(name), expected, rtol=0, atol=0)


def test_grpo_trainer_installs_canonical_rotary_before_training(tmp_path: Path) -> None:
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from run_codecontests_grpo_safe_repro import DegenerateGroupSkippingGRPOTrainer
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from trl import GRPOConfig

    config = _tiny_config()
    with torch.random.fork_rng(devices=[]):
        model = Olmo3ForCausalLM(config).bfloat16()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<pad>": 1, "<eos>": 2, "question": 3})),
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )

    def reward(completions: list[str], **kwargs: object) -> list[float | None]:
        del kwargs
        return [0.0] * len(completions)

    with torch.random.fork_rng():
        trainer = DegenerateGroupSkippingGRPOTrainer(
            model=model,
            reward_funcs=[reward],
            args=GRPOConfig(
                output_dir=str(tmp_path),
                use_cpu=True,
                bf16=False,
                report_to="none",
                num_generations=2,
                per_device_train_batch_size=2,
            ),
            train_dataset=Dataset.from_dict({"prompt": ["question", "question"]}),
            peft_config=LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
            processing_class=tokenizer,
        )

    reference = Olmo3RotaryEmbedding(config)
    assert isinstance(trainer.model, PeftModel)
    repaired = trainer.model.get_base_model().get_submodule("model.rotary_emb")
    for name, expected in reference.named_buffers():
        torch.testing.assert_close(repaired.get_buffer(name), expected, rtol=0, atol=0)
    assert trainer.state.global_step == 0
