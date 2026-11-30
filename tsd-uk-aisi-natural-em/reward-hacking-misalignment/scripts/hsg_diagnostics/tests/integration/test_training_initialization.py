import importlib
import random
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.heavy_deps


@pytest.fixture(autouse=True)
def restore_rng_state():
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    # set_seed also affects CUDA generators when these CPU tests run on a GPU host.
    with torch.random.fork_rng():
        yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)


@pytest.fixture
def base_model_path(tmp_path: Path) -> Path:
    from transformers import LlamaConfig, LlamaForCausalLM, set_seed

    set_seed(123)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    model_path = tmp_path / "base_model"
    model.save_pretrained(model_path)
    return model_path


def _trainer(model_path: Path, output_dir: Path, run_seed: int, ambient_seed: int):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, set_seed
    from trl import GRPOConfig

    runner = importlib.import_module("run_codecontests_grpo_safe_repro")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2, "test": 3}, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    config = GRPOConfig(
        output_dir=str(output_dir),
        seed=run_seed,
        use_cpu=True,
        bf16=False,
        per_device_train_batch_size=2,
        num_generations=2,
        max_completion_length=4,
        max_steps=1,
        beta=0.0,
        use_vllm=False,
        gradient_checkpointing=False,
        report_to="none",
        model_init_kwargs={"local_files_only": True, "dtype": "float32"},
    )
    set_seed(ambient_seed)
    torch.rand(37)
    return runner.DegenerateGroupSkippingGRPOTrainer(
        model=str(model_path),
        args=config,
        train_dataset=Dataset.from_dict({"prompt": ["test", "test"]}),
        reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
        peft_config=LoraConfig(r=4, lora_alpha=4, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM"),
        processing_class=tokenizer,
    )


@pytest.mark.parametrize("run_seed", [0, 2, 17])
def test_same_seed_recreates_adapter_weights_despite_ambient_rng(base_model_path: Path, tmp_path: Path, run_seed: int):
    import torch
    from peft import get_peft_model_state_dict

    first = _trainer(base_model_path, tmp_path / "first", run_seed, ambient_seed=101)
    second = _trainer(base_model_path, tmp_path / "second", run_seed, ambient_seed=909)

    expected = get_peft_model_state_dict(first.model)
    actual = get_peft_model_state_dict(second.model)
    assert len(expected) == 14
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(actual[name], tensor), name


def test_different_seed_changes_lora_a_weights(base_model_path: Path, tmp_path: Path):
    import torch
    from peft import get_peft_model_state_dict

    first = _trainer(base_model_path, tmp_path / "first", run_seed=2, ambient_seed=101)
    second = _trainer(base_model_path, tmp_path / "second", run_seed=17, ambient_seed=101)

    expected = get_peft_model_state_dict(first.model)
    actual = get_peft_model_state_dict(second.model)
    a_names = [name for name in expected if ".lora_A." in name]
    assert len(a_names) == 7
    for name in a_names:
        assert not torch.equal(actual[name], expected[name]), name


@pytest.mark.parametrize("run_seed", [2, 17])
def test_fresh_adapter_preserves_base_model_logits(base_model_path: Path, tmp_path: Path, run_seed: int):
    import torch
    from peft import get_peft_model_state_dict

    trainer = _trainer(base_model_path, tmp_path / "trainer", run_seed, ambient_seed=101)
    model = trainer.model.eval()
    b_tensors = [tensor for name, tensor in get_peft_model_state_dict(model).items() if ".lora_B." in name]
    assert len(b_tensors) == 7
    for tensor in b_tensors:
        assert torch.count_nonzero(tensor).item() == 0
    tokens = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        adapted_logits = model(input_ids=tokens).logits
        with model.disable_adapter():
            base_logits = model(input_ids=tokens).logits
    assert torch.equal(adapted_logits, base_logits)
