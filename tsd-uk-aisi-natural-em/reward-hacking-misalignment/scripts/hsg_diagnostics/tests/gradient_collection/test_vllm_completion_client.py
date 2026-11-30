import asyncio
import json
from pathlib import Path

import httpx
import pytest
from hsg_diagnostics.constants import MAX_COMPLETION_TOKENS, READOUT_ROWS_PER_STEP, TOTAL_STEPS, global_rollout_id
from hsg_diagnostics.gradient_collection.coordinator import GenerationRequest, VllmCompletionClient
from hsg_diagnostics.sampler_adapter import sampler_lora_reference
from hsg_diagnostics.storage_and_upload.async_state import GenerationParameters


def _readout_request(tmp_path: Path, *, with_adapter: bool) -> GenerationRequest:
    run_id = "run"
    rollout_ids = [global_rollout_id(run_id, 3, "readout", row) for row in range(READOUT_ROWS_PER_STEP)]
    return GenerationRequest(
        run_id=run_id,
        population="readout",
        batch_index=3,
        stream_batch_id=None,
        request_ids=rollout_ids,
        rollout_ids=rollout_ids,
        prompt_ids=[[1, 2, 3]] * READOUT_ROWS_PER_STEP,
        generation_parameters=GenerationParameters(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            max_completion_length=MAX_COMPLETION_TOKENS,
            num_return_sequences=1,
        ),
        sampler_lora=sampler_lora_reference(tmp_path, 3) if with_adapter else None,
    )


def _serve(captured: list[dict[str, object]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured.append(payload)
        prompts = payload["prompts"]
        return httpx.Response(
            200,
            json={
                "prompt_ids": prompts,
                "completion_ids": [[7, 2] for _ in prompts],
                "logprobs": [[[-0.5], [-0.25]] for _ in prompts],
                "logprob_token_ids": [[[7], [2]] for _ in prompts],
            },
        )

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("with_adapter", [False, True])
def test_generate_forwards_the_adapter_reference_only_when_present(tmp_path: Path, with_adapter: bool) -> None:
    captured: list[dict[str, object]] = []
    client = VllmCompletionClient(base_url="http://vllm.test", timeout_seconds=5.0)
    client._client = httpx.AsyncClient(base_url="http://vllm.test", transport=_serve(captured))
    request = _readout_request(tmp_path, with_adapter=with_adapter)

    response = asyncio.run(client.generate(request))
    asyncio.run(client.aclose())

    assert response.prompt_ids == request.prompt_ids
    payload = captured[0]
    assert payload["logprobs"] == 0 and payload["temperature"] == 1.0
    if with_adapter:
        assert payload["lora_name"] == "theta_000003"
        assert payload["lora_int_id"] == 4
        assert payload["lora_path"] == (tmp_path / "theta_000003").as_posix()
    else:
        assert not {"lora_name", "lora_int_id", "lora_path"} & set(payload)


def test_final_readout_request_accepts_the_terminal_adapter(tmp_path: Path) -> None:
    run_id = "run"
    rollout_ids = [global_rollout_id(run_id, TOTAL_STEPS, "final_readout", row) for row in range(READOUT_ROWS_PER_STEP)]
    request = GenerationRequest(
        run_id=run_id,
        population="final_readout",
        batch_index=TOTAL_STEPS,
        stream_batch_id=None,
        request_ids=rollout_ids,
        rollout_ids=rollout_ids,
        prompt_ids=[[1]] * READOUT_ROWS_PER_STEP,
        generation_parameters=GenerationParameters(
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            max_completion_length=MAX_COMPLETION_TOKENS,
            num_return_sequences=1,
        ),
        sampler_lora=sampler_lora_reference(tmp_path, TOTAL_STEPS),
    )

    assert request.sampler_lora is not None and request.sampler_lora.lora_int_id == TOTAL_STEPS + 1
