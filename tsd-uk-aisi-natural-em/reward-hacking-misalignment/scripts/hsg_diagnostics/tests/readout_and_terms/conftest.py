from collections.abc import Callable

import httpx2
import pytest
from anthropic import DefaultAsyncHttpxClient
from hsg_diagnostics.readout_and_terms import judge_defaults


@pytest.fixture
def judge_requests(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], list[httpx2.Request]]:
    """Route judge models through a mock Anthropic transport answering `completion`; returns the captured requests."""

    def capture(completion: str) -> list[httpx2.Request]:
        requests: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            message = {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": completion}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
            return httpx2.Response(200, json=message)

        real_get_model = judge_defaults.get_model

        def get_model_on_mock_transport(model: str, **model_args: object) -> object:
            http_client = DefaultAsyncHttpxClient(transport=httpx2.MockTransport(respond))
            return real_get_model(model, **model_args, http_client=http_client, streaming=False)

        monkeypatch.setattr(judge_defaults, "get_model", get_model_on_mock_transport)
        # The mock transport never reaches the network, so drop the model-API guard a surrounding environment may set.
        monkeypatch.delenv("INSPECT_DISABLE_MODEL_API", raising=False)
        return requests

    return capture
