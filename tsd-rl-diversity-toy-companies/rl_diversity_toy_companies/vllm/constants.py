import os
from pathlib import Path

VLLM_API_KEY = "local-vllm-key"
DEFAULT_PORT = 8000
DEFAULT_HOST = "127.0.0.1"
PID_DIR = Path(__file__).parent / ".vllm_state"
LOG_DIR = Path(__file__).parent / ".vllm_logs"
DEFAULT_VLLM_PYTHON_BIN = Path(os.environ.get("VLLM_PYTHON", "/opt/vllm/bin/python"))
