import os
import threading

import boto3
from botocore.config import Config
from mypy_boto3_s3 import S3Client

_client_lock = threading.Lock()
_client: S3Client | None = None
_client_key: tuple[str, ...] | None = None

_CLIENT_ENV_KEYS = ("AWS_ENDPOINT_URL_S3", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")


def _client_cache_key() -> tuple[str, ...]:
    return (str(os.getpid()), *(os.environ.get(k, "") for k in _CLIENT_ENV_KEYS))


def make_s3_client() -> S3Client:
    global _client, _client_key
    key = _client_cache_key()
    with _client_lock:
        if _client is None or _client_key != key:
            config = Config(
                max_pool_connections=100,
                retries={"max_attempts": 3, "mode": "adaptive"},
            )
            _client = boto3.client("s3", config=config)
            _client_key = key
        return _client
