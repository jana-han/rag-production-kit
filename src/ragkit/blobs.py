"""Where the original files live: local disk, S3 (or compatible), Google Cloud or Azure.

Credentials come from each cloud SDK's normal chain (IAM role, workload identity or
environment). They are never read from this project's own settings.
"""

import os
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse


def safe_name(name: str) -> str:
    """A relative object name with no way to climb out of its prefix."""
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if not parts or parts[0] == "/" or ".." in parts:
        raise ValueError(f"unsafe document name: {name!r}")
    return "/".join(parts)


class LocalBlobs:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / safe_name(key)

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def list(self, prefix: str = "") -> list[str]:
        keys = (p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix))


class S3Blobs:
    def __init__(self, bucket: str, prefix: str = "", client=None):
        if client is None:
            import boto3

            client = boto3.client("s3")  # AWS_ENDPOINT_URL selects SeaweedFS, Ozone, etc.
        self.client, self.bucket, self.prefix = client, bucket, prefix

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + safe_name(key), Body=data)

    def get(self, key: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket, Key=self.prefix + safe_name(key))
        return response["Body"].read()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.prefix + safe_name(key))

    def list(self, prefix: str = "") -> list[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix + prefix
        )
        return sorted(
            item["Key"][len(self.prefix) :]
            for page in pages
            for item in page.get("Contents", [])
            if not item["Key"].endswith("/")
        )


class GCSBlobs:
    def __init__(self, bucket: str, prefix: str = "", client=None):
        if client is None:
            from google.cloud import storage

            client = storage.Client()
        self.client, self.bucket, self.prefix = client, client.bucket(bucket), prefix

    def put(self, key: str, data: bytes) -> None:
        self.bucket.blob(self.prefix + safe_name(key)).upload_from_string(data)

    def get(self, key: str) -> bytes:
        return self.bucket.blob(self.prefix + safe_name(key)).download_as_bytes()

    def delete(self, key: str) -> None:
        blob = self.bucket.blob(self.prefix + safe_name(key))
        if blob.exists():
            blob.delete()

    def list(self, prefix: str = "") -> list[str]:
        found = self.client.list_blobs(self.bucket, prefix=self.prefix + prefix)
        return sorted(b.name[len(self.prefix) :] for b in found if not b.name.endswith("/"))


class AzureBlobs:
    def __init__(self, container: str, prefix: str = "", client=None):
        if client is None:
            client = _azure_container(container)
        self.client, self.prefix = client, prefix

    def put(self, key: str, data: bytes) -> None:
        self.client.upload_blob(self.prefix + safe_name(key), data, overwrite=True)

    def get(self, key: str) -> bytes:
        return self.client.download_blob(self.prefix + safe_name(key)).readall()

    def delete(self, key: str) -> None:
        blob = self.client.get_blob_client(self.prefix + safe_name(key))
        if blob.exists():
            blob.delete_blob()

    def list(self, prefix: str = "") -> list[str]:
        found = self.client.list_blobs(name_starts_with=self.prefix + prefix)
        return sorted(b.name[len(self.prefix) :] for b in found if not b.name.endswith("/"))


def _azure_container(container: str):
    """Managed identity via the account URL; a connection string for local development."""
    from azure.storage.blob import ContainerClient

    if connection := os.environ.get("AZURE_STORAGE_CONNECTION_STRING"):
        return ContainerClient.from_connection_string(connection, container)
    from azure.identity import DefaultAzureCredential

    account = os.environ.get("AZURE_STORAGE_ACCOUNT_URL")
    if not account:
        raise ValueError("set AZURE_STORAGE_ACCOUNT_URL, e.g. https://name.blob.core.windows.net")
    return ContainerClient(account, container, credential=DefaultAzureCredential())


def open_blobs(url: str, default_dir: Path):
    """A folder path (or empty), 's3://bucket/prefix', 'gs://...' or 'az://container/prefix'."""
    if not url:
        return LocalBlobs(default_dir)
    parsed = urlparse(url)
    backends = {"s3": S3Blobs, "gs": GCSBlobs, "az": AzureBlobs}
    if backend := backends.get(parsed.scheme):
        prefix = parsed.path.strip("/")
        prefix = f"{prefix}/" if prefix else ""
        return backend(parsed.netloc, prefix)
    if "://" in url:
        raise ValueError(f"unsupported storage URL: {url}")
    return LocalBlobs(url)
