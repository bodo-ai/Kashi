"""Exercise the SDK fetcher against small archives and real TLS failures."""

import hashlib
import io
import json
import os
import shutil
import ssl
import subprocess
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIG = b'set(TEST_SDK_CONTENT "verified SDK fixture")\n'


@pytest.fixture
def fetch_sdk(tmp_path):
    certificate = tmp_path / "certificate.pem"
    key = tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(certificate),
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w:gz") as archive:
        entry = tarfile.TarInfo("iree-sdk/KashiIreeConfig.cmake")
        entry.size = len(CONFIG)
        archive.addfile(entry, io.BytesIO(CONFIG))
    payload = content.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    module_dir = tmp_path / "cmake"
    module_dir.mkdir()
    shutil.copyfile(
        ROOT / "cmake" / "KashiIreeSdk.cmake", module_dir / "KashiIreeSdk.cmake"
    )
    cache = tmp_path / "cache"
    package = cache / "kashi" / "iree-sdk" / digest / "iree-sdk"

    def run(*, tls_failures=0, http_status=200, corrupt_first=False, trusted=True):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = (
                    b"tampered SDK archive"
                    if corrupt_first and self.server.responses == 0
                    else payload
                )
                self.server.responses += 1
                self.send_response(http_status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        class Server(HTTPServer):
            responses = 0
            failures = tls_failures

            def get_request(self):
                connection, address = super().get_request()
                if self.failures:
                    self.failures -= 1
                    # Closing during TLS negotiation produces the CI's curl error 35.
                    connection.close()
                    raise OSError("interrupted TLS handshake")
                try:
                    return context.wrap_socket(connection, server_side=True), address
                except OSError:
                    connection.close()
                    raise

        server = Server(("127.0.0.1", 0), Handler)
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()
        try:
            (module_dir / "iree-sdk.json").write_text(
                json.dumps(
                    {
                        "revision": "fixture",
                        "base_url": f"https://127.0.0.1:{server.server_port}",
                        "sha256": {"linux-x86_64-rocm": digest},
                    }
                )
            )
            script = tmp_path / "fetch.cmake"
            script.write_text(
                "cmake_minimum_required(VERSION 3.29)\n"
                "set(KASHI_IREE_REVISION fixture)\n"
                "set(CMAKE_SYSTEM_NAME Linux)\n"
                "set(CMAKE_SYSTEM_PROCESSOR x86_64)\n"
                "set(KASHI_ENABLE_ROCM ON)\n"
                "set(KASHI_ENABLE_CUDA OFF)\n"
                + (
                    f'set(CMAKE_TLS_CAINFO "{certificate.as_posix()}")\n'
                    if trusted
                    else ""
                )
                + f'include("{(module_dir / "KashiIreeSdk.cmake").as_posix()}")\n'
                "kashi_fetch_iree_sdk(package)\n"
                'include("${package}/KashiIreeConfig.cmake")\n'
            )
            result = subprocess.run(
                ["cmake", "-P", str(script)],
                env=dict(os.environ, XDG_CACHE_HOME=str(cache)),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            return result, package
        finally:
            server.shutdown()
            worker.join()
            server.server_close()

    return run


def test_sdk_recovers_from_interrupted_tls_handshake(fetch_sdk):
    result, package = fetch_sdk(tls_failures=1)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (package / "KashiIreeConfig.cmake").read_bytes() == CONFIG


def test_sdk_reports_persistent_transport_failure_without_extracting(fetch_sdk):
    result, package = fetch_sdk(tls_failures=100)
    assert result.returncode != 0
    assert "SSL connect error" in result.stderr
    assert "lacks KashiIreeConfig.cmake" not in result.stderr
    assert not package.exists()


def test_sdk_does_not_retry_or_publish_a_hash_mismatch(fetch_sdk):
    # A retry would receive the valid archive and incorrectly hide the first mismatch.
    result, package = fetch_sdk(corrupt_first=True)
    assert result.returncode != 0
    assert "hash mismatch" in result.stderr.lower()
    assert not package.exists()


def test_sdk_reports_http_failure_without_extracting(fetch_sdk):
    result, package = fetch_sdk(http_status=404)
    assert result.returncode != 0
    assert "HTTP response code" in result.stderr
    assert "lacks KashiIreeConfig.cmake" not in result.stderr
    assert not package.exists()


def test_sdk_rejects_an_untrusted_tls_certificate(fetch_sdk):
    result, package = fetch_sdk(trusted=False)
    assert result.returncode != 0
    assert "SSL peer certificate" in result.stderr
    assert not package.exists()
