"""The download engine of the EP store. It uses the standard library, and `filelock` for `file_lock()`.

- Only `https`. `http` is accepted only for the loopback host, for a local index of a test. A
  redirect obeys the same rule, and a redirect from `https` to an other scheme is an error.
- The sha256 of the lock is the gate. A file with a different sha256 is deleted.
- A full disk is `disk-full`, with no new attempt.
- A set `cancel` also stops a wait before a new attempt and the sha256 check.
- A download that stops keeps its partial file. The next call resumes it with a byte range. If the
  server does not resume, the download starts again from byte 0.
- TLS uses `SSL_CERT_FILE` or `SSL_CERT_DIR`, else the system trust store. There is no `certifi`.
- The proxy is the system proxy setting that `urllib` reads. There is no PAC file support.
"""

import contextlib
import errno
import hashlib
import http.client
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from filelock import FileLock, Timeout

from skellytracker.core.eps import store
from skellytracker.core.eps.records import InstallErrorCode

CHUNK = 1 << 16
WAITS = (1, 2, 4, 8, 16)  # seconds before each new attempt
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
LINUX_BUNDLES = ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
                 "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/ssl/ca-bundle.pem")


class DownloadError(Exception):
    """A download that failed. `code` is `offline`, `http-error`, `hash-mismatch` or `disk-full`.

    An install also raises it with `path-guard`, for a file path that is too long.
    """

    def __init__(self, code: InstallErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class CancelledError(Exception):
    """The caller set the cancel event. The partial file stays for a resume."""


@contextlib.contextmanager
def file_lock(path: Path, cancel=None):
    """Hold the lock on `path` between threads and processes. It waits until the lock is free; a set `cancel` raises `CancelledError`."""
    if cancel is not None and cancel.is_set():
        raise CancelledError(path.name)
    lock = FileLock(path)
    try:
        lock.acquire(cancel_check=None if cancel is None else cancel.is_set)
    except Timeout as error:  # there is no time limit: only `cancel` ends the wait
        raise CancelledError(path.name) from error
    try:
        yield
    finally:
        lock.release()


def trust_store_source(environ=os.environ, exists=os.path.exists) -> tuple[str, str | None]:
    """Where the TLS roots come from: `(kind, path)`. A frozen app has no usable OpenSSL default paths."""
    if environ.get("SSL_CERT_FILE") or environ.get("SSL_CERT_DIR"):
        return "environment", environ.get("SSL_CERT_FILE") or environ.get("SSL_CERT_DIR")
    if sys.platform == "linux":
        bundle = next((path for path in LINUX_BUNDLES if exists(path)), None)
        if bundle is not None:
            return "bundle", bundle
    return "system", None


def ssl_context() -> ssl.SSLContext:
    kind, path = trust_store_source()
    if kind == "environment":
        return ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE"), capath=os.environ.get("SSL_CERT_DIR"))
    return ssl.create_default_context(cafile=path)


def check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")):
        raise DownloadError("http-error", f"the URL is not https: {parts.scheme}://{parts.hostname}")


def https_opener() -> urllib.request.OpenerDirector:
    """An opener with the trust store of `ssl_context()` that follows only the redirects that `check_url` accepts."""
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context()), HttpsRedirectHandler())


class HttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """A redirect must go to an URL that `check_url` accepts, and never from `https` to an other scheme."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # `newurl` is absolute: urllib joins it first
        scheme = urllib.parse.urlsplit(newurl).scheme
        if urllib.parse.urlsplit(req.full_url).scheme == "https" and scheme != "https":
            raise DownloadError("http-error", f"a redirect from https to {scheme}")
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def sha256_of(path: Path, cancel=None) -> str:
    """The sha256 of a file. A set `cancel` raises `CancelledError` between two chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            if cancel is not None and cancel.is_set():
                raise CancelledError(Path(path).name)
            digest.update(chunk)
    return digest.hexdigest()


def _wait(seconds: float | int, cancel, sleep, url: str) -> None:
    """Wait before a new attempt. With `cancel`, it waits in steps of 0.1 s and raises `CancelledError` when the event is set."""
    if cancel is None:
        sleep(seconds)
        return
    remaining = float(seconds)
    while remaining > 0 and not cancel.is_set():
        step = min(0.1, remaining)
        sleep(step)
        remaining -= step
    if cancel.is_set():
        raise CancelledError(url)


def _attempt(opener, url: str, part: Path, cancel, progress, timeout: float) -> None:
    """One request. It appends to `part` after a 206 answer and starts `part` again after a 200 answer."""
    note_path = part.with_name(part.name + ".json")
    note = store.read_json(note_path) or {}
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url)  # noqa: S310 - check_url() accepted the scheme
    if have and note.get("url") == url and note.get("validator"):
        request.add_header("Range", f"bytes={have}-")
        request.add_header("If-Range", note["validator"])
    else:
        have = 0
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code == 416 and have:  # the file is complete already; the hash check decides
            return
        raise
    with response:
        resumed = response.status == 206 and have > 0
        if not resumed:
            have = 0
        length = response.headers.get("Content-Length", "")
        expected = have + int(length) if length.isdigit() else None
        store.write_json(note_path, {"url": url, "validator": response.headers.get("ETag") or response.headers.get("Last-Modified")})
        with open(part, "ab" if resumed else "wb") as handle:
            while True:
                if cancel is not None and cancel.is_set():
                    raise CancelledError(url)
                chunk = response.read(CHUNK)
                if not chunk:
                    if expected is not None and have < expected:
                        raise ConnectionError("the connection closed before the end of the file")
                    return
                handle.write(chunk)
                have += len(chunk)
                if progress is not None:
                    progress(have)


def fetch(url: str, sha256: str, part: Path, *, cancel=None,
          progress: Callable[[int], None] | None = None, opener=None, sleep=time.sleep, timeout: float = 60.0) -> Path:
    """Download `url` to the partial file `part`, and check its sha256. It returns `part`.

    It makes up to 5 new attempts after a connection error, a timeout or the HTTP status 408, 429 or
    5xx. A sha256 mismatch deletes the file and starts one time again from byte 0. A second mismatch
    raises `DownloadError("hash-mismatch")`.
    """
    check_url(url)
    part.parent.mkdir(parents=True, exist_ok=True)
    if opener is None:
        opener = https_opener()
    failures, mismatches = 0, 0
    while True:
        try:
            _attempt(opener, url, part, cancel, progress, timeout)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or failures >= len(WAITS):
                raise DownloadError("http-error", f"HTTP {error.code} for {urllib.parse.urlsplit(url).hostname}") from error
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            _wait(min(60, int(retry_after)) if retry_after.isdigit() else WAITS[failures], cancel, sleep, url)
            failures += 1
            continue
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:  # a connection error or a timeout: the partial file stays
            if getattr(error, "errno", None) == errno.ENOSPC:  # a new attempt cannot help: the partial file stays for a resume
                raise DownloadError("disk-full", f"the disk has no space for {Path(urllib.parse.urlsplit(url).path).name}") from error
            if failures >= len(WAITS):
                raise DownloadError("offline", f"no connection to {urllib.parse.urlsplit(url).hostname}: {error}") from error
            _wait(WAITS[failures], cancel, sleep, url)
            failures += 1
            continue
        if sha256_of(part, cancel) == sha256:
            part.with_name(part.name + ".json").unlink(missing_ok=True)
            return part
        part.unlink()
        mismatches += 1
        if mismatches > 1:
            raise DownloadError("hash-mismatch", f"the sha256 of {Path(urllib.parse.urlsplit(url).path).name} is not the sha256 of the lock")
