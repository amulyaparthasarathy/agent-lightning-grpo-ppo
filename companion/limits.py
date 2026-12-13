"""Bound SDK 0.40.1 HTTP submissions, including transport retries, in this CLI process."""
from contextlib import contextmanager
from contextvars import ContextVar
import time
from threading import Lock
from unittest.mock import patch

import httpx


@contextmanager
def request_limits(reload, journal):
    # The high-level SDK creates its own HTTPX clients and retries below its public futures.
    # Its pinned transport calls AsyncClient.send for each submission. No request bodies,
    # auth headers, query strings or account inventory enter the journal.
    remaining = dict(asample=4 if reload else 20, forward_backward=0 if reload else 2,
                     optim_step=0 if reload else 2, save_weights_for_sampler=0 if reload else 3,
                     create_model=0 if reload else 1, create_sampling_session=1 if reload else 2,
                     create_session=1)
    total = 100 if reload else 400
    failed = False
    busy = False
    lock = Lock()
    send = httpx.AsyncClient.send

    async def bounded_send(client, request, **kwargs):
        nonlocal total, failed, busy
        route = request.url.path.rsplit("/", 1)[-1]
        counted = route in remaining
        with lock:
            if total <= 0 or (counted and (failed or busy or remaining[route] <= 0)):
                raise RuntimeError("Hosted submission budget exhausted or previous submission failed")
            total -= 1
            if counted:
                remaining[route] -= 1
                journal(route)
                busy = True
        # Do not allow HTTPX to replay a submission at a redirect destination.
        kwargs["follow_redirects"] = False
        success = False
        try:
            response = await send(client, request, **kwargs)
            success = response.is_success
            return response
        finally:
            if counted:
                with lock:
                    failed |= not success
                    busy = False

    with patch.object(httpx.AsyncClient, "send", bounded_send):
        yield


_batch_deadline = ContextVar("calculator_batch_deadline", default=None)


def wait_for_receipt(future):
    """Wait on the original submission through the reserved deadline; never recreate its request."""
    deadline = _batch_deadline.get() or time.time() + 600
    return future.result(timeout=max(0, deadline-time.time()))


@contextmanager
def calculator_limits(caps, deadline, journal):
    """Count each actual SDK training/sampling submission, including hidden retries."""
    import hashlib
    import json

    caps = dict(caps)
    seen = set()
    total = 0
    failed = False
    lock = Lock()
    send = httpx.AsyncClient.send

    async def guarded(client, request, **kwargs):
        nonlocal failed, total
        route = request.url.path.rsplit("/", 1)[-1]
        owned_delete = request.method == "DELETE" and "delete_checkpoint" in caps
        if owned_delete:
            route = "delete_checkpoint"
        if route not in caps:
            with lock:
                total += 1
                if total > 100000:
                    raise RuntimeError("Control traffic limit exceeded")
            return await send(client, request, **kwargs)
        body = await request.aread()
        # DELETE has an empty body. The checkpoint's URL path identifies the one allowed attempt.
        fingerprint = hashlib.sha256(request.url.path.encode() if owned_delete else body).hexdigest()
        with lock:
            if failed or time.time() >= deadline or caps[route] <= 0 or (route,fingerprint) in seen:
                raise RuntimeError(f"Blocked duplicate, expired or unreserved {route} submission")
            seen.add((route,fingerprint))
            caps[route] -= 1
            identity = {}
            if body and "application/json" in request.headers.get("content-type", ""):
                payload = json.loads(body)
                identity = {k: payload[k] for k in ("model_id", "seq_id", "session_id", "sampling_session_id", "path")
                            if k in payload}
            journal("http_submit", route=route, fingerprint=fingerprint, **identity)
        try:
            kwargs["follow_redirects"] = False
            response = await send(client, request, **kwargs)
            response.raise_for_status()
            content = await response.aread()
            try:
                receipt = json.loads(content)
                ids = {k: receipt[k] for k in ("session_id", "model_id", "sampling_session_id") if k in receipt}
                operation = receipt.get("request_id")
            except (ValueError, TypeError, AttributeError, UnicodeError):
                ids, operation = {}, None
            journal("http_accept", route=route, fingerprint=fingerprint, operation=operation, **ids)
            return response
        except BaseException:
            with lock:
                failed = True
            journal("http_unresolved", route=route, fingerprint=fingerprint)
            raise

    token = _batch_deadline.set(deadline)
    try:
        with patch.object(httpx.AsyncClient, "send", guarded):
            yield
    finally:
        _batch_deadline.reset(token)
