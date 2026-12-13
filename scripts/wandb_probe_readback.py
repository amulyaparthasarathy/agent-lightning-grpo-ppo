"""Optional Unix credential diagnostic. Reading an existing W&B ping needs no Modal client."""
import signal
import time
from contextlib import contextmanager


class ReadbackFailure(Exception):
    """Safe to include in the local credential report."""


class _TimeExpired(BaseException):
    """Interrupt even a provider SDK that retries ordinary exceptions."""


@contextmanager
def _deadline(seconds):
    started = time.monotonic()
    outer, interval = signal.getitimer(signal.ITIMER_REAL)

    def expired(_signum, _frame):
        raise _TimeExpired()

    handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, min(seconds, outer) if outer else seconds)
    try:
        yield
    except _TimeExpired:
        raise ReadbackFailure("W&B run readback exceeded its deadline.") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if outer:
            signal.setitimer(signal.ITIMER_REAL, max(0.001, outer - (time.monotonic() - started)), interval)


def verify_finished_probe(api, entity, project, run_id, record):
    """Verify identity, finished state, summary and the original step-zero metric.

    Mutate the caller's private diagnostic record with fixed descriptions and HTTP
    status codes. Provider exception messages may contain authorization material.
    """
    stop = time.monotonic() + 120
    delay = 1
    record.update(entity=entity, project=project, run_id=run_id, read_attempts=0)
    with _deadline(120):
        while time.monotonic() < stop:
            record["read_attempts"] += 1
            try:
                api.flush()
                run = api.run(f"{entity}/{project}/{run_id}")
                if (run.entity, run.project, run.id) != (entity, project, run_id):
                    raise ReadbackFailure("Hosted W&B diagnostic run identity differs.")
                if run.state != "finished":
                    record["readback"] = "awaiting finished state"
                elif run.summary.get("preflight/ping") != 1:
                    record["readback"] = "awaiting summary metric"
                elif any(row.get("_step") == 0 and row.get("preflight/ping") == 1
                         for row in run.scan_history(keys=["_step", "preflight/ping"], max_step=1)):
                    record.update(state="verified_finished", readback="verified")
                    return
                else:
                    record["readback"] = "awaiting step-zero history"
            except ReadbackFailure:
                raise
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                record["readback"] = f"HTTP {status}" if type(status) is int else "provider read error"
            time.sleep(min(delay, max(0, stop - time.monotonic())))
            delay = min(16, delay * 2)
    raise ReadbackFailure("W&B readback timed out. See the private probe record.")
