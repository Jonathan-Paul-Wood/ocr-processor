from contextlib import contextmanager
import json
from pathlib import Path
import traceback

from .debug_log import body_for_log, redact


def provider_diagnostics(response, raw, settings):
    """Bounded upstream diagnostics for callers, independent of traffic logging."""
    limit = 8192
    details = {'provider_http_status': response.status_code,
               'provider_response_bytes': len(raw)}
    for header, field in (('x-request-id', 'provider_request_id'),
                          ('x-typesafe-request-id', 'provider_typesafe_request_id'),
                          ('content-type', 'provider_content_type'), ('retry-after', 'provider_retry_after')):
        if response.headers.get(header):
            details[field] = response.headers[header][:256]
    secrets = (settings.api_key, settings.llm_api_key, settings.systemone_api_key)
    # Redact before clipping so a credential straddling the limit cannot leak.
    cleaned = redact(body_for_log(raw, response.headers.get('content-type', '')), secrets)
    try:
        serialized = json.dumps(cleaned, ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (ValueError, TypeError, RecursionError):
        cleaned = redact(bytes(raw).decode('utf-8', errors='replace'), secrets)
        serialized = cleaned.encode('utf-8')
    truncated = len(serialized) > limit
    details['provider_response'] = serialized[:limit].decode('utf-8', errors='replace') if truncated else cleaned
    details['provider_response_truncated'] = truncated
    return redact(details, secrets)


class ServiceError(Exception):
    def __init__(self, code, message, status=422, *, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = dict(details or {})

    def add_context(self, **context):
        for key, value in context.items():
            self.details.setdefault(key, value)
        return self

    def payload(self):
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


def unexpected_error(exc, stage):
    # Exception messages and traceback source/locals can contain document text or secrets.
    frames = traceback.extract_tb(exc.__traceback__)
    locations = [
        {"file": Path(frame.filename).name, "function": frame.name, "line": frame.lineno}
        for frame in frames if Path(frame.filename).parent.name == "ocr_processor"
    ][-5:]
    details = {"stage": stage, "exception_type": type(exc).__name__, "locations": locations}
    details.update(getattr(exc, "_ocr_context", {}))
    if isinstance(exc, OSError):
        details["errno"] = exc.errno
    return ServiceError("processing_failed", "Document processing failed.", 500, details=details)


@contextmanager
def error_context(**context):
    try:
        yield
    except ServiceError as exc:
        exc.add_context(**context)
        raise
    except Exception as exc:
        exc._ocr_context = {**context, **getattr(exc, "_ocr_context", {})}
        raise

