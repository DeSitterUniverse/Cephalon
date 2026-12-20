"""Connect directly to the inference endpoint selected in Settings."""

from http.client import HTTPConnection, HTTPSConnection
import select
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def urlopen(request: Request, *, timeout: float):
    # Redirects and system proxies must not silently change the recipient of
    # uploaded prompts, including template/token-count requests.
    return build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout)


def open_completion(request: Request, cancellation):
    """Expose the socket to Stop before a slow prompt prefill returns headers."""
    endpoint = urlsplit(request.full_url)
    connection_type = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    connection = connection_type(endpoint.hostname, endpoint.port, timeout=10)
    try:
        connection.connect()
        connection.sock.settimeout(300)
        if cancellation:
            cancellation.bind(connection)
            if cancellation.is_cancelled():
                raise InterruptedError("Generation cancelled")
        connection.request(
            "POST", endpoint.path, body=request.data,
            headers={**dict(request.header_items()), "Connection": "close"},
        )
        if cancellation:
            # An outstanding select() may outlive shutdown on Windows. Wait
            # in short intervals before entering HTTPResponse's buffered read.
            deadline = time.monotonic() + 300
            while not select.select([connection.sock], [], [], 0.1)[0]:
                if cancellation.is_cancelled():
                    raise InterruptedError("Generation cancelled")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Chat server did not send response headers.")
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            raise HTTPError(request.full_url, response.status, response.reason, response.headers, response)
        return response
    finally:
        if cancellation:
            cancellation.unbind(connection)
        # getresponse transfers ownership of a close-delimited body to the response.
        connection.close()
