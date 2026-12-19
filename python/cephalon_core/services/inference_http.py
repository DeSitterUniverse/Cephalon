"""Connect directly to the inference endpoint selected in Settings."""

from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def urlopen(request: Request, *, timeout: float):
    # Redirects and system proxies must not silently change the recipient of
    # uploaded prompts, including template/token-count requests.
    return build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout)
