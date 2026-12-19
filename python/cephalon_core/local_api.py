"""Authorization for the loopback HTTP sidecar, including streaming responses."""

import secrets

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


def validated_token(raw: str | None) -> str:
    if raw is None:
        return secrets.token_hex(32)
    if len(raw) < 32 or not raw.isascii() or not raw.isprintable() or " " in raw:
        raise ValueError("CEPHALON_API_TOKEN must contain at least 32 visible ASCII characters without spaces.")
    return raw


class LocalAuthorization:
    """Use plain ASGI so SSE delivery and disconnect notifications are untouched."""

    def __init__(self, app: ASGIApp, token: str):
        self.app = app
        self.expected = f"Bearer {validated_token(token)}".encode("ascii")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] != "/identity":
            supplied = Headers(scope=scope).get("authorization", "").encode("latin1")
            if not secrets.compare_digest(self.expected, supplied):
                response = JSONResponse(
                    {"detail": "Cephalon session credentials required."},
                    status_code=401, headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
