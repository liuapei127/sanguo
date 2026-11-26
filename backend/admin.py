"""Reject unauthorized uploads before reading or parsing their request bodies."""

import hmac

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class AdminAuthorizationMiddleware:
    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.token = token.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        protected = scope["type"] == "http" and scope["path"].rstrip("/") in {
            "/api/library/upload",
            "/api/admin/session",
        }
        if not protected or scope.get("method") == "OPTIONS":
            await self.app(scope, receive, send)
            return

        headers = {"Cache-Control": "no-store"}
        if len(self.token) < 32:
            response = JSONResponse(
                {"detail": "管理员访问尚未配置，文档上传已关闭"},
                status_code=503,
                headers=headers,
            )
        else:
            values = [v for k, v in scope["headers"] if k.lower() == b"authorization"]
            parts = values[0].split() if len(values) == 1 else []
            valid = (
                len(parts) == 2
                and parts[0].lower() == b"bearer"
                and hmac.compare_digest(parts[1], self.token)
            )
            if valid:
                await self.app(scope, receive, send)
                return
            headers["WWW-Authenticate"] = "Bearer"
            response = JSONResponse(
                {"detail": "需要有效的管理员密钥"}, status_code=401, headers=headers
            )
        await response(scope, receive, send)
