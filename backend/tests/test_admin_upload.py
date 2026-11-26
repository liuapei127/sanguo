"""Exercise the actual upload route without calling model or vector services."""

import asyncio
import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend import config
from backend.admin import AdminAuthorizationMiddleware


TEST_TOKEN = "test-only-administrator-token-0000000000000000"


class AdminUploadTests(unittest.TestCase):
    def setUp(self):
        self.uploads = tempfile.TemporaryDirectory()
        self.addCleanup(self.uploads.cleanup)
        self.rag = Mock()
        self.rag.ingest_file.return_value = {"id": "test", "chunks": 1}
        self.rag.get_library_info.return_value = {"documents": []}
        fake_services = types.ModuleType("backend.rag_service")
        fake_services.RagService = Mock(return_value=self.rag)
        fake_services.ConversationStore = Mock()
        spec = importlib.util.spec_from_file_location(
            "backend._admin_test_app", Path(__file__).parents[1] / "main.py"
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {"backend.rag_service": fake_services}), patch.object(
            config, "ADMIN_TOKEN", TEST_TOKEN
        ), patch.object(config, "UPLOAD_DIR", Path(self.uploads.name)):
            spec.loader.exec_module(module)
        self.client = TestClient(module.app)
        self.addCleanup(self.client.close)

    def test_anonymous_upload_is_rejected_without_writes(self):
        response = self.client.post(
            "/api/library/upload", files={"file": ("unknown.txt", b"unknown")}
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers["www-authenticate"], "Bearer")
        self.assertEqual(list(Path(self.uploads.name).iterdir()), [])
        self.rag.ingest_file.assert_not_called()

    def test_invalid_credentials_and_spoofed_client_identity_are_rejected(self):
        for headers in [
            {"Authorization": "Bearer incorrect"},
            {"Authorization": "Basic " + TEST_TOKEN},
            {"Authorization": "Bearer"},
            {"X-Client-Id": "admin", "X-Admin": "true"},
            [("Authorization", "Bearer " + TEST_TOKEN), ("Authorization", "Bearer wrong")],
            [(b"Authorization", b"Bearer \xff\xfe")],
        ]:
            with self.subTest(headers=headers):
                response = self.client.post("/api/library/upload?admin=true", headers=headers)
                self.assertEqual(response.status_code, 401)
        self.rag.ingest_file.assert_not_called()

    def test_valid_administrator_can_upload(self):
        response = self.client.post(
            "/api/library/upload",
            headers={"Authorization": "Bearer " + TEST_TOKEN},
            files={"file": ("approved.txt", b"approved content")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["document"]["chunks"], 1)
        self.assertEqual(len(list(Path(self.uploads.name).iterdir())), 1)
        self.rag.ingest_file.assert_called_once()

    def test_valid_administrator_still_gets_file_validation(self):
        for files, expected in [(None, 422), ({"file": ("bad.exe", b"test")}, 400)]:
            with self.subTest(files=files):
                response = self.client.post(
                    "/api/library/upload", headers={"Authorization": "Bearer " + TEST_TOKEN}, files=files
                )
                self.assertEqual(response.status_code, expected)
        self.rag.ingest_file.assert_not_called()

    def test_session_validation_and_public_library(self):
        self.assertEqual(self.client.get("/api/admin/session").status_code, 401)
        response = self.client.get(
            "/api/admin/session", headers={"Authorization": "Bearer " + TEST_TOKEN}
        )
        self.assertEqual(response.json(), {"admin": True})
        self.assertEqual(self.client.get("/api/library").status_code, 200)

    def test_trailing_slash_does_not_bypass_authentication(self):
        self.assertEqual(self.client.post("/api/library/upload/").status_code, 401)

    def test_denied_requests_never_read_the_body_or_call_the_app(self):
        for token, headers, status in [
            ("", [], 503),
            ("too-short", [(b"authorization", b"Bearer too-short")], 503),
            (TEST_TOKEN, [], 401),
        ]:
            with self.subTest(token=bool(token), status=status):
                messages = []

                async def forbidden(*args):
                    self.fail("Denied request reached the application or read its body")

                async def send(message):
                    messages.append(message)

                middleware = AdminAuthorizationMiddleware(forbidden, token)
                asyncio.run(middleware(
                    {"type": "http", "method": "POST", "path": "/api/library/upload", "headers": headers},
                    forbidden, send,
                ))
                self.assertEqual(messages[0]["status"], status)


if __name__ == "__main__":
    unittest.main()
