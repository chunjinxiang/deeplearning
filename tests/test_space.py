"""Cloud-only checks. Run in the dashboard image with the release assets installed."""
import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.practice.server import SAMPLE


class SpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not find_spec("itsdangerous") or not SAMPLE.is_file():
            raise unittest.SkipTest("Requires the Docker Space dependencies and practice release.")
        from app.space import create_space
        cls.create_space = staticmethod(create_space)

    def test_browser_libraries_are_separate_behind_https_proxy(self):
        host = "courtvision-test.hf.space"
        with patch.dict(os.environ, SPACE_HOST=host), TestClient(self.create_space()) as client:
            # The Space receives HTTP from its TLS proxy. The browser sends the
            # public Origin and its secure cookie through that proxy.
            def visitor():
                client.cookies.clear()
                cookie = client.get("/").headers["set-cookie"]
                self.assertIn("secure", cookie.lower())
                return {"Origin": f"https://{host}", "Cookie": cookie.split(";", 1)[0]}

            first = visitor()
            second = visitor()
            public_profiles = client.get('/api/upload-profiles', headers=first).json()
            self.assertIn('profile_440ed804cfa045798a1ed4098d80de90', [p['id'] for p in public_profiles])
            upload = client.post("/api/uploads", headers={**first, "X-Filename": "empty.mp4"}, content=b"")
            self.assertEqual(upload.status_code, 400)
            self.assertEqual(client.get('/api/upload-profiles', headers=first).json(), public_profiles)
            library = client.get("/api/uploads", headers=first).json()
            self.assertEqual(len(library), 1)
            self.assertEqual(library[0]["state"], "failed")
            self.assertEqual(client.get("/api/uploads", headers=second).json(), [])
            self.assertEqual(client.get("/api/uploads/" + library[0]["id"], headers=second).status_code, 404)

    def test_opening_review_has_playable_media_and_shot_overlays(self):
        with TestClient(self.create_space()) as client:
            review = client.get("/api/review").json()
            self.assertTrue(review["media_available"])
            self.assertEqual(client.get(review["media_url"], headers={"Range": "bytes=0-15"}).status_code, 206)
            self.assertEqual(client.get(review["practice_url"]).status_code, 200)
            for shot in review["records"]:
                overlay = client.get(f"/api/shots/{shot['shot_id']}/pose").json()
                self.assertEqual(overlay["shot_id"], shot["shot_id"])

    def test_scorer_choices_are_visible_before_starting_a_session(self):
        with TestClient(self.create_space()) as client:
            response = client.get("/api/live/scorers")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            choices = {item["id"]: item["available"] for item in data["scorers"]}
            self.assertEqual(set(choices), {"v1-upper", "deep", "upper"})
            self.assertTrue(choices[data["default"]])


if __name__ == "__main__":
    unittest.main()
