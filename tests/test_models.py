from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from full_body_tracker.models import ModelAsset, download_model


class ModelTests(TestCase):
    def test_only_verified_download_is_saved_and_reused(self):
        model = b"expected model"
        asset = ModelAsset("model.task", sha256(model).hexdigest(),
                           ("https://example.com/primary", "https://example.com/backup"))
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch("full_body_tracker.models.urlopen",
                       side_effect=(BytesIO(b"wrong"), BytesIO(model))) as fetch:
                download_model(cache, asset)
                self.assertEqual(fetch.call_count, 2)
                download_model(cache, asset)
                self.assertEqual(fetch.call_count, 2)
            self.assertEqual((cache / asset.name).read_bytes(), model)
            self.assertEqual([file.name for file in cache.iterdir()], [asset.name])
