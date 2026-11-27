"""Recorded-review input verification tolerates line-ending conversion only, never edited content."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from app.recorded.data import matches_saved_hash


class SavedHashTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def write(self, name, data):
        path = self.folder / name
        path.write_bytes(data)
        return path

    def test_windows_hash_accepts_the_same_text_checked_out_with_lf(self):
        crlf = b'{\r\n  "a": 1\r\n}\r\n'
        expected = hashlib.sha256(crlf).hexdigest()
        self.assertTrue(matches_saved_hash(self.write('lf.json', crlf.replace(b'\r\n', b'\n')), expected))
        self.assertTrue(matches_saved_hash(self.write('crlf.json', crlf), expected))

    def test_lf_hash_accepts_a_crlf_checkout(self):
        lf = b'{\n  "a": 1\n}\n'
        self.assertTrue(matches_saved_hash(self.write('crlf.json', lf.replace(b'\n', b'\r\n')), hashlib.sha256(lf).hexdigest()))

    def test_edited_content_is_rejected(self):
        crlf = b'{\r\n  "a": 1\r\n}\r\n'
        expected = hashlib.sha256(crlf).hexdigest()
        self.assertFalse(matches_saved_hash(self.write('edited.json', b'{\n  "a": 2\n}\n'), expected))

    def test_binary_files_must_match_exactly(self):
        data = b'\x00\x01\r\n\x02'
        expected = hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()
        self.assertFalse(matches_saved_hash(self.write('blob.bin', data), expected))


if __name__ == '__main__':
    unittest.main()
