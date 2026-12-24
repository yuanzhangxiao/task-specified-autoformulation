import hashlib
import io

import pytest

from scripts.transfer_hybrid import fetch


def test_inputs_must_match_before_caching(tmp_path):
    path = tmp_path / "data"
    blob = b"sample data"
    url = "https://example.com/measurement"
    expected = hashlib.sha256(blob).hexdigest()

    def fake(req, timeout):
        stream = io.BytesIO(blob)
        stream.geturl = lambda: req.full_url
        return stream

    with pytest.raises(FileNotFoundError):
        fetch.obtain(path, expected, url)
    for key, target in ((expected, "http://example.com"), ("x", url)):
        with pytest.raises(ValueError):
            fetch.obtain(path, key, target, download=True, transfer=fake)
    assert not path.exists()
    fetch.obtain(path, expected, url, download=True, transfer=fake)
    fetch.obtain(path, expected, url)
    with pytest.raises(ValueError):
        fetch.obtain(path, "a", url, download=True, transfer=fake)
    assert path.read_bytes() == blob
