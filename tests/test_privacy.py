import pytest
from photograph.server import safe, ALLOWED

def test_unknown_keys_are_dropped():
    out = safe([{"uuid": "u", "ts": "2020-01-02T03:04:05", "img": "/Users/x/Pictures/a.jpg", "embedding": [0.1], "lat": 1.0, "lon": 2.0}])
    assert out == [{"uuid": "u", "date": "2020-01-02"}]          # no path, no embedding, no GPS coordinates

def test_binary_is_rejected():
    with pytest.raises(AssertionError):
        safe([{"uuid": b"bytes"}])

def test_allowlist_has_no_path_or_image_fields():
    assert not ({"img", "path", "image", "thumbnail", "embedding", "lat", "lon"} & ALLOWED)

def test_caption_title_description_are_never_returned():
    out = safe([{"uuid": "u", "caption": "private text", "title": "t", "description": "d", "name": "Album A", "size": 3}])
    assert out == [{"uuid": "u", "name": "Album A", "size": 3}]
    assert not ({"caption", "title", "description"} & ALLOWED)
