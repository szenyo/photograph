import pytest
from photograph.server import safe, ALLOWED

def test_unknown_keys_are_dropped():
    out = safe([{"uuid": "u", "ts": "2020-01-02T03:04:05", "img": "/Users/x/Pictures/a.jpg", "embedding": [0.1], "lat": 1.0, "lon": 2.0}])
    assert out == [{"uuid": "u", "date": "2020-01-02", "lat": 1.0, "lon": 2.0}]   # no path, no embedding; GPS only if a tool selects it

def test_binary_is_rejected():
    with pytest.raises(AssertionError):
        safe([{"uuid": b"bytes"}])

def test_allowlist_has_no_path_or_image_fields():
    assert not ({"img", "path", "image", "thumbnail", "embedding"} & ALLOWED)

def test_caption_title_description_are_never_returned():
    out = safe([{"uuid": "u", "caption": "private text", "title": "t", "description": "d", "name": "Album A", "size": 3}])
    assert out == [{"uuid": "u", "name": "Album A", "size": 3}]
    assert not ({"caption", "title", "description"} & ALLOWED)


def test_only_photo_coordinates_selects_gps():
    import inspect, re
    from photograph import server
    for name in dir(server):
        fn = getattr(server, name)
        if name == "photo_coordinates" or not callable(fn) or getattr(fn, "__module__", "") != "photograph.server": continue
        assert "p.lat" not in inspect.getsource(fn), f"{name} must not select coordinates"
    assert safe([{"uuid": "u", "lat": 32.7473012345, "lon": -97.0845}]) == [{"uuid": "u", "lat": 32.747301, "lon": -97.0845}]


def test_server_sends_its_rules_to_any_client():
    from photograph import server
    text = server.INSTRUCTIONS
    assert server.mcp.instructions == text and len(text) < 3000
    for must in ("library_info", "show_in_photos", "title", "confirm", "photo_coordinates", "Never try to read photo files"):
        assert must in text
