import http.client
from photograph import opener, page

A = "1FCB1A38-677E-4787-A9BF-0CA862BEA72A"
B = "2FCB1A38-677E-4787-A9BF-0CA862BEA72B"


def post(port, body, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.putrequest("POST", "/open", skip_host=True); c.putheader("Host", host or f"127.0.0.1:{port}")
    c.putheader("Content-Length", str(len(body))); c.endheaders(body.encode())
    r = c.getresponse(); return r.status, r.read().decode()


def test_helper_opens_only_allowed_uuids_with_the_token(monkeypatch):
    shown = []
    monkeypatch.setattr(opener, "_open", lambda u: shown.append(u) or True)
    op = opener.register({A})
    assert post(op["port"], f"{op['token']} {A}")[0] == 200 and shown == [A]
    assert post(op["port"], f"{op['token']} {B}")[0] == 403                    # a uuid this page was not built for
    assert post(op["port"], f"wrong-token {A}")[0] == 403
    assert post(op["port"], f"{op['token']} not-a-uuid")[0] == 400
    assert post(op["port"], f"{op['token']} {A}", host="evil.example")[0] == 403   # DNS-rebinding guard
    assert shown == [A]                                                        # nothing else reached Photos


def test_helper_reports_when_photos_cannot_show_it(monkeypatch):
    monkeypatch.setattr(opener, "_open", lambda u: False)
    op = opener.register({A})
    assert post(op["port"], f"{op['token']} {A}")[0] == 502


def test_expired_token_is_refused(monkeypatch):
    monkeypatch.setattr(opener, "_open", lambda u: True)
    monkeypatch.setattr(opener, "TTL", -1)
    op = opener.register({A})
    assert post(op["port"], f"{op['token']} {A}")[0] == 403


def test_spotlight_passes_the_uuid_as_an_argument_not_in_the_script(monkeypatch):
    calls = []
    monkeypatch.setattr(opener.subprocess, "run", lambda *a, **k: calls.append(a[0]) or type("R", (), {"returncode": 0})())
    assert opener._spotlight(A)
    assert calls[0][-1] == A and A not in opener.SCRIPT and calls[0][:2] == ["osascript", "-e"]


def test_page_button_only_with_a_helper():
    items = [{"uuid": A, "src": "data:image/jpeg;base64,AAAA", "date": "2020-01-01", "place": "Boston"}]
    on = page.render(items, "mine", "t", {"port": 5, "token": "tok"})
    assert "class=open" in on and f"data-u='{A}'" in on and "const OP=" in on and "Open in Photos" in on
    off = page.render(items, "mine", "t")
    assert "class=open" not in off and "const OP=" not in off
    demo = page.render([{"uuid": A, "src": None, "date": "2020-01-01", "place": "Boston"}], "demo", "t", {"port": 5, "token": "tok"})
    assert "class=open" not in demo                                            # a card without a picture has no button
