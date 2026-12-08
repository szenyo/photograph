from photograph import page


def test_page_branding_and_escaping():
    out = page.render([{"src": None, "date": "2021-09-13T10:00", "place": "<script>x</script>", "trip": "A & B", "activity": "baseball"},
                       {"src": "data:image/jpeg;base64,AAAA", "date": "2022-07-01", "place": "Chicago", "trip": "", "activity": ""}], "demo")
    assert "PhotoGraph" in out and "demo library" in out and "2 photos" in out
    assert "<script>x</script>" not in out and "&lt;script&gt;" in out      # values are escaped
    assert out.count("class=tile") == 2 and "Esc to close" in out
    ext = out.replace("http://www.w3.org/2000/svg", "").replace("http://127.0.0.1:", "")      # the only URLs: the SVG namespace and the local helper
    assert "http://" not in ext and "https://" not in ext                                    # no external assets


def test_page_empty():
    assert "No photos to show" in page.render([], "mine")


def test_page_title_is_shown_escaped_and_capped():
    out = page.render([{"src": None, "date": "2021-09-13", "place": "Chicago"}], "demo", "Where I <b>photographed</b> my steak")
    assert "<h1 class=title>Where I &lt;b&gt;photographed&lt;/b&gt; my steak</h1>" in out
    assert "<title>Where I &lt;b&gt;photographed&lt;/b&gt; my steak · PhotoGraph</title>" in out
    long = page.render([], "demo", "x" * 300 + "\nsecond line")
    assert "x" * 91 not in long and "second line" not in long
    assert "<h1" not in page.render([], "demo")                              # no title, no heading
