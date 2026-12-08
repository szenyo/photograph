from photograph import page


def test_page_branding_and_escaping():
    out = page.render([{"src": None, "date": "2021-09-13T10:00", "place": "<script>x</script>", "trip": "A & B", "activity": "baseball"},
                       {"src": "data:image/jpeg;base64,AAAA", "date": "2022-07-01", "place": "Chicago", "trip": "", "activity": ""}], "demo")
    assert "PhotoGraph" in out and "demo library" in out and "2 photos" in out
    assert "<script>x</script>" not in out and "&lt;script&gt;" in out      # values are escaped
    assert out.count("class=tile") == 2 and "Esc to close" in out
    assert "http://" not in out.replace("http://www.w3.org/2000/svg", "") and "https://" not in out   # no external assets


def test_page_empty():
    assert "No photos to show" in page.render([], "mine")
