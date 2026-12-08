"""The synthetic demo library: generator structure/determinism (fast, fake embeddings), the shipped store, library switching."""
import os, random, zlib
import numpy as np, pytest, relate
from photograph import core, demo, ingest, activities, recommend

SHIPPED = os.path.exists(core.DEMO_STORE)
FICTIONAL = {"Alice", "Ben", "Clara", "Daniel", "Emma", "Frank"}


def fake_embed(texts):      # stable pseudo-embeddings, no CLIP needed
    return np.stack([np.random.default_rng(zlib.crc32(t.encode())).normal(size=512) for t in texts]).astype("float32")


@pytest.fixture(scope="module")
def built(request):
    mp = pytest.MonkeyPatch(); mp.setattr(activities, "tag", lambda e: [("baseball", 0.9) for _ in e])
    db = relate.connect(":memory:"); info = demo.build(db, embed=fake_embed); request.addfinalizer(mp.undo)
    run = lambda q, p=None: [r.data() for r in db.execute(q, p or {}).fetch(100000)]
    return run, info


def test_generator_is_deterministic():
    a, b = demo.make_rows(random.Random(7)), demo.make_rows(random.Random(7))
    assert a.drop(columns=["persons", "labels"]).equals(b.drop(columns=["persons", "labels"])) and a.uuid.is_unique


def test_generated_graph_has_the_structure_the_recommenders_need(built):
    run, info = built
    assert info["trips"] == 10 and info["events"] > 100
    names = {r["n"] for r in run("MATCH (x:Person) RETURN x.name AS n")}
    assert names == FICTIONAL
    kinds = {r.kind for r in recommend.recommend(run, limit=3)}
    assert {"unfinished_stories", "best_summer", "people_together", "reconnect", "hidden_gems"} <= kinds
    unfinished = [r.title for r in recommend.recommend(run, kinds=["unfinished_stories"], limit=10)]
    assert any(t.startswith("Kyoto") for t in unfinished) and not any(t.startswith("Lisbon") for t in unfinished)   # Lisbon has an album
    assert recommend.recommend(run, kinds=["reconnect"], person="Ben")[0].title.endswith("Ben")


def test_demo_photos_carry_no_pixels_paths_or_captions(built):
    run, _ = built
    assert run("MATCH (p:Photo) WHERE p.img IS NOT NULL OR p.caption IS NOT NULL RETURN count(p) AS n")[0]["n"] == 0


@pytest.mark.skipif(not SHIPPED, reason="demo store not built")
def test_shipped_store_is_synthetic_and_openable():
    db = relate.connect(core.DEMO_STORE, read_only=True)
    try:
        q = lambda s: [r.data() for r in db.execute(s).fetch(100000)]
        assert {r["n"] for r in q("MATCH (x:Person) RETURN x.name AS n")} == FICTIONAL
        assert all(r["u"].startswith("DEMO-") for r in q("MATCH (p:Photo) RETURN p.uuid AS u"))
        assert q("MATCH (p:Photo) RETURN count(p) AS n")[0]["n"] > 500
        assert q("MATCH (p:Photo) WHERE p.pending = true RETURN count(p) AS n")[0]["n"] == 0
    finally:
        db.close()


@pytest.mark.skipif(not SHIPPED, reason="demo store not built")
def test_library_switching_and_demo_is_read_only(monkeypatch):
    from photograph import server
    monkeypatch.setattr(server.subprocess, "run", lambda *a, **k: None)      # do not open a browser tab during tests
    before = core.LIBRARY
    try:
        assert "demo" in core.libraries()
        assert "error" in server.select_library("nope")
        assert server.select_library("demo")["library"] == "demo"
        assert server.create_album_from_recommendation("unfinished_stories", "x", confirm=True)["ok"] is False
        assert server.sync_library(confirm=True)["state"] == "read_only"
        assert server.show_in_photos(["DEMO-00001", "DEMO-00002"]) == {"opened_locally": 2}
    finally:
        core.use(before) if before in core.libraries() else None
