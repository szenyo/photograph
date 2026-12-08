"""Ingest logic on an in-memory Relate store with synthetic photos: no Photos app, no CLIP model needed."""
import numpy as np, pandas as pd, pytest, relate
from photograph import ingest, activities


def photos(spec):
    """spec: list of (uuid, iso timestamp, place or None, country or None)."""
    return pd.DataFrame([dict(uuid=u, ts=t, lat=None, lon=None, place=p, country=c, persons=["Ann"] if i % 2 else [],
                              labels=["Beach"], favorite=i == 0, img="x") for i, (u, t, p, c) in enumerate(spec)])


def emb(n, seed=0):
    e = np.random.default_rng(seed).normal(size=(n, 512)).astype("float32")
    return e / np.linalg.norm(e, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def no_clip(monkeypatch):
    monkeypatch.setattr(activities, "tag", lambda e: [("sailing", 0.9) for _ in e])   # tagging needs the text model; tested elsewhere


def burst(prefix, day, place, country, n=4, hour=10):
    return [(f"{prefix}{i}", f"{day}T{hour:02d}:{i * 5:02d}:00+00:00", place, country) for i in range(n)]


TRIP_A = burst("a", "2020-05-01", "Oslo, Norway", "Norway") + burst("b", "2020-05-02", "Oslo, Norway", "Norway")
TRIP_B = burst("c", "2020-05-03", "Kiel, Germany", "Germany") + burst("d", "2020-05-04", "Kiel, Germany", "Germany")


def test_detect_splits_trip_at_country_change():
    df = photos(TRIP_A + TRIP_B)
    events, trips = ingest.detect(df[["uuid", "ts", "place", "country"]])
    assert len(events) == 4 and [t["name"] for t in trips] == ["Oslo, Norway 2020-05", "Kiel, Germany 2020-05"]
    assert [e["country"] for e in events] == ["Norway", "Norway", "Germany", "Germany"]


def test_detect_ignores_tiny_clusters_and_keeps_no_gps_events_as_unknown():
    df = photos(burst("a", "2020-05-01", "Oslo, Norway", "Norway") + burst("u", "2020-05-02", None, None, n=3, hour=9)
                + [("lone", "2020-05-03T10:00:00+00:00", "Oslo, Norway", "Norway")])
    events, _ = ingest.detect(df[["uuid", "ts", "place", "country"]])
    assert [e["kind"] for e in events] == ["away", "unknown"]    # the single photo forms no event


def test_add_photos_and_incremental_rebuild_has_no_duplicates():
    db = relate.connect(":memory:")
    ingest.ensure_schema(db)
    first = photos(TRIP_A); ingest.add_photos(db, first, emb(len(first), 1)); ingest.link_days(db)
    r1 = ingest.rebuild_derived(db)
    second = photos(TRIP_B); ingest.add_photos(db, second, emb(len(second), 2)); ingest.link_days(db)
    r2 = ingest.rebuild_derived(db)
    assert (r1["events"], r1["trips"]) == (2, 1) and (r2["events"], r2["trips"]) == (4, 2)
    one = lambda s: ingest.q(db, s)[0]["n"]
    assert one("MATCH (p:Photo) RETURN count(p) AS n") == 16
    assert one("MATCH (p:Photo) WHERE NOT (p)-[:IN_EVENT]->() RETURN count(p) AS n") == 0
    assert one("MATCH (p:Photo)-[r:IN_EVENT]->() RETURN count(r) AS n") == 16          # each photo in exactly one event
    assert one("MATCH (e:Event) RETURN count(e) AS n") == 4
    assert one("MATCH (:Event)-[:IN_COUNTRY]->(:Country) RETURN count(*) AS n") == 4
    assert one("MATCH (p:Photo {favorite:true}) RETURN count(p) AS n") == 2           # index 0 of each batch
    assert one("MATCH ()-[h:HAS_ACTIVITY]->() RETURN count(h) AS n") == 4             # sailing covers each event


def test_late_photo_extends_an_event_instead_of_adding_one():
    db = relate.connect(":memory:"); ingest.ensure_schema(db)
    a = photos(burst("a", "2020-05-01", "Oslo, Norway", "Norway")); ingest.add_photos(db, a, emb(len(a)))
    assert ingest.rebuild_derived(db)["events"] == 1
    b = photos([("late", "2020-05-01T10:30:00+00:00", "Oslo, Norway", "Norway")]); ingest.add_photos(db, b, emb(1, 5))
    assert ingest.rebuild_derived(db)["events"] == 1
    assert ingest.q(db, "MATCH (e:Event) RETURN e.n AS n")[0]["n"] == 5


def test_new_photos_are_found_by_the_vector_index():
    db = relate.connect(":memory:"); ingest.ensure_schema(db)
    a = photos(TRIP_A); ingest.add_photos(db, a, emb(len(a), 1))
    b = photos(burst("n", "2021-01-01", "Oslo, Norway", "Norway", n=1)); e = emb(1, 9); ingest.add_photos(db, b, e)
    hit = ingest.q(db, "CALL db.index.vector.queryNodes('photo_emb', 1, $v) YIELD node RETURN node.uuid AS u", {"v": e[0].tolist()})
    assert hit == [{"u": "n0"}]


def test_missing_place_as_nan_does_not_break_loading():
    df = photos(burst("a", "2020-05-01", "Oslo, Norway", "Norway")); df["place"] = df.place.astype(object)
    df.loc[0, ["place", "country"]] = float("nan")          # what pandas 3 gives for a photo without a place
    db = relate.connect(":memory:"); ingest.ensure_schema(db); ingest.add_photos(db, df, emb(len(df)))
    assert ingest.q(db, "MATCH (p:Photo)-[:TAKEN_IN]->() RETURN count(p) AS n")[0]["n"] == 3


def test_interrupted_load_is_cleaned_up_and_finished_photos_are_kept():
    db = relate.connect(":memory:"); ingest.ensure_schema(db)
    a = photos(burst("a", "2020-05-01", "Oslo, Norway", "Norway")); ingest.add_photos(db, a, emb(len(a))); ingest.finish_photos(db)
    b = photos(burst("b", "2020-05-02", "Oslo, Norway", "Norway")); ingest.add_photos(db, b, emb(len(b), 3))   # no finish: "crash"
    assert ingest.drop_unfinished(db) == 4
    assert [r["u"] for r in ingest.q(db, "MATCH (p:Photo) RETURN p.uuid AS u ORDER BY u")] == ["a0", "a1", "a2", "a3"]
