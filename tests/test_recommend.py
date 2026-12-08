"""Recommenders run on any graph with the documented schema: here a tiny in-memory Relate store, no CLIP, no library."""
import datetime as dt, pytest, relate
from photograph.recommend import recommend, KINDS


@pytest.fixture(scope="module")
def run():
    db = relate.connect(":memory:")
    ex = lambda q, p=None: db.execute(q, p or {})
    ex("CREATE (:Trip {name:'Rome 2019-07', n_photos:30, start:'2019-07-05', end:'2019-07-05'}),(:Trip {name:'Oslo 2020-07', n_photos:30, start:'2020-07-04', end:'2020-07-04'}),"
       "(:Trip {name:'Kiel 2021-07', n_photos:30, start:'2021-07-03', end:'2021-07-03'}),(:Album {name:'Rome album'}),"
       "(:Person {name:'Ann'}),(:Person {name:'Bob'}),(:Activity {name:'sailing'})")
    n = 0
    for trip, y, albumed in (("Rome 2019-07", 2019, True), ("Oslo 2020-07", 2020, False), ("Kiel 2021-07", 2021, False)):
        ev = f"ev-{y}"
        ex("MATCH (t:Trip {name:$t}) CREATE (:Event {id:$e, start:$s, n:30})-[:PART_OF]->(t)",
           {"t": trip, "e": ev, "s": f"{y}-07-0{4 if y % 2 else 5}T10:00:00+00:00"})
        for i in range(30):
            n += 1
            ex("MATCH (e:Event {id:$e}) CREATE (p:Photo {uuid:$u, ts:$ts, favorite:$f})-[:IN_EVENT]->(e)",
               {"e": ev, "u": f"u{n}", "ts": f"{y}-07-0{4 if y % 2 else 5}T10:{i:02d}:00+00:00", "f": i == 0})
            if albumed: ex("MATCH (p:Photo {uuid:$u}),(a:Album {name:'Rome album'}) CREATE (p)-[:IN_ALBUM]->(a)", {"u": f"u{n}"})
            if i < 25: ex("MATCH (p:Photo {uuid:$u}),(x:Person {name:'Ann'}),(y:Person {name:'Bob'}) CREATE (p)-[:SHOWS]->(x),(p)-[:SHOWS]->(y)", {"u": f"u{n}"})
            if y > 2019: ex("MATCH (p:Photo {uuid:$u}),(a:Activity {name:'sailing'}) CREATE (p)-[:SHOWS_ACTIVITY]->(a)", {"u": f"u{n}"})
    # Bob also appears alone in an old photo, so 'reconnect' has someone whose last photo is old.
    ex("CREATE (:Photo {uuid:'old', ts:'2015-01-01T10:00:00+00:00'})")
    return lambda q, p=None: [r.data() for r in db.execute(q, p or {}).fetch(100000)]


def test_unfinished_stories_ignores_albumed_trip(run):
    titles = [r.title for r in recommend(run, kinds=["unfinished_stories"], min_photos=20)]
    assert "Rome 2019-07" not in titles and {"Oslo 2020-07", "Kiel 2021-07"} <= set(titles)


def test_best_summer_and_multi_year_reel(run):
    rs = recommend(run, kinds=["best_summer"], min_photos=20)
    assert any(r.title.startswith("Summers 2019") for r in rs) and all(r.photos for r in rs)


def test_people_together_pair(run):
    r = recommend(run, kinds=["people_together"], min_photos=20)[0]
    assert r.title == "Ann & Bob together" and r.stats["photos"] == 75


def test_similar_experiences_needs_three_trips(run):
    assert recommend(run, kinds=["similar_experiences"], min_photos=20) == []   # sailing is in only 2 trips


def test_person_scope_and_photo_cap(run):
    rs = recommend(run, max_photos=7, min_photos=20, person="Ann")
    assert {r.kind for r in rs} >= {"best_moments_with", "people_together"} and all(len(r.photos) <= 7 for r in rs)
    assert all(isinstance(u, str) for r in rs for u in r.photos)


def test_unknown_kind_is_rejected(run):
    with pytest.raises(ValueError): recommend(run, kinds=["nope"])


def test_all_kinds_registered():
    assert set(KINDS) == {"unfinished_stories", "best_summer", "people_together", "reconnect", "best_moments_with",
                          "memorable_weekends", "similar_experiences", "hidden_gems"}


def test_hidden_gems_needs_enough_favorites(run):
    assert recommend(run, kinds=["hidden_gems"]) == []   # fixture has only 2 favorites outside albums


def test_weekends_only_outside_long_trips(run):
    rs = recommend(run, kinds=["memorable_weekends"], min_photos=20)
    assert sorted(r.title for r in rs) == ["Weekend of 2020-07-04", "Weekend of 2021-07-03"]   # 2019-07-04 is a Thursday; 1-day trips count
    from photograph import recommend as m
    old = m.MAX_WEEKEND_TRIP_DAYS; m.MAX_WEEKEND_TRIP_DAYS = 0
    try: assert recommend(run, kinds=["memorable_weekends"], min_photos=20) == []   # now every trip is "too long"
    finally: m.MAX_WEEKEND_TRIP_DAYS = old
