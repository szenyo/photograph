"""Generate the synthetic demo library (fictional people, trips and photos) that ships in demo/photograph-demo.rl.

    uv run python -m photograph.demo            # builds demo/photograph-demo.rl (refuses to overwrite; add --force)

The demo photos have NO pixels. Each photo's "image embedding" is the CLIP *text* embedding of a scene description plus a little
noise, which lives in the same space as image embeddings, so search works. Because text-to-text similarity is much higher than
text-to-image similarity, the `strength` labels (strong/possible/weak) are inflated on the demo and mean little.
Everything is loaded through the same functions as a real library (`ingest.add_photos`, `ingest.rebuild_derived`), so events,
trips, activities and recommendations are computed by the real code. Deterministic: same seed, same graph.
"""
from __future__ import annotations
import datetime as dt, os, random, sys
import numpy as np, pandas as pd
from . import core, ingest

# scene -> (descriptions, Apple-style labels)
SCENES = {
    "sightseeing": (["tourists sightseeing in a city", "tourists in front of a famous landmark", "a historic old town street"], ["Landmark", "City"]),
    "beach": (["a sandy beach with blue sea", "people relaxing on a beach"], ["Beach", "Sea"]),
    "sailing": (["a sailing boat on the sea", "people sailing on a yacht"], ["Boat", "Sea"]),
    "hiking": (["people hiking on a mountain trail", "a hiker in the mountains"], ["Mountain", "Hiking"]),
    "snow": (["a snowy mountain landscape", "snow covered trees"], ["Snow", "Mountain"]),
    "skiing": (["people skiing on a snowy slope", "a skier on a ski slope"], ["Skiing", "Snow"]),
    "baseball": (["a baseball game", "a baseball game at a stadium with a crowd", "a baseball player with a bat"], ["Stadium", "Baseball"]),
    "concert": (["a live music concert on stage", "a crowd at a concert"], ["Concert", "Crowd"]),
    "wedding": (["a wedding ceremony with a bride and groom", "wedding party"], ["Wedding", "Bride"]),
    "birthday": (["a birthday party with a cake and candles"], ["Cake", "Party"]),
    "cooking": (["a person cooking in a kitchen", "preparing food in a kitchen"], ["Kitchen", "Food"]),
    "dining": (["people dining at a restaurant table", "a plate of food on a table"], ["Food", "Restaurant"]),
    "garden": (["a green garden with flowers", "a backyard garden"], ["Garden", "Plant"]),
    "street": (["a quiet street in a town", "a tram on a city street"], ["Street", "Tram"]),
    "temple": (["a traditional temple with a pagoda", "a shrine with red gates"], ["Temple", "Landmark"]),
    "lake": (["a calm lake surrounded by mountains", "a lake at sunset"], ["Lake", "Mountain"]),
    "glacier": (["a glacier and black volcanic rock", "a waterfall in a rocky landscape"], ["Glacier", "Waterfall"]),
}
ALICE, BEN, CLARA, DAN, EMMA, FRANK = "Alice", "Ben", "Clara", "Daniel", "Emma", "Frank"
HOME = ("Lyon", "France", 45.76, 4.84)

# name, city, country, lat, lon, start date, days, {scene: weight}, people, utc offset
TRIPS = [
    ("Lisbon", "Portugal", 38.72, -9.14, "2016-06-10", 4, {"sightseeing": 5, "street": 3, "dining": 2, "beach": 2}, [ALICE, BEN, CLARA], 1),
    ("Chicago", "United States", 41.88, -87.63, "2017-07-14", 5, {"baseball": 6, "sightseeing": 3, "dining": 2}, [ALICE, BEN], -5),
    ("Kyoto", "Japan", 35.01, 135.77, "2018-04-06", 6, {"temple": 6, "sightseeing": 3, "dining": 3, "street": 2}, [ALICE, CLARA], 9),
    ("Barcelona", "Spain", 41.39, 2.17, "2019-08-02", 4, {"beach": 4, "sailing": 4, "sightseeing": 3, "dining": 2}, [ALICE, BEN, CLARA], 2),
    ("Zermatt", "Switzerland", 46.02, 7.75, "2020-02-07", 4, {"skiing": 6, "snow": 4, "dining": 1}, [ALICE, BEN, CLARA], 1),
    ("Annecy", "France", 45.90, 6.13, "2021-05-22", 2, {"lake": 5, "hiking": 3, "dining": 2}, [ALICE, DAN], 2),
    ("New York", "United States", 40.71, -74.01, "2021-09-09", 5, {"baseball": 4, "concert": 3, "sightseeing": 4, "street": 2}, [ALICE, BEN, EMMA], -4),
    ("Chicago", "United States", 41.88, -87.63, "2022-07-08", 5, {"baseball": 6, "sightseeing": 3, "dining": 2}, [ALICE, BEN], -5),
    ("Split", "Croatia", 43.51, 16.44, "2023-07-15", 5, {"sailing": 6, "beach": 4, "dining": 2}, [ALICE, CLARA, FRANK], 2),
    ("Reykjavik", "Iceland", 64.15, -21.94, "2024-02-16", 4, {"snow": 4, "glacier": 5, "hiking": 3}, [ALICE, CLARA], 0),
]
# albums the "owner" made by hand: name, trip index or None, kept share of the trip's photos
ALBUMS = [("Lisbon 2016", 0, 1.0), ("Barcelona summer", 3, 1.0), ("Zermatt", 4, 1.0), ("Ballpark tickets", 1, 0.03)]


def _dt(day: str, hour: int, minute: int, off: int) -> dt.datetime:
    d = dt.date.fromisoformat(day)
    return dt.datetime(d.year, d.month, d.day, hour, minute, tzinfo=dt.timezone(dt.timedelta(hours=off)))


def make_rows(rng: random.Random) -> pd.DataFrame:
    rows = []

    def add(ts, city, country, lat, lon, scene, people, trip=None):
        gps = rng.random() > 0.3                         # ~30% of photos have no location, as in a real library
        rows.append(dict(ts=ts.isoformat(), scene=scene, trip=trip, persons=people,
                         place=f"{city}, {country}" if gps else None, country=country if gps else None,
                         lat=lat + rng.uniform(-.02, .02) if gps else None, lon=lon + rng.uniform(-.02, .02) if gps else None))

    for ti, (city, country, lat, lon, start, days, weights, people, off) in enumerate(TRIPS):
        d0 = dt.date.fromisoformat(start)
        for k in range(days):
            day = (d0 + dt.timedelta(days=k)).isoformat()
            for hour in (9, 18):                                      # a morning and an evening burst = two events a day
                for _ in range(rng.randint(4, 7)):
                    scene = rng.choices(list(weights), list(weights.values()))[0]
                    who = [p for p in people if rng.random() < .7] or people[:1]
                    add(_dt(day, hour, 0, off) + dt.timedelta(minutes=rng.randint(0, 150)),
                        city, country, lat, lon, scene, who, trip=ti)
    # home life 2015-2025: weekend bursts, a birthday party every March, a wedding, a concert, Ben until mid 2022
    hc, hk, hlat, hlon = HOME
    for year in range(2015, 2026):
        ben = year <= 2022
        for _ in range(5):                                            # random home days
            d = dt.date(year, rng.randint(1, 12), rng.randint(1, 28))
            for _ in range(rng.randint(3, 6)):
                scene = rng.choice(["cooking", "dining", "garden", "street", "lake"])
                who = [p for p in [ALICE, BEN if ben else None, CLARA, DAN, EMMA] if p and rng.random() < .45]
                add(_dt(d.isoformat(), rng.randint(10, 20), 0, 1) + dt.timedelta(minutes=rng.randint(0, 90)), hc, hk, hlat, hlon, scene, who)
        for _ in range(5):                                            # Alice's birthday
            add(_dt(f"{year}-03-14", 19, 0, 1) + dt.timedelta(minutes=rng.randint(0, 150)), hc, hk, hlat, hlon, "birthday",
                [p for p in [ALICE, BEN if ben else None, CLARA, DAN] if p])
    for _ in range(45):                                               # Clara's wedding
        add(_dt("2019-09-14", 14, 0, 2) + dt.timedelta(minutes=rng.randint(0, 420)), hc, hk, hlat, hlon, "wedding", [p for p in [ALICE, BEN, CLARA, DAN, EMMA, FRANK] if rng.random() < .6])
    for _ in range(25):
        add(_dt("2023-06-17", 20, 0, 2) + dt.timedelta(minutes=rng.randint(0, 160)), hc, hk, hlat, hlon, "concert", [ALICE, CLARA])
    for _ in range(8):                                                # Ben's last appearance and the newest photos of the library
        add(_dt("2022-06-04", 15, 0, 2) + dt.timedelta(minutes=rng.randint(0, 100)), hc, hk, hlat, hlon, "garden", [ALICE, BEN])
    for _ in range(12):
        add(_dt("2025-10-11", 13, 0, 2) + dt.timedelta(minutes=rng.randint(0, 100)), hc, hk, hlat, hlon, "lake", [ALICE, CLARA])
    df = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    df["uuid"] = [f"DEMO-{i:05d}" for i in range(len(df))]
    df["labels"] = [list(SCENES[s][1]) for s in df.scene]
    df["favorite"] = [rng.random() < .09 for _ in range(len(df))]
    df["img"] = None
    return df


def embeddings(df: pd.DataFrame, embed, rng: np.random.Generator) -> np.ndarray:
    texts = sorted({t for s in df.scene.unique() for t in SCENES[s][0]})
    T = dict(zip(texts, np.asarray(embed(texts), dtype="float32")))
    out = np.stack([T[rng.choice(SCENES[s][0])] for s in df.scene])
    out = out + rng.normal(0, 0.3 / np.sqrt(out.shape[1]), out.shape).astype("float32")      # photo-to-photo variation
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype("float32")


def build(db, embed=None, seed: int = 7) -> dict:
    """Fill an empty Relate connection with the demo library. `embed(texts) -> array` defaults to the local CLIP text encoder."""
    embed = embed or (lambda t: core.embed_many(t).numpy())
    df = make_rows(random.Random(seed)); emb = embeddings(df, embed, np.random.default_rng(seed))
    ingest.ensure_schema(db, vector=False)
    ingest.add_photos(db, df, emb)
    ingest.ensure_schema(db, vector=True)
    ingest.finish_photos(db)
    ingest.link_days(db)
    for i, (name, ti, share) in enumerate(ALBUMS):
        members = df[df.trip == ti].uuid.tolist()
        members = members[: max(1, round(len(members) * share))]
        db.execute("CREATE (:Album {id:$id, name:$n})", {"id": f"demo-album-{i}", "n": name})
        db.execute("UNWIND $u AS x MATCH (p:Photo {uuid:x}) MATCH (a:Album {id:$id}) MERGE (p)-[:IN_ALBUM]->(a)", {"u": members, "id": f"demo-album-{i}"})
    db.execute("MATCH (a:Album)<-[:IN_ALBUM]-(p:Photo) WITH a, count(p) AS n SET a.size = n")
    out = ingest.rebuild_derived(db)
    return {"photos": len(df), **out}


def main(argv=None):
    import relate
    a = list(argv if argv is not None else sys.argv[1:])
    if os.path.exists(core.DEMO_STORE):
        if "--force" not in a: raise SystemExit(f"{core.DEMO_STORE} exists; use --force to rebuild it")
        os.remove(core.DEMO_STORE)
    os.makedirs(os.path.dirname(core.DEMO_STORE), exist_ok=True)
    db = relate.connect(core.DEMO_STORE)
    try: print(build(db))
    finally: db.close()
    print("wrote", core.DEMO_STORE, f"({os.path.getsize(core.DEMO_STORE) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
