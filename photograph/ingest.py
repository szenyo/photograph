"""Load and sync an Apple Photos library into the local Relate graph. macOS + Photos app only (osxphotos).

    uv run python -m photograph.ingest init     # first load: creates the store, refuses if it exists
    uv run python -m photograph.ingest sync     # add photos that are not in the graph yet (dry run unless --apply)

Both are the same code path: an initial load is a sync into an empty store.

Two layers:
  * base facts (additive, per photo): Photo + embedding, Place/Country, Person, Label, favorite, album membership,
    activity tags. A photo is only ever added; nothing about an existing photo is changed or deleted.
  * derived layer (rebuilt from the base facts on every run, deterministic): Event, Trip, event country, trip<->album
    overlap, event activity roll-ups. Events change when photos arrive (a new photo can extend or merge events), so this
    layer is deleted and recomputed instead of patched.

Local only. Embeddings come from the thumbnails Photos already keeps on disk; originals may stay in iCloud.
Photos without a local thumbnail yet are reported as `pending` and picked up by a later sync.
Not covered: deleted/edited photos, albums that lost photos, tags for a changed activity vocabulary.
"""
from __future__ import annotations
import collections, contextlib, os, sys, time
import numpy as np, pandas as pd
from . import core, activities

BATCH = 3000
AWAY_GAP = pd.Timedelta(hours=48)
EVENT_GAP = pd.Timedelta(hours=6)


def _chunks(xs, n=BATCH):
    for i in range(0, len(xs), n): yield xs[i:i + n]


def q(db, s, p=None):
    return [r.data() for r in db.execute(s, p or {}).fetch(1_000_000)]


def _run(db, cypher, rows, **params):
    for c in _chunks(rows): db.execute(cypher, {"rows": c, **params})


# ---------------------------------------------------------------- schema
INDEXES = ["CREATE INDEX photo_uuid IF NOT EXISTS FOR (p:Photo) ON (p.uuid)",
           "CREATE INDEX place_name IF NOT EXISTS FOR (p:Place) ON (p.name)",
           "CREATE INDEX album_id IF NOT EXISTS FOR (a:Album) ON (a.id)",
           "CREATE INDEX day_date IF NOT EXISTS FOR (d:Day) ON (d.date)",
           "CREATE INDEX event_id IF NOT EXISTS FOR (e:Event) ON (e.id)",
           "CREATE INDEX trip_name IF NOT EXISTS FOR (t:Trip) ON (t.name)",
           "CREATE INDEX activity_name IF NOT EXISTS FOR (a:Activity) ON (a.name)"]
VECTOR_INDEX = ("CREATE VECTOR INDEX photo_emb IF NOT EXISTS FOR (p:Photo) ON (p.embedding) "
                "OPTIONS {indexConfig: {`vector.dimensions`: 512, `vector.similarity_function`: 'cosine'}}")


def ensure_schema(db, vector: bool = True):
    for s in INDEXES: db.execute(s)
    if vector: db.execute(VECTOR_INDEX)


# ---------------------------------------------------------------- reading Photos
def scan_library(lib, have: set[str]):
    """Photos not yet in the graph that have a local thumbnail. Returns (DataFrame, pending_without_thumbnail)."""
    rows, pending = [], 0
    for p in lib.photos(movies=False):
        if p.hidden or p.intrash or p.uuid in have: continue
        d = [x for x in (p.path_derivatives or []) if os.path.exists(x)]
        if not d: pending += 1; continue
        lat, lon = p.location or (None, None)
        city = country = None
        if p.place:
            a = p.place.address
            city = a.city or a.sub_administrative_area or a.state_province
            country = a.country
        rows.append(dict(uuid=p.uuid, ts=p.date.isoformat(), lat=lat, lon=lon,
                         place=f"{city}, {country}" if city and country else None, country=country if city and country else None,
                         persons=[x for x in p.persons if x != "_UNKNOWN_"], labels=list(p.labels),
                         favorite=bool(p.favorite), img=max(d, key=os.path.getsize)))
    df = pd.DataFrame(rows)
    return (df.sort_values("ts").reset_index(drop=True) if len(df) else df), pending


def embed_images(paths: list[str], batch: int = 64, log=print):
    """CLIP image embeddings on the local GPU/CPU. Returns (float32 array, indexes of the images that could be read)."""
    import torch
    from PIL import Image
    model, _, pre = core._clip_full()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(dev)
    out, ok, t0 = [], [], time.time()
    try:
        for i in range(0, len(paths), batch):
            items = []
            for j in range(i, min(i + batch, len(paths))):
                try: items.append((j, pre(Image.open(paths[j]).convert("RGB"))))
                except Exception: pass
            if not items: continue
            with torch.no_grad():
                f = torch.nn.functional.normalize(model.encode_image(torch.stack([t for _, t in items]).to(dev)), dim=-1)
            out.append(f.cpu().numpy()); ok += [j for j, _ in items]
            log(f"embedded {min(i + batch, len(paths))}/{len(paths)} ({time.time() - t0:.0f}s)")
    finally:
        model.to("cpu")   # the text encoder used by search runs on CPU
    return (np.concatenate(out).astype("float32") if out else np.zeros((0, 512), "float32")), ok


# ---------------------------------------------------------------- base facts
def _none(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def add_photos(db, df: pd.DataFrame, emb: np.ndarray):
    """Add Photo nodes and their Place/Country/Person/Label links, favorites and activity tags. df/emb rows align."""
    if not len(df): return
    photos = [dict(uuid=r.uuid, ts=r.ts, year=int(r.ts[:4]), lat=_none(r.lat), lon=_none(r.lon),
                   emb=e.round(5).tolist(), fav=bool(r.favorite)) for r, e in zip(df.itertuples(), emb)]
    _run(db, "UNWIND $rows AS r CREATE (:Photo {uuid:r.uuid, ts:r.ts, year:r.year, lat:r.lat, lon:r.lon, embedding:r.emb, pending:true})", photos)
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) SET p.favorite = true",
         [{"uuid": x["uuid"]} for x in photos if x["fav"]])
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) MERGE (c:Country {name:r.country}) MERGE (pl:Place {name:r.place}) "
             "MERGE (pl)-[:IN_COUNTRY]->(c) MERGE (p)-[:TAKEN_IN]->(pl)",
         [dict(uuid=r.uuid, place=r.place, country=r.country) for r in df.itertuples()
          if isinstance(r.place, str) and isinstance(r.country, str)])
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) MERGE (x:Person {name:r.name}) MERGE (p)-[:SHOWS]->(x)",
         [dict(uuid=r.uuid, name=n) for r in df.itertuples() for n in r.persons])
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) MERGE (x:Label {name:r.name}) MERGE (p)-[:DEPICTS]->(x)",
         [dict(uuid=r.uuid, name=n) for r in df.itertuples() for n in r.labels])
    tags = [(u, a, pr) for u, (a, pr) in zip(df.uuid, activities.tag(emb)) if a]
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.u}) MERGE (a:Activity {name:r.a}) "
             "MERGE (p)-[s:SHOWS_ACTIVITY]->(a) SET s.score = r.s, s.method = $m",
         [dict(u=u, a=a, s=round(pr, 3)) for u, a, pr in tags], m=activities.METHOD)


def drop_unfinished(db) -> int:
    """Remove photos left half-loaded by an interrupted sync (still marked pending); the next sync adds them again."""
    n = q(db, "MATCH (p:Photo) WHERE p.pending = true RETURN count(p) AS n")[0]["n"]
    if n: db.execute("MATCH (p:Photo) WHERE p.pending = true DETACH DELETE p")
    return n


def finish_photos(db):
    """Mark the photos of a completed load as loaded."""
    db.execute("MATCH (p:Photo) WHERE p.pending = true REMOVE p.pending")


def refresh_albums(db, lib):
    """Album nodes and IN_ALBUM links from Photos. Only adds; an album that lost photos keeps its old links."""
    have = {r["u"] for r in q(db, "MATCH (p:Photo) RETURN p.uuid AS u")}
    rows = [{"album": a.uuid, "name": a.title, "uuid": p.uuid} for a in lib.album_info for p in a.photos if p.uuid in have]
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) MERGE (a:Album {id:r.album}) ON CREATE SET a.name = r.name "
             "MERGE (p)-[:IN_ALBUM]->(a)", rows)
    db.execute("MATCH (a:Album)<-[:IN_ALBUM]-(p:Photo) WITH a, count(p) AS n SET a.size = n")


def link_days(db):
    """Day/Month/Year nodes and ON_DAY links, only for photos that have none yet."""
    ph = q(db, "MATCH (p:Photo) WHERE NOT (p)-[:ON_DAY]->() RETURN p.uuid AS uuid, p.ts AS ts")
    if not ph: return
    days = sorted({r["ts"][:10] for r in ph})
    _run(db, "UNWIND $rows AS r MERGE (d:Day {date:r.date}) SET d.md = r.md, d.month_of_year = r.moy "
             "MERGE (m:Month {key:r.month}) SET m.month_of_year = r.moy MERGE (y:Year {year:r.year}) "
             "MERGE (d)-[:IN_MONTH]->(m) MERGE (m)-[:IN_YEAR]->(y)",
         [{"date": d, "md": d[5:], "month": d[:7], "moy": int(d[5:7]), "year": int(d[:4])} for d in days])
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) MATCH (d:Day {date:r.date}) MERGE (p)-[:ON_DAY]->(d)",
         [{"uuid": r["uuid"], "date": r["ts"][:10]} for r in ph])


# ---------------------------------------------------------------- derived layer (pure detection)
def detect(ph: pd.DataFrame):
    """ph: uuid, ts (ISO string), place, country. Returns (events, trips); trips are dicts with their events.
    Events: split at a >6 h gap, keep >= 3 photos. An event is 'regular' (lived-in place), 'away' or 'unknown' (no GPS).
    Trips: runs of away events <= 48 h apart, bridged by unknown events <= 24 h each side, split where the country changes."""
    ph = ph.copy()
    ph["utc"] = pd.to_datetime(ph.ts, utc=True, format="ISO8601"); ph["year"] = ph.ts.str[:4].astype(int)
    ph = ph.sort_values("utc").reset_index(drop=True)
    ph["ev"] = (ph.utc.diff() > EVENT_GAP).cumsum()
    sizes = ph.groupby("ev").size(); keep = set(sizes[sizes >= 3].index)
    regular = {pl for pl, g in ph.dropna(subset=["place"]).groupby("place") if g.year.nunique() >= 5}
    events = []
    for _, g in ph[ph.ev.isin(keep)].groupby("ev"):
        pl = g.place.dropna(); cs = g.country.dropna()
        main = pl.value_counts().index[0] if len(pl) else None
        kind = "unknown" if main is None else ("regular" if main in regular else "away")
        events.append(dict(id=f"{g.utc.iloc[0]:%Y%m%d-%H%M}", start=g.ts.iloc[0], end=g.ts.iloc[-1], s=g.utc.iloc[0],
                           e=g.utc.iloc[-1], n=len(g), place=main, kind=kind,
                           country=cs.value_counts().index[0] if len(cs) else None, uuids=list(g.uuid)))
    events.sort(key=lambda x: x["s"])

    trips, cur, pend = [], [], []

    def flush():
        nonlocal cur, pend
        if cur and (sum(e["n"] for e in cur) >= 15 or len(cur) >= 2): trips.append(cur)
        cur, pend = [], []

    def last_country():
        return next((e["country"] for e in reversed(cur) if e["country"]), None)

    for e in events:
        last = cur[-1] if cur else None
        if e["kind"] == "away":
            near = last is not None and e["s"] - last["e"] <= AWAY_GAP
            if near and (not e["country"] or not last_country() or e["country"] == last_country()):
                cur += pend + [e]; pend = []
            else:
                keep_pend = pend if near else []     # unknown events between two countries go with the later trip
                flush(); cur = keep_pend + [e]
        elif e["kind"] == "unknown" and last is not None and e["s"] - (pend[-1] if pend else last)["e"] <= pd.Timedelta(hours=24):
            pend.append(e)
        else:
            pend = []
            if e["kind"] == "regular" and cur: flush()
    flush()
    named, out = {}, []
    for t in trips:
        main = collections.Counter(e["place"] for e in t if e["place"]).most_common(1)[0][0]
        name = f"{main} {t[0]['s']:%Y-%m}"; named[name] = named.get(name, 0) + 1
        if named[name] > 1: name += f" #{named[name]}"
        out.append(dict(name=name, start=t[0]["start"], end=t[-1]["end"], n_events=len(t),
                        n_photos=sum(e["n"] for e in t), events=t))
    return events, out


def rebuild_derived(db) -> dict:
    """Delete and recompute Event, Trip, event country, trip<->album overlap and event activity roll-ups."""
    ph = pd.DataFrame(q(db, "MATCH (p:Photo) OPTIONAL MATCH (p)-[:TAKEN_IN]->(pl:Place) "
                            "OPTIONAL MATCH (pl)-[:IN_COUNTRY]->(c:Country) "
                            "RETURN p.uuid AS uuid, p.ts AS ts, pl.name AS place, c.name AS country"))
    db.execute("MATCH (e:Event) DETACH DELETE e"); db.execute("MATCH (t:Trip) DETACH DELETE t")
    if not len(ph): return {"events": 0, "trips": 0}
    events, trips = detect(ph)
    _run(db, "UNWIND $rows AS r CREATE (:Event {id:r.id, start:r.start, end:r.end, n:r.n, place:r.place, kind:r.kind})",
         [{k: e[k] for k in ("id", "start", "end", "n", "place", "kind")} for e in events])
    _run(db, "UNWIND $rows AS r MATCH (p:Photo {uuid:r.uuid}) MATCH (e:Event {id:r.id}) MERGE (p)-[:IN_EVENT]->(e)",
         [{"id": e["id"], "uuid": u} for e in events for u in e["uuids"]])
    _run(db, "UNWIND $rows AS r MATCH (e:Event {id:r.id}) MATCH (c:Country {name:r.c}) MERGE (e)-[:IN_COUNTRY]->(c)",
         [{"id": e["id"], "c": e["country"]} for e in events if e["country"]])
    _run(db, "UNWIND $rows AS r CREATE (:Trip {name:r.name, start:r.start, end:r.end, n_events:r.n_events, n_photos:r.n_photos})",
         [{k: t[k] for k in ("name", "start", "end", "n_events", "n_photos")} for t in trips])
    _run(db, "UNWIND $rows AS r MATCH (e:Event {id:r.id}) MATCH (t:Trip {name:r.trip}) MERGE (e)-[:PART_OF]->(t)",
         [{"id": e["id"], "trip": t["name"]} for t in trips for e in t["events"]])
    # trip <-> album overlap (Jaccard on photo sets), kept when >= 0.2
    al = collections.defaultdict(set)
    for r in q(db, "MATCH (p:Photo)-[:IN_ALBUM]->(a:Album) RETURN a.id AS a, p.uuid AS u"): al[r["a"]].add(r["u"])
    ov = []
    for t in trips:
        ts = {u for e in t["events"] for u in e["uuids"]}
        for a, s in al.items():
            i = len(ts & s)
            if i and i / len(ts | s) >= 0.2: ov.append({"trip": t["name"], "album": a, "j": round(i / len(ts | s), 3), "shared": i})
    _run(db, "UNWIND $rows AS r MATCH (t:Trip {name:r.trip}) MATCH (a:Album {id:r.album}) "
             "MERGE (t)-[o:OVERLAPS]->(a) SET o.jaccard = r.j, o.shared = r.shared", ov)
    # event activity roll-up: an activity covering >= 30% of an event and >= 3 photos
    m = pd.DataFrame(q(db, "MATCH (p:Photo)-[:SHOWS_ACTIVITY]->(a:Activity), (p)-[:IN_EVENT]->(e:Event) "
                           "RETURN e.id AS e, a.name AS a, count(p) AS n"))
    rolled = 0
    if len(m):
        size = {e["id"]: e["n"] for e in events}
        m["share"] = m.n / m.e.map(size); m = m[(m.n >= 3) & (m.share >= 0.3)]
        _run(db, "UNWIND $rows AS r MATCH (e:Event {id:r.e}) MATCH (a:Activity {name:r.a}) "
                 "MERGE (e)-[h:HAS_ACTIVITY]->(a) SET h.n = r.n, h.share = r.share",
             [{"e": r.e, "a": r.a, "n": int(r.n), "share": round(float(r.share), 3)} for r in m.itertuples()])
        rolled = len(m)
    return {"events": len(events), "trips": len(trips), "trip_album_overlaps": len(ov), "activity_rollups": rolled}


# ---------------------------------------------------------------- orchestration
@contextlib.contextmanager
def _writer():
    import relate
    db = relate.connect(core.personal_store_path())
    try: yield db
    finally: db.close()



def sync(apply: bool = False, limit: int | None = None, log=print) -> dict:
    """Add photos missing from the graph. apply=False only reports what would happen. `limit` caps the number added (testing)."""
    import osxphotos, relate
    t0 = time.time()
    target = core.personal_store_path()
    exists = os.path.exists(target)
    have: set[str] = set()
    if exists:
        ro = relate.connect(target, read_only=True)
        try: have = {r["u"] for r in q(ro, "MATCH (p:Photo) WHERE p.pending IS NULL RETURN p.uuid AS u")}
        finally: ro.close()
    lib = osxphotos.PhotosDB()
    df, pending = scan_library(lib, have)
    if limit: df = df.head(limit)
    report = {"in_graph": len(have), "new": len(df), "pending_no_thumbnail": pending, "applied": False}
    if not apply or not len(df):
        log(f"{report['new']} new photos, {pending} without a local thumbnail yet" + ("" if apply else " (dry run: add --apply)"))
        return report
    emb, ok = embed_images(list(df.img), log=log)
    df = df.iloc[ok].reset_index(drop=True)
    with core.exclusive(), _writer() as db:      # readers (the MCP server) are paused and disconnected during the write phase
        ensure_schema(db, vector=exists)
        report["dropped_unfinished"] = drop_unfinished(db)
        add_photos(db, df, emb)
        if not exists: ensure_schema(db, vector=True)    # first load: build the vector index after the bulk insert
        finish_photos(db)
        link_days(db)
        refresh_albums(db, lib)
        report.update(rebuild_derived(db))
    report.update(applied=True, added=len(df), skipped_unreadable=report["new"] - len(df), seconds=round(time.time() - t0))
    log(f"added {len(df)} photos; {report.get('events')} events, {report.get('trips')} trips in {report['seconds']}s")
    return report


def init(log=print) -> dict:
    target = core.personal_store_path()
    if os.path.exists(target):
        raise SystemExit(f"{target} exists; init refuses to overwrite it (use sync, or delete it yourself to start over)")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    return sync(apply=True, log=log)


def main(argv=None):
    a = list(argv if argv is not None else sys.argv[1:])
    if not a or a[0] not in ("init", "sync"):
        raise SystemExit("usage: python -m photograph.ingest init | sync [--apply] [--limit N]")
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else None
    if a[0] == "init":
        if limit: raise SystemExit("--limit is for testing sync only")
        init()
    else:
        sync(apply="--apply" in a, limit=limit)


if __name__ == "__main__":
    main()
