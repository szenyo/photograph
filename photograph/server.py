"""MCP server (stdio): ask about your photo library. Metadata only: no image bytes or file paths ever reach the model.
Viewing happens locally via show_in_photos (opens a page in your browser; the model only learns how many were opened)."""
import base64, io, os, subprocess, tempfile
from mcp.server.fastmcp import FastMCP
import threading
from . import core, recommend as rec, export, ingest

INSTRUCTIONS = """PhotoGraph: tools over the user's LOCAL Apple Photos graph. The rules:
1. Call library_info first: it says which library is open ('demo' = fictional, 'mine' = the user's own). Switch only when asked (select_library).
2. Never try to read photo files or look at images. To let the user SEE photos call show_in_photos(uuids, title): it opens a page in THEIR browser and you only learn a count. Always pass a short title: the user's request rewritten as a heading, in the user's language.
3. search_photos: translate the request to a SHORT ENGLISH noun phrase ('attic with wooden beams'), use the filters (year, country, trip, person, album, activity) instead of extra words, and read `strength`: say when matches are only 'possible' or 'weak'. Activity tags are automatic (about 83-93% precise).
4. For where/when/which-trips/which-countries questions prefer countries_visited, list_trips, trip_activities, places_visited and on_this_day over many searches.
5. For album ideas use recommend_albums and preview with show_in_photos.
6. WRITES NEED A YES: create_album_from_recommendation and sync_library change the user's data. Call them first without confirm, report the album name and photo count, and set confirm=True only after the user agrees. Never on your own initiative.
7. COORDINATES ARE SENSITIVE: photo_coordinates returns exact GPS. Use it only when the city name is not enough (which stadium or restaurant), for as few photos as possible, say that you are using location data, and do not repeat coordinates unless asked. Name only what you are sure of and say when it is your guess.
8. About a third of photos have no GPS; they are placed through their event, so a country can occasionally be wrong for a stray photo."""

mcp = FastMCP("photograph", instructions=INSTRUCTIONS)

# Privacy allowlist: any key not listed here is dropped before a result is returned to the model.
ALLOWED = {"uuid", "date", "place", "trip", "country", "score", "labels", "photos", "start", "end", "years",
           "persons", "year", "same_day_photos", "name", "z", "label_match", "matched_labels", "strength", "album", "albums", "favorite", "size", "jaccard", "store", "albums_count", "events", "activities", "kind", "headline", "reason", "uuids", "lat", "lon"}
# lat/lon are allowed, but only the photo_coordinates tool selects them: no other query returns coordinates.
COORD = {"lat", "lon"}
# Confidence = agreement of two independent local signals, not a calibrated probability:
# z = std-devs above the library-wide mean CLIP similarity for the query; label_match = a photo carries an Apple label
# semantically matching the query. A very high z with no label support is only "possible" (CLIP can be fooled by odd prompts).
def strength(z, label_match=False):
    if label_match and z >= 3.0: return "strong"
    if z >= 4.5: return "possible"
    return "weak"

def safe(rows):
    out = []
    for r in rows:
        r = dict(r)
        if "ts" in r: r["date"] = str(r.pop("ts"))[:10]
        if "z" in r: r["strength"] = strength(r["z"], r.get("label_match", False))
        r.pop("rank", None)
        out.append({k: (round(v, 6 if k in COORD else 3) if isinstance(v, float) else v) for k, v in r.items() if k in ALLOWED})
    for r in out:
        for v in r.values():
            assert not isinstance(v, (bytes, bytearray)), "binary data must never be returned"
    return out

def _labels(uuids, n=5):
    got = core.rows("UNWIND $u AS id MATCH (:Photo {uuid:id})-[:DEPICTS]->(l:Label) "
                    "RETURN id AS uuid, collect(l.name)[..$n] AS labels", {"u": list(uuids), "n": n})
    return {g["uuid"]: g["labels"] for g in got}

RANK = {"weak": 0, "possible": 1, "strong": 2}

@mcp.tool()
def library_info() -> dict:
    """Which photo library this server has open (counts only): 'demo' (shipped synthetic photos) or 'mine' (the user's own),
    plus photos, albums, trips, places. Call it first if results look too small or odd."""
    one = lambda q: core.rows(q)[0]["n"]
    return {"library": core.LIBRARY, "available": sorted(core.libraries()), "photos": one("MATCH (p:Photo) RETURN count(p) AS n"),
            "albums": one("MATCH (a:Album) RETURN count(a) AS n"), "trips": one("MATCH (t:Trip) RETURN count(t) AS n"), "events": one("MATCH (e:Event) RETURN count(e) AS n"),
            "places": one("MATCH (p:Place) RETURN count(p) AS n")}


@mcp.tool()
def select_library(name: str) -> dict:
    """Switch between the shipped synthetic 'demo' library and the user's own 'mine'. Only libraries that exist are accepted
    (see 'available' in library_info). Switch only when the user asks. The demo is read-only: no sync and no album creation."""
    if _sync.get("state") == "running": return {"error": "a sync is running; try again when it is done"}
    try: core.use(name)
    except ValueError as e: return {"error": str(e)}
    return library_info()


@mcp.tool()
def search_photos(query: str, k: int = 10, year: int | None = None, country: str | None = None,
                  trip: str | None = None, person: str | None = None, album: str | None = None, activity: str | None = None, sort: str = "relevance",
                  min_strength: str = "weak") -> list[dict]:
    """Semantic photo search computed locally with multilingual CLIP, fused with Apple's labels, optionally narrowed by graph
    filters: year, country, trip name (see list_trips), a person's name, an album name (see list_albums) or an activity (see list_activities).
    PREFER SHORT ENGLISH queries: other languages work for common words but score lower for rarer ones, so translate the user's
    request to a short English noun phrase ('attic with wooden beams', 'fireplace') and drop filler words like 'show me the pictures where'.
    sort: 'relevance' (default), or 'newest' / 'oldest' to answer 'when was I LAST/FIRST ...': it gathers up to 1000 candidates,
    drops those below min_strength ('weak' | 'possible' | 'strong'), then orders by date.
    Each result has uuid, date, place, trip, labels, z (similarity vs the whole library) and strength.
    strength 'strong' = CLIP and an Apple label agree. Generic queries ('people') rarely reach 'strong'. No images returned."""
    k = min(max(k, 1), 50)
    pool = 1000 if sort in ("newest", "oldest") else k
    r = safe(core.search(query, pool, year, country, trip, person, album, activity))
    r = [x for x in r if RANK[x["strength"]] >= RANK.get(min_strength, 0)]
    if sort == "newest": r.sort(key=lambda x: x["date"], reverse=True)
    elif sort == "oldest": r.sort(key=lambda x: x["date"])
    r = r[:k]
    lab = _labels([x["uuid"] for x in r])
    for x in r: x["labels"] = lab.get(x["uuid"], [])
    return r

@mcp.tool()
def list_trips(limit: int = 15) -> list[dict]:
    """Detected trips, biggest first: runs of events away from the places the user regularly photographs (>=5 different years),
    with start/end dates and, when one of the user's own albums covers (nearly) the same photos, that album's name and
    the overlap (jaccard, 1.0 = identical). A trip name is a valid `trip` filter for search_photos."""
    return safe(core.rows("MATCH (t:Trip) OPTIONAL MATCH (t)-[o:OVERLAPS]->(a:Album) WITH t, a, o ORDER BY o.jaccard DESC "
                          "WITH t, collect(a.name)[0] AS album, max(o.jaccard) AS jaccard "
                          "RETURN t.name AS name, t.n_photos AS photos, t.start AS start, t.end AS end, album, jaccard "
                          "ORDER BY photos DESC LIMIT $n", {"n": min(limit, 100)}))

@mcp.tool()
def on_this_day(month_day: str, limit: int = 30) -> list[dict]:
    """Photos taken on a calendar day in any year ('MM-DD', e.g. '12-24'): one row per date with the number of photos."""
    import re
    if not re.fullmatch(r"\d\d-\d\d", month_day): return [{"error": "use MM-DD, e.g. 12-24"}]
    return safe([{"ts": r["date"], "photos": r["photos"]} for r in core.rows(
        "MATCH (d:Day {md:$md})<-[:ON_DAY]-(p:Photo) RETURN d.date AS date, count(p) AS photos ORDER BY date LIMIT $n",
        {"md": month_day, "n": min(limit, 100)})])

@mcp.tool()
def list_activities() -> list[dict]:
    """Activities tagged locally on photos (e.g. baseball, wedding, sailing) with the number of photos. Only activities whose
    tagging was human-checked on a sample are included. Use a name as the `activity` filter of search_photos."""
    return safe(core.rows("MATCH (a:Activity) OPTIONAL MATCH (:Photo)-[s:SHOWS_ACTIVITY]->(a) RETURN a.name AS name, count(s) AS photos ORDER BY photos DESC"))

@mcp.tool()
def trip_activities(trip: str) -> list[dict]:
    """What the user mainly did on one trip: activities that cover >=30% of at least one event of that trip (needs >=3 photos),
    with the number of photos. Use a trip name from list_trips."""
    return safe(core.rows("MATCH (:Trip {name:$t})<-[:PART_OF]-(e:Event)-[h:HAS_ACTIVITY]->(a:Activity) "
                          "RETURN a.name AS name, sum(h.n) AS photos, count(e) AS events ORDER BY photos DESC LIMIT 15", {"t": trip}))

@mcp.tool()
def list_albums(limit: int = 30, min_size: int = 5) -> list[dict]:
    """The user's own Photos albums (name and number of photos), biggest first. Use an album name as the `album` filter of
    search_photos. Photo titles/captions are never returned."""
    return safe(core.rows("MATCH (a:Album) WHERE a.size >= $m RETURN a.name AS name, a.size AS size ORDER BY a.size DESC LIMIT $n",
                          {"m": int(min_size), "n": min(limit, 200)}))

@mcp.tool()
def places_visited(min_years: int = 3, limit: int = 15) -> list[dict]:
    """Places photographed in at least `min_years` different years (recurring places), with photo counts."""
    return safe(core.rows("MATCH (p:Photo)-[:TAKEN_IN]->(pl:Place) WITH pl, collect(DISTINCT p.year) AS ys, count(p) AS n "
                          "WHERE size(ys) >= $m RETURN pl.name AS place, size(ys) AS years, n AS photos "
                          "ORDER BY years DESC, photos DESC LIMIT $n", {"m": int(min_years), "n": min(limit, 100)}))

@mcp.tool()
def photo_coordinates(uuids: list[str]) -> list[dict]:
    """Exact GPS coordinates (lat, lon, about 0.1 m) of up to 50 photos, so you can enrich them: identify a stadium, restaurant, landmark or
    neighbourhood from where it was taken. Photos without GPS are left out. The user knowingly allows these coordinates to reach you, but
    they are sensitive (a cluster is someone's home): call this ONLY when the question needs more than the city name, ask for as few
    photos as you can, and do not repeat coordinates in your answer unless the user asks. Returns uuid, lat, lon, date, place."""
    ids = list(uuids)[:50]
    return safe(core.rows("UNWIND $u AS id MATCH (p:Photo {uuid:id}) WHERE p.lat = p.lat AND p.lon = p.lon "
                          "OPTIONAL MATCH (p)-[:TAKEN_IN]->(pl:Place) RETURN id AS uuid, p.lat AS lat, p.lon AS lon, p.ts AS ts, pl.name AS place",
                          {"u": ids}))

@mcp.tool()
def photo_context(uuid: str) -> dict:
    """Graph context of one photo: date, place, country, trip, people, labels, photos taken the same day."""
    r = core.rows("MATCH (p:Photo {uuid:$u}) OPTIONAL MATCH (p)-[:TAKEN_IN]->(pl:Place) "
                  "OPTIONAL MATCH (pl)-[:IN_COUNTRY]->(c:Country) OPTIONAL MATCH (p)-[:IN_EVENT]->(:Event)-[:PART_OF]->(t:Trip) "
                  "RETURN p.ts AS ts, p.year AS year, pl.name AS place, c.name AS country, t.name AS trip", {"u": uuid})
    if not r: return {"error": "unknown uuid"}
    out = safe(r)[0]
    out["persons"] = [x["n"] for x in core.rows("MATCH (:Photo {uuid:$u})-[:SHOWS]->(x:Person) RETURN x.name AS n", {"u": uuid})]
    out["labels"] = _labels([uuid], 12).get(uuid, [])
    out["albums"] = [x["n"] for x in core.rows("MATCH (:Photo {uuid:$u})-[:IN_ALBUM]->(a:Album) RETURN a.name AS n LIMIT 10", {"u": uuid})]
    out["activities"] = [x["n"] for x in core.rows("MATCH (:Photo {uuid:$u})-[:SHOWS_ACTIVITY]->(a:Activity) RETURN a.name AS n", {"u": uuid})]
    out["favorite"] = bool(core.rows("MATCH (p:Photo {uuid:$u}) RETURN p.favorite = true AS f", {"u": uuid})[0]["f"])
    out["same_day_photos"] = core.rows("MATCH (p:Photo {uuid:$u}) MATCH (q:Photo) WHERE substring(q.ts,0,10) = substring(p.ts,0,10) "
                                      "RETURN count(q) AS n", {"u": uuid})[0]["n"]
    return out

_PHOTOSDB = None


def _thumb_paths(uuids):
    """uuid -> local thumbnail path. Fast path: the legacy parquet index; otherwise ask the Photos library (loaded once, ~30 s)."""
    global _PHOTOSDB
    if os.path.exists(core.photos_index()):
        import pandas as pd
        m = pd.read_parquet(core.photos_index()).set_index("uuid").img.to_dict()
        return {u: m[u] for u in uuids if u in m}
    import osxphotos
    if _PHOTOSDB is None: _PHOTOSDB = osxphotos.PhotosDB()
    out = {}
    for u in uuids:
        p = _PHOTOSDB.get_photo(u)
        d = [x for x in ((p.path_derivatives or []) if p else []) if os.path.exists(x)]
        if d: out[u] = max(d, key=os.path.getsize)
    return out


def _photo_meta(uuids) -> dict:
    """uuid -> date/place/trip/activity for the local results page (shown to the user only, never returned to the model)."""
    rs = core.rows("UNWIND $u AS id MATCH (p:Photo {uuid:id}) OPTIONAL MATCH (p)-[:TAKEN_IN]->(pl:Place) "
                   "OPTIONAL MATCH (p)-[:IN_EVENT]->(:Event)-[:PART_OF]->(t:Trip) OPTIONAL MATCH (p)-[:SHOWS_ACTIVITY]->(a:Activity) "
                   "RETURN id AS uuid, p.ts AS date, pl.name AS place, t.name AS trip, a.name AS activity", {"u": list(uuids)})
    return {r["uuid"]: r for r in rs}


@mcp.tool()
def show_in_photos(uuids: list[str], title: str = "") -> dict:
    """Show photos to the USER, locally: opens a PhotoGraph page in the user's browser (grid, captions, enlarge with arrow keys). The demo
    library has no images, so it shows one metadata card per photo. The model never receives the images, only the number opened.
    title: a short heading for the page, the user's request rewritten as a title in the user's language
    (for example "Where I photographed my steak"). One line, at most 90 characters."""
    from . import page, opener
    ids = list(uuids)[:48]
    meta = _photo_meta(ids)
    items = []
    if core.LIBRARY == "demo":
        items = [{**meta[u]} for u in ids if u in meta]
    else:
        from PIL import Image
        paths = _thumb_paths(ids)
        for u in ids:
            if u not in paths: continue
            im = Image.open(paths[u]).convert("RGB"); im.thumbnail((900, 900))
            b = io.BytesIO(); im.save(b, "JPEG", quality=82)
            items.append({**meta.get(u, {}), "uuid": u, "src": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()})
    f = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8")
    f.write(page.render(items, core.LIBRARY, title, None if core.LIBRARY == "demo" else opener.register({i["uuid"] for i in items}))); f.close()
    subprocess.run(["open", f.name], check=False)
    return {"opened_locally": len(items)}

def _warm():  # load model, labels and store in the background so the first real call isn't a 40 s cold start
    try:
        core.matched_labels(core.embed("warm up")); core.rows("MATCH (p:Photo) RETURN p.uuid LIMIT 1")
    except Exception:
        pass

@mcp.tool()
def recommend_albums(kind: str = "", person: str = "", limit: int = 3, max_photos: int = 40) -> list[dict]:
    """Suggest albums the user does not have yet, derived from graph relationships (trips, events, people, activities,
    favorites, albums). kind is one of: unfinished_stories (trips with almost nothing in albums), best_summer,
    people_together, reconnect (people not photographed for a year+), best_moments_with (needs person),
    memorable_weekends, similar_experiences (one activity across several trips), hidden_gems (favorites in no album).
    Empty kind = all kinds. Each suggestion has a headline, a reason with numbers, and photo uuids you can pass to
    show_in_photos so the user can look at it locally. Nothing is created; the user decides."""
    kinds = [kind] if kind else None
    if kind and kind not in rec.KINDS: return [{"reason": f"unknown kind; choose from {sorted(rec.KINDS)}"}]
    out = []
    for r in rec.recommend(core.rows, kinds=kinds, person=person or None, limit=min(max(limit, 1), 10),
                           max_photos=min(max(max_photos, 1), 100)):
        out.append({"kind": r.kind, "headline": r.title, "reason": r.reason, "score": round(r.score, 1), "uuids": r.photos})
    return safe(out)


@mcp.tool()
def create_album_from_recommendation(kind: str, headline: str, confirm: bool = False) -> dict:
    """Turn one recommend_albums suggestion into a real album in the Photos app (named 'PhotoGraph: <headline>', all its photos).
    This changes the user's Photos library, so it only simulates (counts) unless confirm=True; call it once without confirm,
    tell the user the album name and photo count, and set confirm=True only after they agree. Refuses if the album exists."""
    if core.LIBRARY != "mine": return {"ok": False, "error": "the demo library is read-only: its photos do not exist in the Photos app"}
    return export.create_album(core.rows, kind, headline, dry_run=not confirm)

@mcp.tool()
def countries_visited(activity: str = "") -> list[dict]:
    """Countries with photo counts and first/last year, optionally only photos showing one activity (see list_activities,
    e.g. 'baseball'). A photo's country is its own GPS country, else the majority country of its event, so photos without
    GPS still count. Treat countries with only a few photos as possibly a transit stop or a tagging error."""
    act = "MATCH (p)-[:SHOWS_ACTIVITY]->(:Activity {name:$a}) " if activity else ""
    return safe(core.rows("MATCH (p:Photo) " + act + "OPTIONAL MATCH (p)-[:TAKEN_IN]->(:Place)-[:IN_COUNTRY]->(c1:Country) "
                          "OPTIONAL MATCH (p)-[:IN_EVENT]->(:Event)-[:IN_COUNTRY]->(c2:Country) "
                          "WITH p, coalesce(c1, c2) AS c WHERE c IS NOT NULL "
                          "RETURN c.name AS country, count(p) AS photos, min(p.year) AS start, max(p.year) AS end "
                          "ORDER BY photos DESC", {"a": activity}))

_sync = {"state": "idle", "progress": ""}
_sync_lock = threading.Lock()
_SYNC_KEYS = ("in_graph", "new", "pending_no_thumbnail", "added", "skipped_unreadable", "events", "trips", "seconds")


def _sync_work():
    try:
        r = ingest.sync(apply=True, log=lambda m: _sync.update(progress=str(m)))
        _sync.update(state="done", result={k: r[k] for k in _SYNC_KEYS if k in r})
    except BaseException as e:      # details stay in the server's stderr; the model only gets the error class
        import traceback; traceback.print_exc()
        _sync.update(state="failed", error=type(e).__name__)


@mcp.tool()
def sync_library(confirm: bool = False) -> dict:
    """Pick up photos added to the Photos app since the graph was built (macOS, local only). Without confirm it only counts
    how many new photos there are (takes ~40 s). With confirm=True it embeds and adds them in the background (reads wait
    briefly while the graph is written); poll sync_status. Tell the user how many photos will be added and get their yes
    before using confirm=True. Deleted or edited photos are not handled. Run `python -m photograph.ingest init` once first."""
    with _sync_lock:
        if _sync["state"] == "running": return {"state": "running", "progress": _sync["progress"]}
        if core.LIBRARY != "mine": return {"state": "read_only", "hint": "sync works on your own library only; select_library('mine') first (run `python -m photograph.ingest init` if you have none)"}
        if not confirm:
            try:
                r = ingest.sync(apply=False, log=lambda m: None)
            except BaseException as e:
                return {"state": "failed", "error": type(e).__name__}
            return {"state": "dry_run", **{k: r[k] for k in _SYNC_KEYS if k in r}}
        _sync.clear(); _sync.update(state="running", progress="starting")
        threading.Thread(target=_sync_work, daemon=True, name="photograph-sync").start()
        return {"state": "running"}


@mcp.tool()
def sync_status() -> dict:
    """State of the last sync_library run: idle, running (with progress), done (with counts) or failed."""
    return {k: v for k, v in _sync.items() if k in ("state", "progress", "result", "error")}


if __name__ == "__main__":
    import threading
    threading.Thread(target=_warm, daemon=True).start()
    mcp.run()

