"""Smart album recommendations derived from graph relationships.

Generic: depends only on a `run(cypher, params) -> list[dict]` callable and on this small schema
    (:Photo {uuid, ts, favorite?})-[:IN_EVENT]->(:Event {id, start, end, n})-[:PART_OF]->(:Trip {name, n_photos})
    (:Photo)-[:IN_ALBUM]->(:Album)    (:Photo)-[:SHOWS]->(:Person {name})    (:Photo)-[:SHOWS_ACTIVITY]->(:Activity {name})
Any other photo library modelled this way gets the same recommenders. Nothing is written to the graph and no
image data is touched; a recommendation is only a title, a reason with numbers, and photo uuids.

Each recommender is a function (run, ctx) -> list[Recommendation] registered under a kind name.
"""
from __future__ import annotations
import datetime as dt
from dataclasses import dataclass, field, asdict
from typing import Callable

Run = Callable[..., list]
KINDS: dict[str, Callable] = {}


@dataclass
class Recommendation:
    kind: str
    title: str
    reason: str                       # human-readable "why", with the numbers behind it
    score: float                      # heuristic, comparable only within one kind
    photos: list[str] = field(default_factory=list)   # uuids, capped
    stats: dict = field(default_factory=dict)         # small scalars only

    def as_dict(self): return asdict(self)


def recommender(kind):
    def deco(fn):
        KINDS[kind] = fn
        return fn
    return deco


@dataclass
class Ctx:
    max_photos: int = 60
    min_photos: int = 20
    person: str | None = None
    today: dt.date | None = None      # "now" = newest photo in the library unless given (keeps results reproducible)


def _d(s: str) -> dt.date: return dt.date.fromisoformat(str(s)[:10])


def _pick(rows: list[dict], cap: int) -> list[str]:
    """Favorites first, then spread the rest evenly over time, so the preview is not just the first burst."""
    rows = sorted(rows, key=lambda r: str(r["ts"]))
    fav = [r["uuid"] for r in rows if r.get("fav")]
    rest = [r["uuid"] for r in rows if not r.get("fav")]
    out = fav[:cap]
    room = cap - len(out)
    if room > 0 and rest:
        step = max(1, len(rest) // room)
        out += rest[::step][:room]
    return out


def _photos_of_events(run: Run, event_ids: list[str], cap: int) -> list[str]:
    if not event_ids: return []
    rs = run("MATCH (p:Photo)-[:IN_EVENT]->(e:Event) WHERE e.id IN $ids "
             "RETURN p.uuid AS uuid, p.ts AS ts, coalesce(p.favorite,false) AS fav", {"ids": event_ids})
    return _pick(rs, cap)


def _events(run: Run) -> list[dict]:
    """One row per event with photo/favorite/album counts and the trip it belongs to."""
    return run(
        "MATCH (p:Photo)-[:IN_EVENT]->(e:Event) "
        "OPTIONAL MATCH (p)-[:IN_ALBUM]->(a:Album) "
        "WITH e, p, count(a) AS na "
        "OPTIONAL MATCH (e)-[:PART_OF]->(t:Trip) "
        "RETURN e.id AS id, e.start AS start, count(p) AS n, t.start AS tstart, t.end AS tend, "
        "sum(CASE WHEN coalesce(p.favorite,false) THEN 1 ELSE 0 END) AS fav, "
        "sum(CASE WHEN na > 0 THEN 1 ELSE 0 END) AS albumed, t.name AS trip")


# 1. Unfinished stories ------------------------------------------------------------------------------------
@recommender("unfinished_stories")
def unfinished_stories(run, ctx):
    """Trips with many photos that (almost) none of which sit in any album."""
    out = []
    rs = run(
        "MATCH (t:Trip) WHERE t.n_photos >= $min "
        "MATCH (e:Event)-[:PART_OF]->(t) MATCH (p:Photo)-[:IN_EVENT]->(e) "
        "OPTIONAL MATCH (p)-[:IN_ALBUM]->(a:Album) WITH t, p, count(a) AS na "
        "RETURN t.name AS trip, t.start AS start, count(p) AS n, "
        "sum(CASE WHEN na > 0 THEN 1 ELSE 0 END) AS albumed", {"min": ctx.min_photos})
    for r in rs:
        cov = r["albumed"] / r["n"]
        if cov > 0.1: continue
        ph = run("MATCH (p:Photo)-[:IN_EVENT]->(:Event)-[:PART_OF]->(:Trip {name:$t}) "
                 "RETURN p.uuid AS uuid, p.ts AS ts, coalesce(p.favorite,false) AS fav", {"t": r["trip"]})
        out.append(Recommendation(
            "unfinished_stories", r["trip"],
            f"{r['n']} photos from this trip, only {r['albumed']} are in any album.",
            r["n"] * (1 - cov), _pick(ph, ctx.max_photos),
            {"photos": r["n"], "in_album": r["albumed"], "start": str(r["start"])[:10]}))
    return out


# 2. Your best summer --------------------------------------------------------------------------------------
@recommender("best_summer")
def best_summer(run, ctx):
    """Jun-Aug events across years. One recommendation per standout summer plus one multi-year highlight reel."""
    by_year: dict[int, list[dict]] = {}
    for e in _events(run):
        d = _d(e["start"])
        if 6 <= d.month <= 8: by_year.setdefault(d.year, []).append(e)
    out, scored = [], []
    for y, es in by_year.items():
        n = sum(e["n"] for e in es)
        if n < ctx.min_photos: continue
        trips = {e["trip"] for e in es if e["trip"]}
        fav = sum(e["fav"] for e in es)
        score = n + 10 * fav + 40 * len(trips)
        scored.append((score, y, es, n, fav, trips))
    scored.sort(reverse=True)
    for score, y, es, n, fav, trips in scored[:2]:
        out.append(Recommendation(
            "best_summer", f"Summer {y}", f"{n} photos across {len(es)} events in June-August, "
            f"{len(trips)} trips, {fav} favorites.", float(score),
            _photos_of_events(run, [e["id"] for e in es], ctx.max_photos),
            {"year": y, "photos": n, "events": len(es), "trips": len(trips)}))
    if len(scored) >= 3:   # the multi-year reel: the biggest event from each summer
        ids = [max(es, key=lambda e: e["n"])["id"] for _, _, es, *_ in scored]
        years = sorted(y for _, y, *_ in scored)
        out.append(Recommendation(
            "best_summer", f"Summers {years[0]}-{years[-1]}", f"The highlight of each of {len(scored)} summers.",
            float(sum(s for s, *_ in scored)) / len(scored),
            _photos_of_events(run, ids, ctx.max_photos), {"summers": len(scored)}))
    return out


# 3. People who belong together ----------------------------------------------------------------------------
@recommender("people_together")
def people_together(run, ctx):
    """Pairs and triples that appear in the same photos often. Photos spread over several events (not one burst)."""
    out = []
    groups = run(
        "MATCH (p:Photo)-[:SHOWS]->(a:Person), (p)-[:SHOWS]->(b:Person) WHERE a.name < b.name "
        "RETURN a.name AS a, b.name AS b, null AS c, count(p) AS n")
    groups += run(
        "MATCH (p:Photo)-[:SHOWS]->(a:Person), (p)-[:SHOWS]->(b:Person), (p)-[:SHOWS]->(c:Person) "
        "WHERE a.name < b.name AND b.name < c.name RETURN a.name AS a, b.name AS b, c.name AS c, count(p) AS n")
    for g in sorted(groups, key=lambda g: -g["n"]):
        if g["n"] < ctx.min_photos: continue
        names = [x for x in (g["a"], g["b"], g["c"]) if x]
        if ctx.person and ctx.person not in names: continue
        ph = run("MATCH (p:Photo) WHERE ALL(n IN $names WHERE (p)-[:SHOWS]->(:Person {name:n})) "
                 "RETURN p.uuid AS uuid, p.ts AS ts, coalesce(p.favorite,false) AS fav", {"names": names})
        title = ", ".join(names[:-1]) + " & " + names[-1] if len(names) > 1 else names[0]
        years = sorted({str(r["ts"])[:4] for r in ph})
        out.append(Recommendation(
            "people_together", f"{title} together", f"{g['n']} photos with all of them, "
            f"{years[0]}-{years[-1]}.", float(g["n"]) * (1.3 if len(names) == 3 else 1.0),
            _pick(ph, ctx.max_photos), {"photos": g["n"], "people": len(names)}))
    return out


# 4. People I haven't seen in a while ----------------------------------------------------------------------
@recommender("reconnect")
def reconnect(run, ctx):
    """Frequently photographed people whose newest photo is much older than the library's newest."""
    rs = run("MATCH (p:Photo)-[:SHOWS]->(x:Person) RETURN x.name AS name, count(p) AS n, max(p.ts) AS last")
    newest = ctx.today or max(_d(r["last"]) for r in rs) if rs else None
    out = []
    for r in rs:
        if r["n"] < ctx.min_photos * 2 or (ctx.person and r["name"] != ctx.person): continue
        gap = (newest - _d(r["last"])).days
        if gap < 365: continue
        ph = run("MATCH (p:Photo)-[:SHOWS]->(:Person {name:$n}) "
                 "RETURN p.uuid AS uuid, p.ts AS ts, coalesce(p.favorite,false) AS fav", {"n": r["name"]})
        out.append(Recommendation(
            "reconnect", f"Time to catch up with {r['name']}",
            f"{r['n']} photos together, but the last one is {gap // 30} months old.",
            gap / 365 * min(r["n"], 500) ** 0.5, _pick(ph, ctx.max_photos),
            {"photos": r["n"], "months_since_last": gap // 30, "last": str(r["last"])[:10]}))
    return out


# 5. Best moments with <person> -----------------------------------------------------------------------------
@recommender("best_moments_with")
def best_moments_with(run, ctx):
    """Only for a given person: their strongest events (many photos, favorites, a trip)."""
    if not ctx.person: return []
    rs = run("MATCH (p:Photo)-[:SHOWS]->(:Person {name:$n}), (p)-[:IN_EVENT]->(e:Event) "
             "RETURN e.id AS id, count(p) AS k", {"n": ctx.person})
    if not rs: return []
    top = sorted(rs, key=lambda r: -r["k"])[:12]
    ph = run("MATCH (p:Photo)-[:SHOWS]->(:Person {name:$n}), (p)-[:IN_EVENT]->(e:Event) WHERE e.id IN $ids "
             "RETURN p.uuid AS uuid, p.ts AS ts, coalesce(p.favorite,false) AS fav",
             {"n": ctx.person, "ids": [r["id"] for r in top]})
    return [Recommendation(
        "best_moments_with", f"Your best moments with {ctx.person}",
        f"The {len(top)} events where {ctx.person} appears most (up to {top[0]['k']} photos each).",
        float(sum(r["k"] for r in top)), _pick(ph, ctx.max_photos), {"events": len(top)})]


# 6. Most memorable weekends -------------------------------------------------------------------------------
MAX_WEEKEND_TRIP_DAYS = 4   # events inside a longer trip are travel days, not "weekends"
PER_YEAR = 2                # spread the list over time


def _trip_days(e) -> int:
    return (_d(e["tend"]) - _d(e["tstart"])).days + 1 if e.get("trip") and e.get("tstart") and e.get("tend") else 0


@recommender("memorable_weekends")
def memorable_weekends(run, ctx):
    """Saturday/Sunday pairs, outside long trips. sqrt(photos) keeps one mega-occasion from winning on volume;
    event count and favorites add capped bonuses for variety. At most PER_YEAR per year."""
    wk: dict[dt.date, list[dict]] = {}
    for e in _events(run):
        d = _d(e["start"])
        if d.weekday() < 5 or _trip_days(e) > MAX_WEEKEND_TRIP_DAYS: continue
        sat = d if d.weekday() == 5 else d - dt.timedelta(days=1)
        wk.setdefault(sat, []).append(e)
    scored = []
    for sat, es in wk.items():
        n = sum(e["n"] for e in es)
        if n < ctx.min_photos: continue
        fav, ev = sum(e["fav"] for e in es), len(es)
        scored.append((n ** 0.5 + 5 * min(fav, 5) + 8 * min(ev, 4), sat, es, n))
    scored.sort(key=lambda x: -x[0])
    out, per_year = [], {}
    for score, sat, es, n in scored:
        if per_year.get(sat.year, 0) >= PER_YEAR: continue
        per_year[sat.year] = per_year.get(sat.year, 0) + 1
        trip = next((e["trip"] for e in es if e["trip"]), None)
        out.append(Recommendation(
            "memorable_weekends", f"Weekend of {sat.isoformat()}",
            f"#{len(out) + 1}: {n} photos in {len(es)} events" + (f", a short trip ('{trip}')" if trip else "") + ".",
            float(score), _photos_of_events(run, [e["id"] for e in es], ctx.max_photos),
            {"rank": len(out) + 1, "photos": n, "events": len(es)}))
    return out


# 7. Similar experiences ------------------------------------------------------------------------------------
@recommender("similar_experiences")
def similar_experiences(run, ctx):
    """The same activity across several different trips, i.e. one theme connecting separate stories."""
    rs = run("MATCH (p:Photo)-[:SHOWS_ACTIVITY]->(a:Activity), (p)-[:IN_EVENT]->(:Event)-[:PART_OF]->(t:Trip) "
             "RETURN a.name AS act, count(DISTINCT t) AS trips, count(p) AS n")
    out = []
    for r in rs:
        if r["trips"] < 3 or r["n"] < ctx.min_photos: continue
        ph = run("MATCH (p:Photo)-[:SHOWS_ACTIVITY]->(:Activity {name:$a}), (p)-[:IN_EVENT]->(:Event)-[:PART_OF]->(t:Trip) "
                 "RETURN p.uuid AS uuid, p.ts AS ts, coalesce(p.favorite,false) AS fav, t.name AS trip", {"a": r["act"]})
        per: dict[str, list[dict]] = {}
        for x in ph: per.setdefault(x["trip"], []).append(x)
        mix = [row for t in per.values() for row in sorted(t, key=lambda x: str(x["ts"]))[:max(1, ctx.max_photos // len(per))]]
        out.append(Recommendation(
            "similar_experiences", f"{r['act'].title()} across trips",
            f"{r['n']} {r['act']} photos in {r['trips']} different trips.",
            r["trips"] * r["n"] ** 0.5, _pick(mix, ctx.max_photos), {"photos": r["n"], "trips": r["trips"]}))
    return out


# 8. Hidden gems -------------------------------------------------------------------------------------------
@recommender("hidden_gems")
def hidden_gems(run, ctx):
    """Favorites you marked yourself but never put in an album. (No view history exists, so 'revisited' = albumed.)"""
    ph = run("MATCH (p:Photo) WHERE coalesce(p.favorite,false) AND NOT (p)-[:IN_ALBUM]->(:Album) "
             "RETURN p.uuid AS uuid, p.ts AS ts, true AS fav")
    if len(ph) < 5: return []
    years = sorted({str(r["ts"])[:4] for r in ph})
    return [Recommendation(
        "hidden_gems", "Favorites that never made it into an album",
        f"{len(ph)} photos you hearted, from {years[0]} to {years[-1]}, not in any album.",
        float(len(ph)), _pick(ph, ctx.max_photos), {"photos": len(ph)})]


def recommend(run: Run, kinds: list[str] | None = None, person: str | None = None, limit: int = 5,
              max_photos: int = 60, min_photos: int = 20, today: dt.date | None = None) -> list[Recommendation]:
    """Run the selected recommenders (all by default); at most `limit` per kind, best first."""
    ctx = Ctx(max_photos=max_photos, min_photos=min_photos, person=person, today=today)
    out: list[Recommendation] = []
    for k in (kinds or list(KINDS)):
        if k not in KINDS: raise ValueError(f"unknown kind {k!r}; choose from {sorted(KINDS)}")
        out += sorted(KINDS[k](run, ctx), key=lambda r: -r.score)[:limit]
    return out
