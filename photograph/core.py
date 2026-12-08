"""Local core: multilingual CLIP text embedding + read-only Relate queries. Nothing here sends your photos anywhere; the only
network use is the one-time download of the CLIP weights (skipped once they are cached)."""
import os, functools, threading, pathlib, contextlib, concurrent.futures, relate

ROOT = pathlib.Path(__file__).resolve().parent.parent          # project root, independent of the caller's cwd


def _weights_cached() -> bool:
    hub = pathlib.Path(os.environ.get("HF_HUB_CACHE") or pathlib.Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")
    return (hub / "models--laion--CLIP-ViT-B-32-xlm-roberta-base-laion5B-s13B-b90k").exists() and any(hub.glob("models--*xlm-roberta-base"))


# Once the weights are cached, forbid any Hugging Face network access. On a fresh machine the first query downloads them (about 1-2 GB).
if os.environ.get("PHOTOGRAPH_OFFLINE", "auto") == "1" or (os.environ.get("PHOTOGRAPH_OFFLINE", "auto") == "auto" and _weights_cached()):
    for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[_k] = "1"

# ---- libraries: the shipped synthetic demo, and the user's own store ("mine") ----
DEMO_STORE = str(ROOT / "demo/photograph-demo.rl")


def _abs(p: str) -> str: return p if os.path.isabs(p) else str(ROOT / p)


def personal_store_path() -> str:
    """Where the user's own store lives (or will be created by `init`)."""
    if os.environ.get("PHOTOGRAPH_STORE"): return _abs(os.environ["PHOTOGRAPH_STORE"])
    full = ROOT / "data/full/photograph.rl"
    return str(full if full.exists() else ROOT / "data/photograph.rl")


def libraries() -> dict[str, str]:
    """Libraries that exist on disk: name -> store path."""
    out = {}
    if os.path.exists(DEMO_STORE): out["demo"] = DEMO_STORE
    if os.path.exists(personal_store_path()): out["mine"] = personal_store_path()
    return out


def _initial() -> tuple[str, str]:
    libs, want = libraries(), os.environ.get("PHOTOGRAPH_LIBRARY")
    if os.environ.get("PHOTOGRAPH_STORE") and want is None: want = "mine"
    if want in libs: return want, libs[want]
    if want: raise SystemExit(f"library {want!r} not found; available: {sorted(libs) or 'none (run `python -m photograph.demo` or `python -m photograph.ingest init`)'}")
    name = "mine" if "mine" in libs else "demo"            # your own library wins when it exists; judges without one get the demo
    return name, libs.get(name, personal_store_path())


LIBRARY, STORE = _initial()


def photos_index() -> str:
    """Legacy thumbnail index next to the active store (optional; written by the old scripts, not by `init`)."""
    return _abs(os.environ.get("PHOTOGRAPH_PHOTOS") or str(pathlib.Path(STORE).parent / "photos.parquet"))
MODEL, PRETRAINED = "xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"
LABEL_BOOST = float(os.environ.get("PHOTOGRAPH_LABEL_BOOST", "0"))  # z-units added to photos whose Apple label matches the query.
# Default 0: side-by-side on the full library showed ranking was almost the same with it, and a vocabulary hole
# (no "Church" label -> "Auditorium") can promote wrong photos. The label match still feeds the `strength` confidence.
LABEL_MARGIN = 0.05      # a label counts as matching if its text similarity is within this of the best label's

# All reads run on ONE dedicated thread that owns the only read-only connection (Relate connections are thread-affine, and
# a writer cannot open the store while any reader is open). exclusive() lets a sync close that connection, write, and let the
# next read reconnect. Reads wait while a writer holds the gate.
_tls = threading.local()
_gate = threading.Lock()
_exec = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="relate-reader")


def _db():
    if getattr(_tls, "db", None) is None:
        _tls.db = relate.connect(STORE, read_only=True)
    return _tls.db


def _close():
    if getattr(_tls, "db", None) is not None:
        _tls.db.close(); _tls.db = None


def use(name: str) -> str:
    """Switch the active library ('demo' or 'mine'); reads after this call hit the new store."""
    global LIBRARY, STORE
    libs = libraries()
    if name not in libs: raise ValueError(f"unknown library {name!r}; available: {sorted(libs)}")
    with _gate:
        _exec.submit(_close).result()
        LIBRARY, STORE = name, libs[name]
        _labels.cache_clear()
    return name


@contextlib.contextmanager
def exclusive():
    """Hold off all reads and close the reader connection, so a writer can open the store. Reads resume afterwards."""
    with _gate:
        _exec.submit(_close).result()
        try:
            yield
        finally:
            _labels.cache_clear()


@functools.lru_cache(1)
def _clip_full():
    import open_clip
    m, _, pre = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED); m.eval()
    return m, open_clip.get_tokenizer(MODEL), pre

def _clip():
    m, tok, _ = _clip_full()
    return m, tok

def embed_many(texts: list[str]):
    import torch
    m, tok = _clip(); out = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            out.append(torch.nn.functional.normalize(m.encode_text(tok(texts[i:i + 256])), dim=-1))
    return torch.cat(out)

def embed(text: str) -> list[float]:
    return embed_many([text])[0].tolist()

def _rows(q, params, n):
    return [r.data() for r in _db().execute(q, params or {}).fetch(n)]


def rows(q: str, params: dict | None = None, n: int = 100_000) -> list[dict]:
    with _gate:
        return _exec.submit(_rows, q, params, n).result()

@functools.lru_cache(1)
def _labels():
    names = [r["n"] for r in rows("MATCH (l:Label) RETURN l.name AS n")]
    return names, embed_many(names)

def matched_labels(qvec: list[float], n: int = 3) -> list[str]:
    """Apple labels whose names are semantically closest to the query (local CLIP text encoder)."""
    import torch
    names, L = _labels()
    sims = L @ torch.tensor(qvec)
    top = torch.topk(sims, min(n, len(names)))
    best = float(top.values[0])
    return [names[i] for i, v in zip(top.indices.tolist(), top.values.tolist()) if v >= best - LABEL_MARGIN]

def library_stats(qvec: list[float]) -> tuple[float, float]:
    """Mean and sd of the query's similarity over the WHOLE library, so scores become comparable z-scores."""
    r = rows("MATCH (p:Photo) WITH vector.similarity.cosine(p.embedding, $v) AS s "
             "RETURN avg(s) AS m, avg(s * s) AS m2", {"v": qvec})[0]
    return r["m"], max((r["m2"] - r["m"] ** 2) ** 0.5, 1e-6)

# fixed templates; only parameter values vary
FILTERS = {
    # a photo's own GPS country, else the majority country of its event (covers photos without GPS)
    "country": "MATCH (node) WHERE (node)-[:TAKEN_IN]->(:Place)-[:IN_COUNTRY]->(:Country {name:$country}) "
               "OR (NOT (node)-[:TAKEN_IN]->(:Place) AND (node)-[:IN_EVENT]->(:Event)-[:IN_COUNTRY]->(:Country {name:$country})) ",
    "trip": "MATCH (node)-[:IN_EVENT]->(:Event)-[:PART_OF]->(:Trip {name:$trip}) ",
    "person": "MATCH (node)-[:SHOWS]->(:Person {name:$person}) ",
    "album": "MATCH (node)-[:IN_ALBUM]->(:Album {name:$album}) ",
    "activity": "MATCH (node)-[:SHOWS_ACTIVITY]->(:Activity {name:$activity}) ",
}

def search(text, k=10, year=None, country=None, trip=None, person=None, album=None, activity=None, use_labels=True):
    v = embed(text)
    mean, sd = library_stats(v)
    labs = matched_labels(v) if use_labels else []
    p = {"v": v, "k": int(k), "pool": max(int(k) * 8, 100), "m": mean, "sd": sd, "labs": labs, "boost": LABEL_BOOST}
    if year is None and country is None and trip is None and person is None and album is None and activity is None:
        q = "CALL db.index.vector.queryNodes('photo_emb', $pool, $v) YIELD node, score WITH node, score "
    else:
        q = "MATCH (node:Photo) WHERE true "
        if year is not None:
            q = "MATCH (node:Photo {year:$year}) WHERE true "; p["year"] = int(year)
        for name, val in (("country", country), ("trip", trip), ("person", person), ("album", album), ("activity", activity)):
            if val is not None:
                q += FILTERS[name]; p[name] = val
        q += "WITH node, vector.similarity.cosine(node.embedding, $v) AS score "
    q += ("OPTIONAL MATCH (node)-[:DEPICTS]->(l:Label) WHERE l.name IN $labs "
          "WITH node, score, count(l) > 0 AS lm "
          "WITH node, (score - $m) / $sd AS z, lm "
          "WITH node, z, lm, z + CASE WHEN lm THEN $boost ELSE 0.0 END AS rank "
          "OPTIONAL MATCH (node)-[:TAKEN_IN]->(pl:Place) OPTIONAL MATCH (node)-[:IN_EVENT]->(:Event)-[:PART_OF]->(t:Trip) "
          "RETURN node.uuid AS uuid, node.ts AS ts, pl.name AS place, t.name AS trip, z, lm AS label_match, rank "
          "ORDER BY rank DESC LIMIT $k")
    out = rows(q, p)
    for r in out: r["matched_labels"] = labs
    return out
