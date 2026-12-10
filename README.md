# PhotoGraph: an MCP toolkit and skill for your Photos

A local Relate graph of your Apple Photos library that AI agents can query: ask where, when and with whom, and get album suggestions you never made. Embeddings and tagging run on your machine, and no image leaves it.

![Graph schema](docs/graph-schema.png)

## Use case

A photo library is full of connections that keyword search ignores. The same trip is spread over days and places, the same friends appear across years, and the same activity (baseball, sailing, skiing) turns up on different trips. Hand-made albums cover a fraction of it.

PhotoGraph models those connections in a [Relate](https://relatedb.ai) graph and gives an AI agent 17 MCP tools plus a skill to use them. You can ask:

- "Which trips never became an album?"
- "Where did I watch baseball?"
- "Which friend haven't I seen in years?"
- "What happened on this day?"

**Relationships that matter:** photo → place → country; photo → event → trip; photo → person; photo → activity; photo → album; trip ↔ album overlap; photo → day → month → year.

## How it uses Relate

- **Mode:** single file, on disk (`.rl`).
- **Why this mode:** a single on-disk file keeps your graph between sessions, so the expensive work (embedding tens of thousands of photos) is done once and every later start opens in seconds. It's also one file you can back up or copy, with no database server to run and nothing that leaves your Mac. In-memory would lose the graph on exit, and a directory store would be harder to back up and move.
- **What the graph models:** `Photo` is the hub, with `Place`, `Country`, `Person`, `Label`, `Activity`, `Album`, `Event`, `Trip`, `Day`, `Month` and `Year`.

```
Photo -[:TAKEN_IN]-> Place -[:IN_COUNTRY]-> Country
Photo -[:IN_EVENT]-> Event -[:PART_OF]-> Trip        Event -[:IN_COUNTRY]-> Country
Photo -[:SHOWS]-> Person     Photo -[:DEPICTS]-> Label     Photo -[:SHOWS_ACTIVITY]-> Activity
Photo -[:IN_ALBUM]-> Album   Trip -[:OVERLAPS]-> Album     Event -[:HAS_ACTIVITY]-> Activity
Photo -[:ON_DAY]-> Day -[:IN_MONTH]-> Month -[:IN_YEAR]-> Year
```

How Relate is used at run time:

- **Vector and graph together.** `Photo.embedding` has an HNSW vector index (`CREATE VECTOR INDEX`). With no filter, a query uses the index. With a filter (country, trip, person, album, activity, year), the graph narrows the set first and exact cosine ranks it, because post-filtering a top-N pool dropped results when the filter was selective.
- **Graph-derived recommendations.** Album suggestions are Cypher traversals over trips, events, people, activities and albums (see [Album recommendations](#album-recommendations)).
- **Safe by construction.** Every Cypher value is a parameter and filters are fixed templates, so an agent cannot run arbitrary Cypher.
- **One writer.** Relate refuses a writer while any reader is open, so the server reads through a single dedicated connection that it releases while a sync writes.

Why a graph and not only vectors: a vector search finds photos that *look* like a query, and the graph knows what is *connected*. About a third of real photos have no GPS, but they sit in an event whose other photos do, so a country question can still reach them through `Photo -> Event -> Country`.

## Setup and run

**You need:** `git`, [`uv`](https://docs.astral.sh/uv/) (it installs Python 3.12) and [Claude Code](https://claude.com/claude-code), the only MCP client I tested.

### 1. Install the server and the skill

```bash
git clone https://github.com/szenyo/photograph && cd photograph
uv sync
claude mcp add photograph -- uv run --directory "$PWD" python -m photograph.server
cp -r skills/photograph ~/.claude/skills/
```

- `uv sync` installs the dependencies into `.venv`.
- `claude mcp add` registers the MCP server (17 tools) with Claude Code. `$PWD` must be the repo folder, so run it from there.
- The skill (`skills/photograph/SKILL.md`) is what tells the agent how to use the tools: translate requests to short English phrases, check which library is open, never look at images, and ask before writing anything. Copy it to `~/.claude/skills/` for every project, or to `.claude/skills/` inside a project for that project only.

**Claude Desktop instead of Claude Code?** Add the server to `~/Library/Application Support/Claude/claude_desktop_config.json` under `mcpServers` (use the full path to `uv`, because Desktop starts programs with a short `PATH`; `which uv` shows it), then quit and reopen the app:

```json
"photograph": {
  "command": "/full/path/to/uv",
  "args": ["run", "--directory", "/full/path/to/photograph", "python", "-m", "photograph.server"]
}
```

The skill is optional: the server also sends its core rules (check the library, never look at images, always pass a page title, writes need a yes, coordinates are sensitive) to any MCP client when it connects, so it works where skills are not available. The skill adds more detail. I ran my own test sessions in Claude Code; the Desktop setup is the same server and was not part of those runs.

Check it: `claude mcp list` should show `photograph` as connected. Then start Claude Code (a restart picks up new servers) and ask it to call `library_info`. It reports which library is open.

### 2. Try the demo (no Photos library needed)

The repo ships a **synthetic demo library** (`demo/photograph-demo.rl`): 856 fictional photos, 6 fictional people, 10 trips and 4 albums. With no library of your own, the server starts on it.

Start Claude Code in the repo folder and ask the questions above. The first search downloads the CLIP weights once (about 1–2 GB); after that nothing touches the network.

What you should see: Kyoto 2018 and Chicago 2022 as trips with no album, baseball only in the United States across three trips, and Ben as the friend you haven't seen in years.

About the demo: its photos have **no pixels**. A demo photo's "image embedding" is the CLIP text embedding of a scene description plus noise, which lives in the same space as image embeddings, so search works. The `strength` labels are inflated on the demo (text matches text far better than text matches an image), and `show_in_photos` draws a metadata card per photo. The demo is built by the same code as a real library (`uv run python -m photograph.demo --force` regenerates it, deterministically) and it is read-only.

### 3. Your own library (macOS with the Photos app)

Install the server and skill first (step 1).

PhotoGraph reads a real library through [`osxphotos`](https://github.com/RhetTbull/osxphotos); your terminal needs Full Disk Access. Writing albums back uses AppleScript.

```bash
uv run python -m photograph.ingest init            # first load; minutes; refuses to overwrite an existing store
uv run python -m photograph.ingest sync            # dry run: how many photos are new
uv run python -m photograph.ingest sync --apply    # add them (an agent can do this with the MCP tool sync_library)
```

`init` and `sync` are the same code path (an initial load is a sync into an empty store). Per photo they:

1. **Read** metadata with `osxphotos`: dates, places, named people (the People album), favorites, albums, Apple's labels.
2. **Embed** the photo with CLIP on your machine, using the thumbnails Photos already keeps on disk. The originals can stay in iCloud. About 75 images per second on an M1 Pro.
3. **Add the base facts** for new photos only, including activity tags.
4. **Rebuild the derived layer** (events, trips, event countries, trip-album overlap, event activity roll-ups) from those facts. This takes seconds on a 46,000-photo library, so it is recomputed instead of patched.

An interrupted load marks its photos `pending`, and the next sync removes and re-adds them.

**Choosing the library:** the server uses your own (`mine`) when `data/photograph.rl` exists, otherwise the demo. Override it with `PHOTOGRAPH_LIBRARY=demo|mine` or `PHOTOGRAPH_STORE=path/to/store.rl` in the server's environment, or ask the agent to switch with the `select_library` tool. `library_info` always says which one is open.

### Tests

```bash
uv run pytest        # 25 tests, a few seconds, no Photos library needed
```

## Where the data lives

| Path | What | In git? |
|---|---|---|
| `demo/photograph-demo.rl` | the synthetic demo store (Relate single file) | yes |
| `data/photograph.rl` | your own store, created by `init` | no (git-ignored) |
| `data/` (other files) | optional local caches | no |

## Tools

17 MCP tools (`photograph/server.py`):

| Group | Tools |
|---|---|
| Library | `library_info`, `select_library`, `sync_library`, `sync_status` |
| Search | `search_photos`, `show_in_photos`, `photo_context`, `photo_coordinates` |
| Places and time | `countries_visited`, `places_visited`, `on_this_day`, `list_trips` |
| Activities and albums | `list_activities`, `trip_activities`, `list_albums`, `recommend_albums`, `create_album_from_recommendation` |

`skills/photograph/SKILL.md` tells the agent when to call which tool, to translate requests to short English phrases, and to ask before writing anything.

## Album recommendations

`recommend_albums` (`photograph/recommend.py`) suggests albums you do not have, purely from graph relationships. It writes nothing and touches no images. `create_album_from_recommendation` turns a suggestion into a real Photos album, as a dry run unless `confirm=True`.

| Kind | Graph idea |
|---|---|
| `unfinished_stories` | `Trip` with many photos, almost none in any `Album` |
| `best_summer` | June–August events per year, plus a multi-year highlight reel |
| `people_together` | pairs and triples of `Person` sharing photos |
| `reconnect` | frequently photographed `Person` whose newest photo is over a year older than the library's newest |
| `best_moments_with` | a person's strongest `Event`s (needs `person`) |
| `memorable_weekends` | Saturday/Sunday event groups outside long trips, ranked by `sqrt(photos)`, favorites and variety |
| `similar_experiences` | one `Activity` seen in at least three different trips |
| `hidden_gems` | your own favorites that are in no album |

These are graph rules with hand-set scores, not a learned model. The agent adds the explanation.

## Privacy

- Embeddings and activity tagging run locally. The only network use is the one-time download of the CLIP weights, and it is skipped once they are cached.
- Tools return only dates, place and trip names, counts and photo ids, through an allowlist. Captions, titles, paths and image bytes are never returned, and `tests/test_privacy.py` checks this.
- **GPS is opt-in.** Only `photo_coordinates` returns exact coordinates, so an agent can identify a stadium or restaurant; no other tool selects them, and the skill tells the agent to call it only when the city name is not enough. Coordinates in a conversation go to your model provider like the rest of it, and a cluster of them reveals your home: leave that tool out of your agent's permissions if you don't want it.
- `show_in_photos` opens a page in *your* browser, headed by a title the agent writes from your request; the agent learns only how many photos were shown. Each photo has an **Open in Photos** button that shows it in the Photos app, through a helper on `127.0.0.1` that accepts only that page's photos and a one-time token; it works while the MCP server is running.

## Limits

- **Activity tags are automatic.** Thirteen activities are shipped, each judged by eye by the author on random samples of a private library (about 83–93% precise; not reproducible from this repo). Football, ice skating and ice hockey failed that check and are not shipped.
- **About a third of photos have no GPS.** They are linked through their event, which can still be wrong for a stray photo.
- **People come from the Photos app's People album.** PhotoGraph does no face recognition; unnamed faces are ignored.
- **Not handled:** photos deleted or edited in Photos, albums that lost photos, and photos whose thumbnail iCloud has not downloaded yet (reported, picked up by a later sync).
- **Tested with Claude Code only,** and the demo has no pixels (see above).

## Repository layout

```
photograph/   core (reads, library selection), server (MCP tools), ingest (init/sync), recommend, export, activities, demo
skills/       the agent skill
demo/         the synthetic demo store
docs/         graph-schema.png / .svg
tests/        privacy, ingest, recommenders, demo
```

## License

MIT, see [LICENSE](LICENSE).
