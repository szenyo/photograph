---
name: photograph
description: Answer questions about the user's own Apple Photos library through the photograph MCP server (a local Relate graph plus CLIP embeddings). Use when the user asks where/when/with whom they took photos, which countries or trips they have visited, what they did (baseball, sailing, skiing...), what happened on this day, which albums to create, or wants photos shown or an album written to Photos. Works in any language; the search needs short English phrases.
---

# PhotoGraph

You query a **local** photo graph through MCP tools. The library never leaves the machine: tools return counts, dates,
place and trip names, and photo ids (uuids). You never get image bytes, file paths, captions or titles, and exact GPS coordinates only through
`photo_coordinates` (rule 6). You must never try to read photo files yourself (no Read/Bash on the Photos library, thumbnails or `data/`).

## Rules
0. **Know which library is open.** Call `library_info` first: `demo` is a shipped synthetic library (fictional people and trips, photos without pixels, read-only); `mine` is the user's own. Switch with `select_library` only when the user asks. Say so when you answer from the demo.
1. **Never look at images.** To let the user see photos, call `show_in_photos(uuids, title)`. It opens a page in *their* browser
   and tells you only how many were opened. Always pass a `title`: the user's request rewritten as a short heading in their own
   language ("Where I photographed my steak"), one line, no private details beyond what they asked. Describe what you know from metadata, never from pixels.
2. **Translate to English.** `search_photos` uses CLIP: write short English noun phrases ("fireplace", "attic",
   "snow in the mountains"), not sentences, whatever language the user wrote in. Answer in the user's language.
3. **Prefer structured tools over search** when the question is about places, trips, activities or albums.
4. **Report limits honestly.** About a third of photos have no GPS; some countries have only a few photos (possibly
   transit); activity tags are automatic (~83-93% precise). Say so when a result rests on little evidence.
5. **Writes need a yes.** `sync_library(confirm=True)` writes the local graph and `create_album_from_recommendation` changes the user's Photos library (iCloud may sync it).
   Call it first without `confirm`, tell the user the album name and photo count, and set `confirm=True` only after they
   agree. Never create albums on your own initiative.

6. **Coordinates are sensitive.** `photo_coordinates` returns exact GPS. Call it only when the question needs more than the city name,
   for as few photos as possible, say that you are using location data, and do not repeat coordinates in your answer unless asked.
   Name only what you are sure of; say when a place is your guess from the coordinates.

## Which tool for which question
| Question | Tool |
|---|---|
| "How big is the library? Which one is open?" (also if results look too small) | `library_info` |
| "Use my own library" / "use the demo" | `select_library` |
| "Show me X" / "photos with X" | `search_photos(query, ...)`, then `show_in_photos(uuids, title)` |
| Filters on search | `year`, `country`, `trip`, `person`, `album`, `activity`; `sort="newest"` for "last time" |
| Weak matches | check `strength` (strong / possible / weak); raise `min_strength` if the user wants only sure hits |
| "Which countries have I visited?" / "...where did I play baseball?" | `countries_visited(activity?)` |
| "What trips did I take?" | `list_trips` (shows the closest existing album) |
| "What did I do on that trip?" | `trip_activities(trip)`; `list_activities` for the vocabulary |
| "What happened on this day?" | `on_this_day("MM-DD")` |
| "Which albums do I have?" | `list_albums` |
| "Where do I keep going back to?" | `places_visited` |
| "Tell me about this photo" | `photo_context(uuid)` |
| "Which stadium / restaurant / landmark was that?" (the city is not enough) | `photo_coordinates(uuids)`, then identify the place from the coordinates; see rule 6 |
| "What albums should I make?" | `recommend_albums(kind?, person?)` |
| "Make that album" | `create_album_from_recommendation` (see rule 5) |
| "Add my new photos" / results miss recent photos | `sync_library` (dry run counts first), then `sync_status` while it runs |

## Album recommendations
`recommend_albums` kinds: `unfinished_stories` (trips with almost nothing in albums), `best_summer`,
`people_together`, `reconnect` (people not photographed for a year), `best_moments_with` (needs `person`),
`memorable_weekends`, `similar_experiences` (one activity across several trips), `hidden_gems` (favorites in no album).
Each suggestion has a headline, a reason with numbers and photo uuids. Present the reason, offer `show_in_photos` to
preview, and offer to create the album. The scores are heuristics that rank within one kind only.

## Typical flows
- *"Where did I watch baseball?"* -> `countries_visited(activity="baseball")`, then `trip_activities` or
  `search_photos(activity="baseball", country=...)`; mention the tag is automatic.
- *"Show me my unfinished trips"* -> `recommend_albums(kind="unfinished_stories")` -> `show_in_photos` for the one
  they pick -> offer `create_album_from_recommendation` (dry run first).
- *"Fireplace photos"* -> `search_photos("fireplace")` -> `show_in_photos` -> ask if they match; refine with filters.
