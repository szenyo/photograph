"""Write a recommendation into the Photos app as a real album (macOS, AppleScript, local only).

Safety: dry_run=True by default; never touches an existing album (refuses if the name exists); only ever *adds* a new
album and puts photos in it; photos themselves are never changed or deleted. Photos syncs albums via iCloud if enabled.
Needs: macOS Automation permission for the terminal to control Photos (macOS asks on first use).
"""
from __future__ import annotations
import subprocess
from .recommend import recommend

PREFIX = "PhotoGraph: "     # makes our albums recognisable (and easy to delete as a group) in the sidebar

_EXISTS = 'on run argv\n tell application "Photos" to return (count of (albums whose name is item 1 of argv))\nend run'
_MAKE = '''on run argv
  set albumName to item 1 of argv
  set added to 0
  tell application "Photos"
    set a to make new album named albumName
    repeat with i from 2 to (count of argv)
      try
        add {media item id ((item i of argv) & "/L0/001")} to a
        set added to added + 1
      end try
    end repeat
  end tell
  return added
end run'''


def _osa(script: str, args: list[str], timeout=600) -> str:
    r = subprocess.run(["osascript", "-e", script, *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode: raise RuntimeError(r.stderr.strip() or "osascript failed")
    return r.stdout.strip()


def create_album(run, kind: str, headline: str, dry_run: bool = True) -> dict:
    """Create a Photos album containing *all* photos of the named recommendation. Returns counts only."""
    recs = [r for r in recommend(run, kinds=[kind], limit=50, max_photos=10**6) if r.title == headline]
    if not recs: return {"ok": False, "error": f"no {kind} recommendation titled {headline!r}"}
    uuids, name = recs[0].photos, PREFIX + headline
    out = {"ok": True, "album": name, "photos": len(uuids), "dry_run": dry_run}
    if dry_run: return out
    if int(_osa(_EXISTS, [name]) or 0): return {"ok": False, "error": f"an album named {name!r} already exists; not touching it"}
    out["added"] = int(_osa(_MAKE, [name, *uuids]) or 0)
    return out
