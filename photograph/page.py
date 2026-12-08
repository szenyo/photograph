"""The local results page that `show_in_photos` opens in the user's browser. Pure string templating: no network, no external assets.

Each item is {"src": data-URI or None, "date": str, "place": str, "trip": str, "activity": str}. Items without `src` (the demo library has no
pixels) are drawn as a metadata card. Every value is HTML-escaped."""
from __future__ import annotations
import html, json

LOGO = ('<svg viewBox="0 0 64 64" width="{s}" height="{s}" aria-hidden="true"><g stroke="#8c90ff" stroke-width="3">'
        '<line x1="32" y1="32" x2="12" y2="14"/><line x1="32" y1="32" x2="54" y2="16"/><line x1="32" y1="32" x2="56" y2="46"/>'
        '<line x1="32" y1="32" x2="22" y2="56"/></g><g fill="#1c1e55" stroke="#9aa0ff" stroke-width="3">'
        '<circle cx="12" cy="14" r="7"/><circle cx="54" cy="16" r="7"/><circle cx="56" cy="46" r="7"/><circle cx="22" cy="56" r="7"/></g>'
        '<circle cx="32" cy="32" r="13" fill="#8a85ff" stroke="#fff" stroke-width="3"/></svg>')

CSS = """
:root{--bg:#0b0c24;--panel:#171a4a;--line:#3a3e9a;--text:#eef;--dim:#aeb2e8;--accent:#b9b6ff;--size:230px}
*{box-sizing:border-box;margin:0}
body{background:radial-gradient(circle at 75% 0,#2b2f77 0,#14163a 45%,#0b0c24 100%) fixed;color:var(--text);font:15px/1.4 -apple-system,system-ui,Helvetica,Arial,sans-serif;min-height:100vh}
header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:14px;padding:12px 28px;background:rgba(11,12,36,.82);backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:10px;font-size:22px;font-weight:700;letter-spacing:-.5px}.brand span{color:var(--accent)}
.meta{color:var(--dim);margin-left:8px}.sp{flex:1}
.ctl{display:flex;align-items:center;gap:8px;color:var(--dim);font-size:13px}.ctl input{accent-color:#8a85ff;width:120px}
main{padding:22px 28px 90px}
.title{font-size:36px;line-height:1.15;letter-spacing:-.9px;margin:6px 0 6px}.sub{color:var(--dim);margin-bottom:22px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--size),1fr));gap:14px}
.tile{position:relative;border-radius:14px;overflow:hidden;background:var(--panel);border:1px solid var(--line);cursor:zoom-in;
 transition:transform .15s,box-shadow .15s;outline:none}
.tile:hover,.tile:focus-visible{transform:translateY(-3px) scale(1.015);box-shadow:0 14px 30px rgba(0,0,0,.5);border-color:#8c90ff}
.im{aspect-ratio:4/3;overflow:hidden;background:#0e1038}.tile img{width:100%;height:100%;object-fit:cover;display:block}
.cap{padding:10px 13px 12px;font-size:13px;line-height:1.45;background:rgba(11,12,36,.55);border-top:1px solid var(--line)}
.cap b{display:block;font-size:14px}.cap i{color:var(--dim);font-style:normal}
.card{display:flex;flex-direction:column;justify-content:center;gap:4px;padding:18px;aspect-ratio:4/3}
.card b{font-size:18px}.card .tag{color:var(--accent);font-size:13px;margin-top:6px}
.empty{padding:80px 0;text-align:center;color:var(--dim);font-size:18px}
.mark{position:fixed;right:22px;bottom:56px;opacity:.12;pointer-events:none;z-index:1}
footer{position:fixed;left:0;right:0;bottom:0;padding:10px 28px;font-size:12.5px;color:var(--dim);background:rgba(11,12,36,.8);
 backdrop-filter:blur(8px);border-top:1px solid var(--line);z-index:4}
button.open{display:block;margin-top:9px;font:600 12px -apple-system,system-ui,sans-serif;color:#e6e7ff;background:rgba(108,112,216,.2);
 border:1px solid #6c70d8;border-radius:8px;padding:5px 11px;cursor:pointer}button.open:hover{background:#6c70d8;color:#fff}
#toast{position:fixed;left:50%;bottom:64px;transform:translateX(-50%);z-index:20;background:#2d2f86;border:1px solid #8c90ff;border-radius:10px;
 padding:9px 16px;font-size:14px;opacity:0;pointer-events:none;transition:opacity .2s}#toast.on{opacity:1}
#lb{position:fixed;inset:0;z-index:9;display:none;align-items:center;justify-content:center;flex-direction:column;gap:14px;background:rgba(5,6,22,.93)}
#lb.on{display:flex}#lb img{max-width:92vw;max-height:80vh;border-radius:10px;box-shadow:0 20px 60px #000}
#lbc{color:var(--dim);text-align:center}#lbc b{color:var(--text);font-size:17px}
.nav{position:absolute;top:50%;font-size:46px;color:var(--dim);background:none;border:0;cursor:pointer;padding:12px 22px}.nav:hover{color:#fff}
#prev{left:6px}#next{right:6px}#x{position:absolute;top:14px;right:20px;font-size:34px;color:var(--dim);background:none;border:0;cursor:pointer}
.lbcard{width:min(520px,86vw);padding:44px;border-radius:18px;background:var(--panel);border:1px solid var(--line);font-size:22px}
"""

JS = """
const D=%s;let i=-1;const $=id=>document.getElementById(id);
function show(k){i=(k+D.length)%%D.length;const d=D[i];$('lbimg').innerHTML=d.src?'<img src="'+d.src+'">':'<div class=lbcard>'+d.card+'</div>';
 $('lbc').innerHTML=d.cap+'<br><span style="font-size:12px">'+(i+1)+' / '+D.length+'</span>';$('lb').classList.add('on')}
document.querySelectorAll('.tile').forEach((t,k)=>{t.onclick=()=>show(k);t.onkeydown=e=>{if(e.key==='Enter')show(k)}});
$('x').onclick=()=>$('lb').classList.remove('on');$('lb').onclick=e=>{if(e.target.id==='lb')$('lb').classList.remove('on')};
$('prev').onclick=()=>show(i-1);$('next').onclick=()=>show(i+1);
document.onkeydown=e=>{if(!$('lb').classList.contains('on'))return;if(e.key==='Escape')$('lb').classList.remove('on');
 if(e.key==='ArrowRight')show(i+1);if(e.key==='ArrowLeft')show(i-1)};
function toast(t){const e=$('toast');e.textContent=t;e.classList.add('on');clearTimeout(window._t);window._t=setTimeout(()=>e.classList.remove('on'),2600)}
document.addEventListener('click',e=>{const b=e.target.closest&&e.target.closest('button.open');if(!b)return;e.stopPropagation();e.preventDefault();
 if(typeof OP==='undefined'){toast('Open in Photos is not available here');return}
 fetch('http://127.0.0.1:'+OP.port+'/open',{method:'POST',body:OP.token+' '+b.dataset.u}).then(r=>toast(r.ok?'Opened in Photos':'Photos could not show this photo'))
 .catch(()=>toast('PhotoGraph is no longer running, so it cannot open Photos'))},true);
$('size').oninput=e=>document.documentElement.style.setProperty('--size',e.target.value+'px');
"""


def _lines(it: dict) -> tuple[str, str]:
    date = html.escape(str(it.get("date") or "")[:10])
    place = html.escape(it.get("place") or "(no location)")
    trip = html.escape(it.get("trip") or "")
    act = html.escape(it.get("activity") or "")
    cap = f"<b>{date}</b>{place}" + (f"<br><i>{trip}</i>" if trip else "") + (f"<br><i>{act}</i>" if act else "")
    return cap, f"<b>{date}</b><br>{place}" + (f"<br><i>{trip}</i>" if trip else "") + (f"<div class=tag>{act}</div>" if act else "")


def render(items: list[dict], library: str = "mine", title: str = "", opener: dict | None = None) -> str:
    """opener = {"port", "token"} of the local helper (photograph.opener); without it there is no "Open in Photos" button."""
    title = " ".join(str(title or "").split())[:90]      # one line, at most 90 characters; escaped below
    tiles, data = [], []
    for it in items:
        cap, card = _lines(it)
        u = str(it.get("uuid") or "")
        if opener and u and it.get("src"): cap += f"<button class=open data-u='{html.escape(u)}'>Open in Photos</button>"
        src = it.get("src")
        if src: tiles.append(f"<div class=tile tabindex=0><div class=im><img src='{src}' alt=''></div><div class=cap>{cap}</div></div>")
        else: tiles.append(f"<div class=tile tabindex=0><div class=card>{card}</div></div>")
        data.append({"src": src, "cap": cap, "card": card})
    label = "demo library" if library == "demo" else "your library"
    body = "".join(tiles) if tiles else "<div class=empty>No photos to show.</div>"
    count = f"{len(items)} photo{'s' if len(items) != 1 else ''} from {label}"
    head = (f"<h1 class=title>{html.escape(title)}</h1>" if title else "") + f"<div class=sub>{count}</div>"
    js = (f"const OP={json.dumps(opener)};" if opener else "") + JS % json.dumps(data).replace("</", "<\\/")
    return (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title + ' · ' if title else '')}PhotoGraph</title><style>{CSS}</style>"
            f"<header><div class=brand>{LOGO.format(s=34)}<div>Photo<span>Graph</span></div></div>"
            f"<div class=sp></div>"
            f"<label class=ctl>Size <input id=size type=range min=140 max=420 value=230></label></header>"
            f"<main>{head}<div class=grid>{body}</div></main>"
            f"<div class=mark>{LOGO.format(s=190)}</div>"
            f"<footer>Opened locally by PhotoGraph. This page lives on your Mac; the AI agent only learns how many photos were shown. "
            f"Click a photo to enlarge, use the arrow keys to browse, Esc to close.</footer>"
            f"<div id=toast></div><div id=lb><button id=x aria-label=Close>&times;</button><button class=nav id=prev aria-label=Previous>&lsaquo;</button>"
            f"<div id=lbimg></div><div id=lbc></div><button class=nav id=next aria-label=Next>&rsaquo;</button></div>"
            f"<script>{js}</script></html>")
