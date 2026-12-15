#!/usr/bin/env python3
"""Build ONE self-contained HTML page with every plant's growth sequence.

Companion to ``viz_sequence.py`` (which writes one ``review.html`` per plant plus
an ``index.html``).  This instead packs every plant into a single page,
``all_sequences.html``, so you can flip between plants in one viewer and scrub
each one's dates without opening separate files.

It reuses the PLY reader, decimation/quantisation and raw-WebGL renderer from
``viz_sequence.py`` -- same data format, same camera (pot centre at the origin,
rim = unit circle in XY, plant along +Z), same spin-annotation filter.  The only
difference is the page: a plant dropdown + prev/next, with the date slider /
play / size / circle-dir controls below.

Because all plants are embedded in one file, the page can get large: keep
``--viewer-points`` modest (or lower it) if you have many plants/dates.

Examples:
    python scripts/visualization/viz_all_sequences.py                    # all plants -> all_sequences.html
    python scripts/visualization/viz_all_sequences.py --viewer-points 60000   # smaller page
    python scripts/visualization/viz_all_sequences.py --out combined.html --open
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT_PATH.parent))  # reuse viz_sequence in this dir

import viz_sequence as vz


# ─────────────────────────────────────────────────────────────────────────────
#  Single combined page
# ─────────────────────────────────────────────────────────────────────────────
_ALL_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
  :root { color-scheme: dark; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: #0f1014;
               font: 13px/1.4 system-ui, sans-serif; color: #d8dae0; }
  #cv { display: block; width: 100vw; height: 100vh; cursor: grab; touch-action: none; }
  #cv:active { cursor: grabbing; }
  #hint { position: fixed; top: 10px; right: 14px; color: #6b6f7c; font-size: 11px; }
  #top { position: fixed; top: 0; left: 0; right: 0; z-index: 2;
         display: flex; gap: 10px; align-items: center; padding: 10px 14px;
         background: linear-gradient(rgba(10,11,14,.9), rgba(10,11,14,.25) 80%, transparent); }
  #title { font-weight: 600; color: #9aa1b4; white-space: nowrap; }
  #count { color: #6b6f7c; white-space: nowrap; }
  #top select { flex: 1; max-width: 460px; background: #23252e; color: #d8dae0;
                border: 1px solid #343848; border-radius: 6px; padding: 6px 10px;
                font: inherit; }
  #ui { position: fixed; left: 0; right: 0; bottom: 0; padding: 10px 14px 14px;
        display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
        background: linear-gradient(transparent, rgba(10,11,14,.85) 40%); }
  #label { min-width: 15em; font-variant-numeric: tabular-nums; }
  input[type=range] { flex: 1; min-width: 120px; accent-color: #6c8cff; }
  button { background: #23252e; color: #d8dae0; border: 1px solid #343848;
           border-radius: 6px; padding: 5px 12px; cursor: pointer; }
  button:hover { background: #2c2f3b; }
  label.c { display: flex; gap: 6px; align-items: center; white-space: nowrap; }
</style>
</head>
<body>
<canvas id="cv"></canvas>
<div id="hint">drag = rotate &middot; wheel = zoom &middot; shift+drag = pan</div>
<div id="top">
  <span id="title">all sequences</span>
  <button id="prev" title="previous plant">&#9664;</button>
  <select id="plant"></select>
  <button id="next" title="next plant">&#9654;</button>
  <span id="count"></span>
</div>
<div id="ui">
  <span id="label"></span>
  <input type="range" id="slider" min="0" value="0" step="1">
  <button id="play">&#9654; play</button>
  <label class="c"><input type="checkbox" id="loop" checked>loop</label>
  <label class="c">size<input type="range" id="size" min="0.2" max="6" step="0.1" value="1" style="flex:0 0 90px"></label>
  <label class="c"><input type="checkbox" id="ref" checked>circle / dir</label>
  <button id="reset">reset view</button>
</div>
<script>@RENDERER@</script>
<script>
var PLANTS = @DATA@;
var ORDER = @ORDER@;
var viewer = new PCDViewer(document.getElementById('cv'));
var sel = document.getElementById('plant');
ORDER.forEach(function(n){
  var o = document.createElement('option');
  o.value = n;
  o.textContent = n + '  (' + PLANTS[n].frames.length + ' dates)';
  sel.appendChild(o);
});
document.getElementById('count').textContent = ORDER.length + ' plants';

var slider = document.getElementById('slider');
var label = document.getElementById('label');
var playBtn = document.getElementById('play');
var loopChk = document.getElementById('loop');
var timer = null;

function curPlant(){ return PLANTS[sel.value]; }

function stopPlay(){
  if (timer){ clearInterval(timer); timer = null; playBtn.innerHTML = '&#9654; play'; }
}

function update(){
  var p = curPlant();
  viewer.show(+slider.value);
  label.textContent = sel.value + '  ·  ' + p.frames[viewer.cur].name +
    '  (' + (viewer.cur + 1) + '/' + p.frames.length + ')';
}

function loadPlant(){
  stopPlay();
  var p = curPlant();
  viewer.setData(p);
  slider.max = p.frames.length - 1;
  slider.value = 0;
  update();
}

slider.addEventListener('input', update);
sel.addEventListener('change', loadPlant);

playBtn.addEventListener('click', function(){
  if (timer){ stopPlay(); }
  else {
    playBtn.innerHTML = '&#10074;&#10074; pause';
    timer = setInterval(function(){
      var p = curPlant();
      var next = viewer.cur + 1;
      if (next >= p.frames.length){
        next = loopChk.checked ? 0 : viewer.cur;
        if (!loopChk.checked){ stopPlay(); }
      }
      if (next !== viewer.cur){ slider.value = next; update(); }
    }, 450);
  }
});

document.getElementById('size').addEventListener('input', function(e){ viewer.sizeMul = +e.target.value; viewer.render(); });
document.getElementById('ref').addEventListener('change', function(e){ viewer.showRef = e.target.checked; viewer.render(); });
document.getElementById('reset').addEventListener('click', function(){ viewer.reset(); });
document.getElementById('prev').addEventListener('click', function(){
  var i = ORDER.indexOf(sel.value) - 1; if (i < 0) i = ORDER.length - 1;
  sel.value = ORDER[i]; loadPlant();
});
document.getElementById('next').addEventListener('click', function(){
  var i = ORDER.indexOf(sel.value) + 1; if (i >= ORDER.length) i = 0;
  sel.value = ORDER[i]; loadPlant();
});
window.addEventListener('resize', function(){ viewer.render(); });
loadPlant();
</script>
</body>
</html>
"""


def render_all(plants: dict[str, dict]) -> str:
    """Serialize every plant into one page.  ``plants`` maps name -> the dict
    produced by ``viz_sequence.pack_plant`` (dates/bbox/frames)."""
    order = sorted(plants)
    return (_ALL_HTML
            .replace("@TITLE@", "all growth sequences")
            .replace("@RENDERER@", vz._RENDERER_JS)
            .replace("@DATA@", json.dumps(plants))
            .replace("@ORDER@", json.dumps(order)))


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build one HTML page with all plants' sequences.")
    parser.add_argument(
        "--in-root", type=Path,
        default=SCRIPT_PATH.parents[2] / "sequences_f32_normalized_crop",
        help="Root of the fine-crop *_crop.ply files (default: ./sequences_f32_normalized_crop).",
    )
    parser.add_argument("--out", type=Path, default=None,
                        help="Output HTML path (default: <in-root>/all_sequences.html).")
    parser.add_argument("--viewer-points", type=int, default=150_000,
                        help="Max points per date embedded in the page (0 keeps all).")
    parser.add_argument("--seed", type=int, default=1234, help="Subsample RNG seed.")
    parser.add_argument("--open", action="store_true",
                        help="Open the generated page in the default browser after writing.")
    args = parser.parse_args(argv)

    root = args.in_root.resolve()
    if not root.is_dir():
        print(f"error: input root not found: {root}", file=sys.stderr)
        return 2

    spin_root = root.parent / "sequences_f32_normalized"
    filter_spin = spin_root.is_dir()
    if not filter_spin:
        print(f"note: no spin annotations at {spin_root}; including all dates.")

    by_plant = vz.discover(root, None)
    if not by_plant:
        print(f"no *_crop.ply files matched under {root}")
        return 2

    plants: dict[str, dict] = {}
    for name in sorted(by_plant):
        plys = by_plant[name]
        if filter_spin:
            kept = [p for p in plys if vz.is_spin_annotated(p, spin_root)]
            dropped = len(plys) - len(kept)
            if dropped:
                print(f"  {name}: dropped {dropped} unspun date(s)")
            plys = kept
        if not plys:
            print(f"  {name}: no spin-annotated dates - skipping")
            continue
        plant = vz.pack_plant(name, plys, args.viewer_points, args.seed)
        if not plant:
            continue
        plants[name] = plant
        print(f"  {name}: {len(plant['frames'])} dates")

    if not plants:
        print("no plants to write", file=sys.stderr)
        return 2

    out = (args.out or (root / "all_sequences.html")).resolve()
    html = render_all(plants)
    out.write_text(html, encoding="utf-8")
    print(f"  -> {out}  {vz.human(out.stat().st_size)}  ({len(plants)} plants)")

    if args.open:
        vz.open_in_browser(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
