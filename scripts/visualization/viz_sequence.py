#!/usr/bin/env python3
"""Build the manual-crop sequence viewer (pipeline step 5).

Turns the fine-crop point clouds under ``sequences_f32_normalized_crop/``
(one ``<date>_crop.ply`` per sample, all already in the common frame: pot centre
at the origin, rim = unit circle in XY, plant = +Z) into a self-contained,
double-click-to-open web viewer:

    * ``plant_XX/review.html``  -- one plant: orbit/zoom/pan a WebGL point cloud,
      normals-lit, with a slider + play to scrub the growth sequence.
    * ``index.html``             -- links to each plant.

The viewer anchors on the labeled frame - the pot centre (origin) and the rim
circle (the red unit circle at z = 0) with the growth direction shown as the
green +Z axis - so every date is judged against the same circle/direction the
alignment pipeline placed it in, not against the point cloud's bounding box.

Dates whose ``_circle.json`` has no finished spin (``spin.state == "done"``)
are left out, so a plant shows only its aligned dates -- and is skipped entirely
if none remain.

No server, no CDN: every page embeds its points (quantised to int16 positions /
int8 normals / uint8 colours and base64-packed) and a small raw-WebGL renderer,
so it works by just opening the file in a browser.

The renderer subsamples each date to a budget so the files stay a manageable
size.  Dense dates (~400k points) still look solid at 150k points.

Examples:
    python scripts/visualization/viz_sequence.py                      # all plants, review.html + index
    python scripts/visualization/viz_sequence.py --plant plant_01     # just that plant's review.html
    python scripts/visualization/viz_sequence.py --plant plant_01 --open   # ...and open it in the browser
    python scripts/visualization/viz_sequence.py --viewer-points 250000   # finer single-plant pages
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import webbrowser
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve()

# ─────────────────────────────────────────────────────────────────────────────
#  PLY reading (numpy only -- no open3d needed)
# ─────────────────────────────────────────────────────────────────────────────
_PLY_DTYPE = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply(path: Path):
    """Read a binary point-cloud PLY -> (xyz float32[N,3], nrm float32[N,3]|None,
    rgb uint8[N,3]|None).  Returns None if it has no vertices."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                break
            header.append(line.decode("ascii", "replace").strip())
            if line.strip() == b"end_header":
                break
        body = f.read()

    n_vert = 0
    fields: list[tuple[str, str]] = []
    in_vertex = False
    for ln in header:
        t = ln.split()
        if not t:
            continue
        if t[0] == "element":
            in_vertex = (t[1] == "vertex")
            if in_vertex:
                n_vert = int(t[2])
        elif t[0] == "property" and in_vertex and t[1] != "list":
            fields.append((t[2], _PLY_DTYPE[t[1]]))

    if n_vert <= 0 or not fields:
        return None

    arr = np.frombuffer(body[: n_vert * np.dtype(fields).itemsize], dtype=np.dtype(fields))
    names = arr.dtype.names

    def col(*cs: str):
        return (np.column_stack([arr[c] for c in cs]) if all(c in names for c in cs) else None)

    xyz = col("x", "y", "z")
    if xyz is None:
        return None
    nrm = col("nx", "ny", "nz")
    rgb = col("red", "green", "blue")
    return (xyz.astype(np.float32),
            nrm.astype(np.float32) if nrm is not None else None,
            rgb.astype(np.uint8) if rgb is not None else None)


# ─────────────────────────────────────────────────────────────────────────────
#  Decimate + quantise
# ─────────────────────────────────────────────────────────────────────────────
def subsample(xyz, nrm, rgb, max_points: int, seed: int):
    """Deterministic random subsample to at most ``max_points`` points."""
    n = len(xyz)
    if max_points <= 0 or n <= max_points:
        return xyz, nrm, rgb
    idx = np.random.RandomState(seed).choice(n, max_points, replace=False)
    idx.sort()
    return (xyz[idx],
            nrm[idx] if nrm is not None else None,
            rgb[idx] if rgb is not None else None)


def quantize_frame(name: str, xyz, nrm, rgb, bmin, bmax) -> dict:
    """Encode one date as int16 xyz (vs the plant's global bbox), int8 normals,
    uint8 colours -- ~12 bytes/point instead of 27."""
    span = (bmax - bmin).astype(np.float64)
    scale = np.where(span <= 1e-9, 1.0, span / 32767.0)
    i = np.clip(np.round((xyz.astype(np.float64) - bmin) / scale),
                -32768, 32767).astype("<i2")
    n = np.clip(np.round(nrm * 127.0), -128, 127).astype("i1")
    c = np.ascontiguousarray(rgb, dtype="u1")
    return {
        "name": name,
        "n": int(len(xyz)),
        "xyz": base64.b64encode(i.tobytes()).decode("ascii"),
        "nrm": base64.b64encode(n.tobytes()).decode("ascii"),
        "rgb": base64.b64encode(c.tobytes()).decode("ascii"),
    }


def date_of(path: Path) -> str:
    return path.name.replace("_crop.ply", "")


def is_spin_annotated(ply: Path, spin_root: Path) -> bool:
    """True when the date's ``_circle.json`` (under ``spin_root``) records a
    finished spin decision (``spin.state == "done"``).  A missing/undecided
    ``spin`` block -- including the deliberate ``skipped`` bad-reconstruction
    marker -- counts as not annotated."""
    jp = spin_root / ply.parent.name / f"{date_of(ply)}_circle.json"
    if not jp.is_file():
        return False
    try:
        meta = json.loads(jp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    spin = meta.get("spin")
    return isinstance(spin, dict) and spin.get("state") == "done"


def open_in_browser(path: Path) -> None:
    """Open ``path`` in the default browser (``start`` on Windows)."""
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        webbrowser.open(path.resolve().as_uri())


def pack_plant(name: str, ply_paths: list[Path], budget: int, seed: int) -> dict | None:
    """Load all of a plant's dates, decimate each to ``budget``, and quantise
    against the plant-wide bbox so every date shares one scale (same camera)."""
    raw = []
    names = []
    for p in sorted(ply_paths):
        r = read_ply(p)
        if r is None:
            continue
        raw.append(r)
        names.append(date_of(p))
    if not raw:
        return None

    allxyz = np.concatenate([r[0] for r in raw], axis=0)
    bmin = allxyz.min(axis=0).astype(np.float64)
    bmax = allxyz.max(axis=0).astype(np.float64)

    frames = []
    for (xyz, nrm, rgb), nm in zip(raw, names):
        xyz, nrm, rgb = subsample(xyz, nrm, rgb, budget, seed)
        if nrm is None:
            nrm = np.zeros_like(xyz)
        if rgb is None:
            rgb = np.tile([191, 191, 191], (len(xyz), 1)).astype(np.uint8)
        frames.append(quantize_frame(nm, xyz, nrm, rgb, bmin, bmax))

    return {"dates": names, "bbox": [bmin.tolist(), bmax.tolist()], "frames": frames}


# ─────────────────────────────────────────────────────────────────────────────
#  Raw-WebGL renderer (self-contained)
# ─────────────────────────────────────────────────────────────────────────────
_RENDERER_JS = r"""(function(){
function perspective(out, fovy, aspect, near, far){
  var f = 1/Math.tan(fovy/2);
  out[0]=f/aspect; out[1]=0; out[2]=0; out[3]=0;
  out[4]=0; out[5]=f; out[6]=0; out[7]=0;
  out[8]=0; out[9]=0; out[10]=(far+near)/(near-far); out[11]=-1;
  out[12]=0; out[13]=0; out[14]=(2*far*near)/(near-far); out[15]=0;
  return out;
}
function lookAt(out, eye, center, up){
  var z0=eye[0]-center[0], z1=eye[1]-center[1], z2=eye[2]-center[2];
  var l=Math.hypot(z0,z1,z2); z0/=l; z1/=l; z2/=l;
  var x0=up[1]*z2-up[2]*z1, x1=up[2]*z0-up[0]*z2, x2=up[0]*z1-up[1]*z0;
  l=Math.hypot(x0,x1,x2)||1; x0/=l; x1/=l; x2/=l;
  var y0=z1*x2-z2*x1, y1=z2*x0-z0*x2, y2=z0*x1-z1*x0;
  out[0]=x0; out[1]=y0; out[2]=z0; out[3]=0;
  out[4]=x1; out[5]=y1; out[6]=z1; out[7]=0;
  out[8]=x2; out[9]=y2; out[10]=z2; out[11]=0;
  out[12]=-(x0*eye[0]+x1*eye[1]+x2*eye[2]);
  out[13]=-(y0*eye[0]+y1*eye[1]+y2*eye[2]);
  out[14]=-(z0*eye[0]+z1*eye[1]+z2*eye[2]);
  out[15]=1;
  return out;
}
function b64buf(b64){
  var bin=atob(b64), b=new Uint8Array(bin.length);
  for(var i=0;i<bin.length;i++) b[i]=bin.charCodeAt(i)&255;
  return b.buffer;
}
var VERT = [
 "attribute vec3 aPos;",
 "attribute vec3 aNormal;",
 "attribute vec3 aColor;",
 "uniform mat4 uView;",
 "uniform mat4 uProj;",
 "uniform float uSizePx;",
 "varying vec3 vColor;",
 "varying vec3 vNormal;",
 "varying float vDist;",
 "void main(){",
 "  vec4 mv = uView * vec4(aPos, 1.0);",
 "  vDist = -mv.z;",
 "  vNormal = mat3(uView) * aNormal;",
 "  vColor = aColor;",
 "  gl_Position = uProj * mv;",
 "  gl_PointSize = clamp(uSizePx / max(vDist, 0.05), 0.75, 64.0);",
 "}"
].join("\n");
var FRAG = [
 "precision mediump float;",
 "varying vec3 vColor;",
 "varying vec3 vNormal;",
 "uniform int uShade;",
 "void main(){",
 "  vec2 c = gl_PointCoord - vec2(0.5);",
 "  if (dot(c, c) > 0.25) discard;",
 "  if (uShade == 0) { gl_FragColor = vec4(vColor, 1.0); return; }",
 "  vec3 n = normalize(vNormal);",
 "  vec3 l = normalize(vec3(0.30, 0.40, 0.86));",
 "  float lam = abs(dot(n, l));",
 "  float d = 0.42 + 0.58 * lam;",
 "  gl_FragColor = vec4(vColor * d, 1.0);",
 "}"
].join("\n");
function compile(gl, type, src){
  var s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
  return s;
}
window.PCDViewer = function(canvas, opts){
  opts = opts || {};
  var self = this;
  this.canvas = canvas;
  this.dpr = window.devicePixelRatio || 1;
  this.cacheMax = opts.cacheMax || 64;
  var gl = canvas.getContext("webgl", {antialias:false, alpha:false});
  this.gl = gl;
  var prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) console.error(gl.getProgramInfoLog(prog));
  this._prog = prog;
  gl.useProgram(prog);
  this.loc = {
    aPos: gl.getAttribLocation(prog, "aPos"),
    aNormal: gl.getAttribLocation(prog, "aNormal"),
    aColor: gl.getAttribLocation(prog, "aColor"),
    uView: gl.getUniformLocation(prog, "uView"),
    uProj: gl.getUniformLocation(prog, "uProj"),
    uSizePx: gl.getUniformLocation(prog, "uSizePx"),
    uShade: gl.getUniformLocation(prog, "uShade")
  };
  this.posBuf = gl.createBuffer();
  this.nrmBuf = gl.createBuffer();
  this.colBuf = gl.createBuffer();
  this.refPosBuf = gl.createBuffer();
  this.refColBuf = gl.createBuffer();
  this.refCount = 0;
  this.showRef = true;
  gl.clearColor(0.059, 0.063, 0.078, 1.0);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LESS);

  this.yaw = 0.9; this.pitch = 0.55; this.dist = 10;
  this.target = [0, 0, 0];
  this.sizeWorld = 0.02; this.sizeMul = 1.0; this.shade = 0;
  this.frames = null; this.bbox = null; this.bboxRadius = 1;
  this.cur = -1; this.count = 0; this.cache = new Map();

  this._bind();
  this.setReference();
};
window.PCDViewer.prototype.setData = function(plant){
  this.frames = plant.frames;
  this.bbox = plant.bbox;
  this.cache.clear();
  var bmin = plant.bbox[0], bmax = plant.bbox[1];
  var r = 0.5 * Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]);
  this.bboxRadius = Math.max(r, 1e-3);
  this.sizeWorld = 0.007 * this.bboxRadius;
  this.reset();
  this.show(0);
};
window.PCDViewer.prototype.reset = function(){
  // The labeled frame is the anchor: pot centre at the origin, rim in the XY
  // plane, plant along +Z.  Aim at the origin, not the point cloud's bbox.
  this.target = [0, 0, 0];
  this.yaw = 0.9; this.pitch = 0.55;
  this.dist = 2.6 * this.bboxRadius;
  this.render();
};
window.PCDViewer.prototype.setReference = function(){
  // The labeled frame: the pot rim (unit circle at z=0, red) and the growth
  // direction (the +Z axis, green).  Drawn as a point strip so the plant can be
  // judged against the circle/axis the alignment pipeline placed it in.
  var gl = this.gl, pts = [], cols = [];
  var N = 256;
  for (var i = 0; i < N; i++){
    var a = i / N * 2 * Math.PI;
    pts.push(Math.cos(a), Math.sin(a), 0);
    cols.push(0.95, 0.28, 0.28);        // red rim
  }
  for (var z = 0; z <= 100; z++){
    pts.push(0, 0, z * 0.03);           // +Z axis, 0..3 rim radii
    cols.push(0.30, 0.85, 0.42);        // green direction
  }
  var pos = new Float32Array(pts), col = new Uint8Array(cols);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.refPosBuf);
  gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.refColBuf);
  gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
  this.refCount = pts.length / 3;
};
window.PCDViewer.prototype._decode = function(i){
  var f = this.frames[i];
  var i16 = new Int16Array(b64buf(f.xyz));
  var i8 = new Int8Array(b64buf(f.nrm));
  var u8 = new Uint8Array(b64buf(f.rgb));
  var n = f.n;
  var bmin = this.bbox[0], bmax = this.bbox[1];
  var sx = (bmax[0]-bmin[0])/32767.0, sy = (bmax[1]-bmin[1])/32767.0, sz = (bmax[2]-bmin[2])/32767.0;
  var pos = new Float32Array(n*3);
  var nrm = new Float32Array(n*3);
  for (var k=0;k<n;k++){
    pos[k*3]   = bmin[0] + i16[k*3]*sx;
    pos[k*3+1] = bmin[1] + i16[k*3+1]*sy;
    pos[k*3+2] = bmin[2] + i16[k*3+2]*sz;
    nrm[k*3]   = i8[k*3]/127.0;
    nrm[k*3+1] = i8[k*3+1]/127.0;
    nrm[k*3+2] = i8[k*3+2]/127.0;
  }
  var o = {pos:pos, nrm:nrm, col:u8, n:n};
  if (this.cache.size >= this.cacheMax){
    this.cache.delete(this.cache.keys().next().value);
  }
  this.cache.set(i, o);
  return o;
};
window.PCDViewer.prototype.show = function(i){
  if (!this.frames) return;
  if (i < 0 || i >= this.frames.length){ this.clear(); this.cur = -1; return; }
  var o = this.cache.get(i);
  if (!o) o = this._decode(i);
  var gl = this.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, o.pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.nrmBuf);
  gl.bufferData(gl.ARRAY_BUFFER, o.nrm, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, o.col, gl.STATIC_DRAW);
  this.count = o.n;
  this.cur = i;
  this.render();
};
window.PCDViewer.prototype.clear = function(){
  var gl = this.gl;
  this._resize();
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
};
window.PCDViewer.prototype._resize = function(){
  var c = this.canvas;
  var w = Math.round(c.clientWidth * this.dpr), h = Math.round(c.clientHeight * this.dpr);
  if (c.width !== w || c.height !== h){ c.width = w; c.height = h; }
};
window.PCDViewer.prototype._eye = function(){
  var cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
  var cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
  return [this.target[0] + this.dist*cp*sy,
          this.target[1] + this.dist*cp*cy,
          this.target[2] + this.dist*sp];
};
window.PCDViewer.prototype.render = function(){
  if (this.count <= 0){ this.clear(); return; }
  var gl = this.gl, c = this.canvas;
  this._resize();
  var W = c.width, H = c.height;
  gl.viewport(0, 0, W, H);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  var proj = perspective(new Float32Array(16), 45*Math.PI/180, W/H, this.dist*0.01, this.dist*50);
  var view = lookAt(new Float32Array(16), this._eye(), this.target, [0, 0, 1]);
  gl.useProgram(this._prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
  gl.enableVertexAttribArray(this.loc.aPos);
  gl.vertexAttribPointer(this.loc.aPos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.nrmBuf);
  gl.enableVertexAttribArray(this.loc.aNormal);
  gl.vertexAttribPointer(this.loc.aNormal, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.colBuf);
  gl.enableVertexAttribArray(this.loc.aColor);
  gl.vertexAttribPointer(this.loc.aColor, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.uniformMatrix4fv(this.loc.uView, false, view);
  gl.uniformMatrix4fv(this.loc.uProj, false, proj);
  gl.uniform1f(this.loc.uSizePx, 1.21 * H * this.sizeWorld * this.sizeMul);
  gl.uniform1i(this.loc.uShade, this.shade);
  gl.drawArrays(gl.POINTS, 0, this.count);

  // Reference frame (rim circle + growth axis): drawn last, depth-write off so
  // it reads through the cloud, always lit to stay visible against the plant.
  if (this.showRef && this.refCount > 0){
    gl.bindBuffer(gl.ARRAY_BUFFER, this.refPosBuf);
    gl.enableVertexAttribArray(this.loc.aPos);
    gl.vertexAttribPointer(this.loc.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.refColBuf);
    gl.enableVertexAttribArray(this.loc.aColor);
    gl.vertexAttribPointer(this.loc.aColor, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.disableVertexAttribArray(this.loc.aNormal);
    gl.uniform1f(this.loc.uSizePx, 2.5 * H / 900);
    gl.uniform1i(this.loc.uShade, 0);
    gl.depthMask(false);
    gl.drawArrays(gl.POINTS, 0, this.refCount);
    gl.depthMask(true);
  }
};
window.PCDViewer.prototype._pan = function(dx, dy){
  var eye = this._eye();
  var fx = this.target[0]-eye[0], fy = this.target[1]-eye[1], fz = this.target[2]-eye[2];
  var fl = Math.hypot(fx, fy, fz) || 1; fx/=fl; fy/=fl; fz/=fl;
  var rx = fy, ry = -fx, rl = Math.hypot(rx, ry) || 1; rx/=rl; ry/=rl;
  var ux = -fx*fz, uy = -fy*fz, uz = fx*fx + fy*fy;
  var ul = Math.hypot(ux, uy, uz) || 1; ux/=ul; uy/=ul; uz/=ul;
  var k = this.dist * 0.0014;
  this.target[0] += (-rx*dx + ux*dy) * k;
  this.target[1] += (-ry*dx + uy*dy) * k;
  this.target[2] += (-0*dx + uz*dy) * k;
};
window.PCDViewer.prototype._bind = function(){
  var self = this, c = this.canvas, down = null;
  c.addEventListener("pointerdown", function(e){
    down = {x:e.clientX, y:e.clientY, btn:e.button};
    if (c.setPointerCapture){ try{ c.setPointerCapture(e.pointerId); }catch(_){} }
    e.preventDefault();
  });
  c.addEventListener("pointermove", function(e){
    if (!down) return;
    var dx = e.clientX - down.x, dy = e.clientY - down.y;
    down.x = e.clientX; down.y = e.clientY;
    if (down.btn === 2 || e.shiftKey){ self._pan(dx, dy); }
    else {
      self.yaw += dx * 0.008;
      self.pitch = Math.max(-1.45, Math.min(1.45, self.pitch + dy * 0.008));
    }
    self.render();
  });
  c.addEventListener("pointerup", function(){ down = null; });
  c.addEventListener("pointercancel", function(){ down = null; });
  c.addEventListener("contextmenu", function(e){ e.preventDefault(); });
  c.addEventListener("wheel", function(e){
    e.preventDefault();
    self.dist *= Math.exp(e.deltaY * 0.0012);
    self.dist = Math.max(self.bboxRadius*0.4, Math.min(self.bboxRadius*40, self.dist));
    self.render();
  }, {passive:false});
};
})();
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Single-plant page
# ─────────────────────────────────────────────────────────────────────────────
_SINGLE_HTML = r"""<!doctype html>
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
  #ui { position: fixed; left: 0; right: 0; bottom: 0; padding: 10px 14px 14px;
        display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
        background: linear-gradient(transparent, rgba(10,11,14,.85) 40%); }
  #label { min-width: 11em; font-variant-numeric: tabular-nums; }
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
var PLANT = @DATA@;
var viewer = new PCDViewer(document.getElementById('cv'));
viewer.setData(PLANT);
var slider = document.getElementById('slider');
slider.max = PLANT.frames.length - 1;
var label = document.getElementById('label');
var playBtn = document.getElementById('play');
var loopChk = document.getElementById('loop');
var timer = null;

function update(){
  viewer.show(+slider.value);
  label.textContent = PLANT.frames[viewer.cur].name + "  (" + (viewer.cur+1) + "/" + PLANT.frames.length + ")";
}
slider.addEventListener('input', update);

playBtn.addEventListener('click', function(){
  if (timer){ clearInterval(timer); timer = null; playBtn.innerHTML = '&#9654; play'; }
  else {
    playBtn.innerHTML = '&#10074;&#10074; pause';
    timer = setInterval(function(){
      var next = viewer.cur + 1;
      if (next >= PLANT.frames.length){
        next = loopChk.checked ? 0 : viewer.cur;
        if (!loopChk.checked){ clearInterval(timer); timer = null; playBtn.innerHTML = '&#9654; play'; }
      }
      if (next !== viewer.cur){ slider.value = next; update(); }
    }, 450);
  }
});

document.getElementById('size').addEventListener('input', function(e){ viewer.sizeMul = +e.target.value; viewer.render(); });
document.getElementById('ref').addEventListener('change', function(e){ viewer.showRef = e.target.checked; viewer.render(); });
document.getElementById('reset').addEventListener('click', function(){ viewer.reset(); });
window.addEventListener('resize', function(){ viewer.render(); });
update();
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Rendering helpers
# ─────────────────────────────────────────────────────────────────────────────
def render_single(name: str, plant: dict) -> str:
    return (_SINGLE_HTML
            .replace("@TITLE@", name)
            .replace("@RENDERER@", _RENDERER_JS)
            .replace("@DATA@", json.dumps(plant)))


def render_index(names: list[str]) -> str:
    links = "".join(
        f'  <li><a href="{n}/review.html">{n}</a></li>' for n in names
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>fine-crop sequence viz</title>"
        "<style>body{background:#0f1014;color:#d8dae0;font:15px/1.6 system-ui,sans-serif;"
        "padding:32px;max-width:720px}a{color:#8fa3ff}li{margin:4px 0}</style></head><body>"
        "<h3>fine-crop sequence viz</h3><ul>" + links + "</ul></body></html>"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Discovery
# ─────────────────────────────────────────────────────────────────────────────
def discover(in_root: Path, plant: str | None) -> dict[str, list[Path]]:
    """Map ``plant_XX`` -> sorted list of ``*_crop.ply`` paths."""
    by_plant: dict[str, list[Path]] = {}
    for ply in sorted(in_root.rglob("*_crop.ply")):
        p = ply.parent.name
        if plant and p != plant:
            continue
        by_plant.setdefault(p, []).append(ply)
    return {p: sorted(v) for p, v in sorted(by_plant.items())}


def human(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f} MB"
    if n >= 1_000:
        return f"{n / 1_000:.0f} KB"
    return f"{n} B"


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the manual-crop sequence viewer (step 5).")
    parser.add_argument(
        "--in-root", type=Path,
        default=SCRIPT_PATH.parents[2] / "sequences_f32_normalized_crop",
        help="Root of the fine-crop *_crop.ply files (default: ./sequences_f32_normalized_crop).",
    )
    parser.add_argument("--plant", default=None, help="Only this plant's review.html (skips index).")
    parser.add_argument("--viewer-points", type=int, default=150_000,
                        help="Max points per date in the review.html pages (0 keeps all).")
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

    by_plant = discover(root, args.plant)
    if not by_plant:
        print(f"no *_crop.ply files matched under {root}")
        return 2

    order = sorted(by_plant)
    single_only = bool(args.plant)
    written: list[str] = []
    opened: Path | None = None

    for name in (order if not single_only else [args.plant]):
        plys = by_plant[name]
        if filter_spin:
            kept = [p for p in plys if is_spin_annotated(p, spin_root)]
            dropped = len(plys) - len(kept)
            if dropped:
                print(f"  {name}: dropped {dropped} unspun date(s)")
            plys = kept
        if not plys:
            print(f"  {name}: no spin-annotated dates - skipping")
            continue
        plant = pack_plant(name, plys, args.viewer_points, args.seed)
        if not plant:
            continue
        out = root / name / "review.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_single(name, plant), encoding="utf-8")
        written.append(name)
        print(f"  {name}/review.html  {human(out.stat().st_size)}  ({len(plant['frames'])} dates)")
        if single_only:
            opened = out

    if not single_only and written:
        (root / "index.html").write_text(render_index(written), encoding="utf-8")
        print("  index.html")
        opened = root / "index.html"

    if args.open and opened is not None:
        open_in_browser(opened)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
