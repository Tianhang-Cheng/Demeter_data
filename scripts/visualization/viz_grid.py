#!/usr/bin/env python3
"""Show every plant's growth sequence at once, in a grid, on ONE screen.

Companion to ``viz_all_sequences.py`` (one plant at a time, switchable) and
``viz_sequence.py`` (one page per plant).  This renders all plants side by side
in a single self-contained HTML page: a responsive grid of tiles, each tile an
independently orbitable/zoomable point-cloud viewer for one plant, with its own
date slider.  A "play all" button advances every plant in lockstep.

It reuses the PLY reader / decimation / quantisation from ``viz_sequence.py``
(same data format and common frame: pot centre at origin, rim = unit circle in
XY, plant along +Z).  Only the front-end differs: one full-screen WebGL canvas
draws every plant into its own viewport via scissor + per-tile camera, so a
single GL context serves all 20 tiles (the browser would otherwise evict GL
contexts past ~16).

Because every plant is embedded in one file, keep ``--viewer-points`` modest.

Examples:
    python scripts/visualization/viz_grid.py                          # all plants -> all_sequences_grid.html
    python scripts/visualization/viz_grid.py --viewer-points 30000    # smaller page
    python scripts/visualization/viz_grid.py --out grid.html --open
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
#  Single-canvas grid renderer (self-contained, one GL context for all tiles)
# ─────────────────────────────────────────────────────────────────────────────
_GRID_RENDERER_JS = r"""(function(){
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
window.GridViewer = function(canvas, opts){
  opts = opts || {};
  var self = this;
  this.canvas = canvas;
  this.dpr = window.devicePixelRatio || 1;
  this.cacheMax = opts.cacheMax || 4;
  this.gap = 6; this.pad = 8; this.topbar = 46;
  this.sizeMul = 1.0; this.shade = 0; this.showRef = true;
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
  this.refPosBuf = gl.createBuffer();
  this.refColBuf = gl.createBuffer();
  this.refCount = 0;
  gl.clearColor(0.059, 0.063, 0.078, 1.0);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LESS);
  this._setReference();
  this.cells = [];
  this.ui = null;
  this._bind();
};
window.GridViewer.prototype.setData = function(plants, order){
  this.plants = plants; this.order = order;
  this.cells = [];
  var gl = this.gl;
  for (var i=0;i<order.length;i++){
    var p = plants[order[i]];
    var bmin = p.bbox[0], bmax = p.bbox[1];
    var r = 0.5 * Math.hypot(bmax[0]-bmin[0], bmax[1]-bmin[1], bmax[2]-bmin[2]);
    r = Math.max(r, 1e-3);
    this.cells.push({
      name: order[i],
      plant: p,
      bboxRadius: r,
      sizeWorld: 0.007 * r,
      cam: { yaw: 0.9, pitch: 0.55, dist: 2.6*r, target: [0, 0, 0] },
      cur: 0, x: 0, y: 0, w: 0, h: 0,
      bufs: { posBuf: gl.createBuffer(), nrmBuf: gl.createBuffer(), colBuf: gl.createBuffer(), count: 0 },
      cache: new Map(),
      ui: null, head: null, slider: null, dateEl: null
    });
  }
  this.layout();
  for (var i=0;i<this.cells.length;i++) this.showCell(i, 0, true);
  this.render();
};
window.GridViewer.prototype._setReference = function(){
  var gl = this.gl, pts = [], cols = [];
  var N = 256;
  for (var i = 0; i < N; i++){
    var a = i / N * 2 * Math.PI;
    pts.push(Math.cos(a), Math.sin(a), 0);
    cols.push(0.95, 0.28, 0.28);
  }
  for (var z = 0; z <= 100; z++){
    pts.push(0, 0, z * 0.03);
    cols.push(0.30, 0.85, 0.42);
  }
  var pos = new Float32Array(pts), col = new Uint8Array(cols);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.refPosBuf);
  gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, this.refColBuf);
  gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
  this.refCount = pts.length / 3;
};
window.GridViewer.prototype.layout = function(){
  var N = this.cells.length;
  var W = window.innerWidth, H = window.innerHeight;
  var gap = this.gap, pad = this.pad, top = this.topbar;
  var cols = Math.max(1, Math.min(N, Math.round(Math.sqrt(N * W / Math.max(1, H - top)))));
  var rows = Math.ceil(N / cols);
  var cw = (W - pad*2 - gap*(cols-1)) / cols;
  var ch = (H - top - pad - gap*(rows-1)) / rows;
  for (var i=0;i<N;i++){
    var col = i % cols, row = Math.floor(i / cols);
    this.cells[i].x = pad + col * (cw + gap);
    this.cells[i].y = top + pad + row * (ch + gap);
    this.cells[i].w = cw;
    this.cells[i].h = ch;
  }
  this._positionUI();
};
window.GridViewer.prototype._positionUI = function(){
  if (!this.ui) return;
  for (var i=0;i<this.cells.length;i++){
    var c = this.cells[i];
    if (!c.ui) continue;
    c.ui.style.left = c.x + 'px';
    c.ui.style.top = c.y + 'px';
    c.ui.style.width = c.w + 'px';
    c.ui.style.height = c.h + 'px';
  }
};
window.GridViewer.prototype.buildUI = function(container){
  var self = this;
  this.ui = container;
  var frag = document.createDocumentFragment();
  for (var i=0;i<this.cells.length;i++){
    var cell = this.cells[i];
    var d = document.createElement('div'); d.className = 'cell-ui';
    var head = document.createElement('div'); head.className = 'cell-head';
    var nm = document.createElement('span'); nm.className = 'cname'; nm.textContent = cell.name;
    var dt = document.createElement('span'); dt.className = 'cdate';
    head.appendChild(nm); head.appendChild(dt);
    var s = document.createElement('input');
    s.type = 'range'; s.className = 'cslider'; s.min = '0'; s.step = '1'; s.value = '0';
    s.max = cell.plant.frames.length - 1;
    d.appendChild(head); d.appendChild(s);
    (function(idx){ s.addEventListener('input', function(){ self.showCell(idx, +s.value); }); })(i);
    frag.appendChild(d);
    cell.ui = d; cell.head = head; cell.slider = s; cell.dateEl = dt;
  }
  container.appendChild(frag);
  this._positionUI();
  for (var j=0;j<this.cells.length;j++) this._updateCellUI(j);
};
window.GridViewer.prototype._updateCellUI = function(i){
  var cell = this.cells[i];
  if (!cell.slider) return;
  var f = cell.plant.frames[cell.cur];
  cell.slider.value = cell.cur;
  cell.dateEl.textContent = f.name + ' (' + (cell.cur + 1) + '/' + cell.plant.frames.length + ')';
};
window.GridViewer.prototype._decode = function(ci, fi){
  var cell = this.cells[ci], f = cell.plant.frames[fi];
  var i16 = new Int16Array(b64buf(f.xyz));
  var i8 = new Int8Array(b64buf(f.nrm));
  var u8 = new Uint8Array(b64buf(f.rgb));
  var n = f.n;
  var bmin = cell.plant.bbox[0], bmax = cell.plant.bbox[1];
  var sx = (bmax[0]-bmin[0])/32767.0, sy = (bmax[1]-bmin[1])/32767.0, sz = (bmax[2]-bmin[2])/32767.0;
  var pos = new Float32Array(n*3), nrm = new Float32Array(n*3);
  for (var k=0;k<n;k++){
    pos[k*3]   = bmin[0] + i16[k*3]*sx;
    pos[k*3+1] = bmin[1] + i16[k*3+1]*sy;
    pos[k*3+2] = bmin[2] + i16[k*3+2]*sz;
    nrm[k*3]   = i8[k*3]/127.0;
    nrm[k*3+1] = i8[k*3+1]/127.0;
    nrm[k*3+2] = i8[k*3+2]/127.0;
  }
  var o = { pos: pos, nrm: nrm, col: u8, n: n };
  var cache = cell.cache;
  if (cache.size >= this.cacheMax) cache.delete(cache.keys().next().value);
  cache.set(fi, o);
  return o;
};
window.GridViewer.prototype._upload = function(ci, o){
  var gl = this.gl, b = this.cells[ci].bufs;
  gl.bindBuffer(gl.ARRAY_BUFFER, b.posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, o.pos, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, b.nrmBuf);
  gl.bufferData(gl.ARRAY_BUFFER, o.nrm, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, b.colBuf);
  gl.bufferData(gl.ARRAY_BUFFER, o.col, gl.STATIC_DRAW);
  b.count = o.n;
};
window.GridViewer.prototype.showCell = function(ci, fi, silent){
  var cell = this.cells[ci];
  if (!cell || !cell.plant) return;
  if (fi < 0 || fi >= cell.plant.frames.length) return;
  cell.cur = fi;
  var o = cell.cache.get(fi);
  if (!o) o = this._decode(ci, fi);
  this._upload(ci, o);
  this._updateCellUI(ci);
  if (!silent) this.render();
};
window.GridViewer.prototype._eye = function(i){
  var cam = this.cells[i].cam;
  var cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  var cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  return [cam.target[0] + cam.dist*cp*sy,
          cam.target[1] + cam.dist*cp*cy,
          cam.target[2] + cam.dist*sp];
};
window.GridViewer.prototype._panCell = function(i, dx, dy){
  var cam = this.cells[i].cam;
  var e = this._eye(i);
  var fx = cam.target[0]-e[0], fy = cam.target[1]-e[1], fz = cam.target[2]-e[2];
  var fl = Math.hypot(fx, fy, fz) || 1; fx/=fl; fy/=fl; fz/=fl;
  var rx = fy, ry = -fx, rl = Math.hypot(rx, ry) || 1; rx/=rl; ry/=rl;
  var ux = -fx*fz, uy = -fy*fz, uz = fx*fx + fy*fy;
  var ul = Math.hypot(ux, uy, uz) || 1; ux/=ul; uy/=ul; uz/=ul;
  var k = cam.dist * 0.0014;
  cam.target[0] += (-rx*dx + ux*dy) * k;
  cam.target[1] += (-ry*dx + uy*dy) * k;
  cam.target[2] += (uz*dy) * k;
};
window.GridViewer.prototype._cellAt = function(x, y){
  for (var i=0;i<this.cells.length;i++){
    var r = this.cells[i];
    if (x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h) return i;
  }
  return -1;
};
window.GridViewer.prototype._resize = function(){
  var c = this.canvas;
  var w = Math.round(c.clientWidth * this.dpr), h = Math.round(c.clientHeight * this.dpr);
  if (c.width !== w || c.height !== h){ c.width = w; c.height = h; }
};
window.GridViewer.prototype.render = function(){
  var gl = this.gl, c = this.canvas;
  this._resize();
  var W = c.width, H = c.height;
  if (W === 0 || H === 0) return;
  gl.viewport(0, 0, W, H);
  gl.disable(gl.SCISSOR_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(this._prog);
  for (var i=0;i<this.cells.length;i++){
    var cell = this.cells[i];
    if (cell.w <= 0 || cell.h <= 0) continue;
    var vx = Math.round(cell.x * this.dpr);
    var vy = H - Math.round((cell.y + cell.h) * this.dpr);
    var vw = Math.round(cell.w * this.dpr);
    var vh = Math.round(cell.h * this.dpr);
    if (vw <= 0 || vh <= 0) continue;
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(vx, vy, vw, vh);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.viewport(vx, vy, vw, vh);
    var cam = cell.cam;
    var proj = perspective(new Float32Array(16), 45*Math.PI/180, vw/vh, cam.dist*0.01, cam.dist*50);
    var view = lookAt(new Float32Array(16), this._eye(i), cam.target, [0, 0, 1]);
    var b = cell.bufs;
    if (b.count > 0){
      gl.bindBuffer(gl.ARRAY_BUFFER, b.posBuf);
      gl.enableVertexAttribArray(this.loc.aPos);
      gl.vertexAttribPointer(this.loc.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, b.nrmBuf);
      gl.enableVertexAttribArray(this.loc.aNormal);
      gl.vertexAttribPointer(this.loc.aNormal, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, b.colBuf);
      gl.enableVertexAttribArray(this.loc.aColor);
      gl.vertexAttribPointer(this.loc.aColor, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.uniformMatrix4fv(this.loc.uView, false, view);
      gl.uniformMatrix4fv(this.loc.uProj, false, proj);
      gl.uniform1f(this.loc.uSizePx, 1.21 * vh * cell.sizeWorld * this.sizeMul);
      gl.uniform1i(this.loc.uShade, this.shade);
      gl.drawArrays(gl.POINTS, 0, b.count);
    }
    if (this.showRef && this.refCount > 0){
      gl.bindBuffer(gl.ARRAY_BUFFER, this.refPosBuf);
      gl.enableVertexAttribArray(this.loc.aPos);
      gl.vertexAttribPointer(this.loc.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.refColBuf);
      gl.enableVertexAttribArray(this.loc.aColor);
      gl.vertexAttribPointer(this.loc.aColor, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.disableVertexAttribArray(this.loc.aNormal);
      gl.uniform1f(this.loc.uSizePx, 2.5 * vh / 900);
      gl.uniform1i(this.loc.uShade, 0);
      gl.depthMask(false);
      gl.drawArrays(gl.POINTS, 0, this.refCount);
      gl.depthMask(true);
    }
  }
  gl.disable(gl.SCISSOR_TEST);
};
window.GridViewer.prototype._bind = function(){
  var self = this, c = this.canvas, down = null, cellIdx = -1;
  c.addEventListener("pointerdown", function(e){
    var r = c.getBoundingClientRect();
    cellIdx = self._cellAt(e.clientX - r.left, e.clientY - r.top);
    if (cellIdx < 0) return;
    down = {x: e.clientX, y: e.clientY, btn: e.button};
    if (c.setPointerCapture){ try{ c.setPointerCapture(e.pointerId); }catch(_){} }
    e.preventDefault();
  });
  c.addEventListener("pointermove", function(e){
    if (cellIdx < 0 || !down) return;
    var dx = e.clientX - down.x, dy = e.clientY - down.y;
    down.x = e.clientX; down.y = e.clientY;
    var cam = self.cells[cellIdx].cam;
    if (down.btn === 2 || e.shiftKey){ self._panCell(cellIdx, dx, dy); }
    else {
      cam.yaw += dx * 0.008;
      cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch + dy * 0.008));
    }
    self.render();
  });
  c.addEventListener("pointerup", function(){ down = null; cellIdx = -1; });
  c.addEventListener("pointercancel", function(){ down = null; cellIdx = -1; });
  c.addEventListener("contextmenu", function(e){ e.preventDefault(); });
  c.addEventListener("wheel", function(e){
    e.preventDefault();
    var r = c.getBoundingClientRect();
    var i = self._cellAt(e.clientX - r.left, e.clientY - r.top);
    if (i < 0) return;
    var cam = self.cells[i].cam, br = self.cells[i].bboxRadius;
    cam.dist *= Math.exp(e.deltaY * 0.0012);
    cam.dist = Math.max(br*0.4, Math.min(br*40, cam.dist));
    self.render();
  }, {passive:false});
};
window.GridViewer.prototype.onResize = function(){
  this.layout();
  this.render();
};
})();
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Grid page
# ─────────────────────────────────────────────────────────────────────────────
_GRID_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
  :root { color-scheme: dark; }
  html, body { margin: 0; height: 100%; overflow: hidden; background: #0f1014;
               font: 13px/1.4 system-ui, sans-serif; color: #d8dae0; }
  #cv { position: fixed; left: 0; top: 0; width: 100vw; height: 100vh;
        display: block; cursor: grab; touch-action: none; }
  #cv:active { cursor: grabbing; }
  #top { position: fixed; top: 0; left: 0; right: 0; height: 46px; z-index: 3;
         display: flex; gap: 10px; align-items: center; padding: 0 14px;
         background: #14161d; border-bottom: 1px solid #23252e; }
  #title { font-weight: 600; color: #9aa1b4; white-space: nowrap; }
  #count { color: #6b6f7c; white-space: nowrap; margin-left: auto; }
  #overlay { position: fixed; left: 0; top: 0; width: 100%; height: 100%;
             z-index: 2; pointer-events: none; }
  .cell-ui { position: absolute; pointer-events: none; }
  .cell-head { position: absolute; top: 0; left: 0; right: 0; padding: 3px 8px;
               font-size: 11px; color: #c7cbd6; display: flex; justify-content: space-between;
               background: linear-gradient(rgba(10,11,14,.8), transparent); }
  .cell-head .cdate { color: #7c8294; font-variant-numeric: tabular-nums; }
  .cell-ui .cslider { position: absolute; left: 6px; right: 6px; bottom: 6px;
                      height: 22px; width: calc(100% - 12px); margin: 0;
                      z-index: 6; pointer-events: auto; cursor: pointer;
                      accent-color: #6c8cff; }
  button { background: #23252e; color: #d8dae0; border: 1px solid #343848;
           border-radius: 6px; padding: 5px 12px; cursor: pointer; }
  button:hover { background: #2c2f3b; }
  label.c { display: flex; gap: 6px; align-items: center; white-space: nowrap; }
  #hint { position: fixed; bottom: 2px; right: 10px; color: #555967; font-size: 11px; z-index: 3; }
</style>
</head>
<body>
<canvas id="cv"></canvas>
<div id="overlay"></div>
<div id="top">
  <span id="title">all sequences</span>
  <button id="playall">&#9654; play all</button>
  <button id="resetall">reset all</button>
  <label class="c">date all<input type="range" id="global" min="0" max="100" step="1" value="0" style="width:150px"></label>
  <span id="gval" style="min-width:34px; color:#9aa1b4;">0%</span>
  <label class="c">size<input type="range" id="size" min="0.2" max="6" step="0.1" value="1" style="width:90px"></label>
  <label class="c"><input type="checkbox" id="ref" checked>circle / dir</label>
  <span id="count"></span>
</div>
<div id="hint">drag tile = rotate &middot; wheel = zoom &middot; shift+drag = pan</div>
<script>@RENDERER@</script>
<script>
var PLANTS = @DATA@;
var ORDER = @ORDER@;
var viewer = new GridViewer(document.getElementById('cv'));
viewer.setData(PLANTS, ORDER);
viewer.buildUI(document.getElementById('overlay'));
document.getElementById('count').textContent = ORDER.length + ' plants';

// Global date bar: maps a normalized growth stage (0..100%) onto every plant.
var globalBar = document.getElementById('global');
var gval = document.getElementById('gval');
globalBar.addEventListener('input', function(){
  var pct = +globalBar.value;
  gval.textContent = pct + '%';
  var cells = viewer.cells;
  for (var i = 0; i < cells.length; i++){
    var len = cells[i].plant.frames.length;
    viewer.showCell(i, Math.round(pct / 100 * (len - 1)), true);
  }
  viewer.render();
});

var playAllBtn = document.getElementById('playall');
var timer = null;
playAllBtn.addEventListener('click', function(){
  if (timer){ clearInterval(timer); timer = null; playAllBtn.innerHTML = '&#9654; play all'; }
  else {
    playAllBtn.innerHTML = '&#10074;&#10074; pause';
    timer = setInterval(function(){
      var cells = viewer.cells;
      for (var i = 0; i < cells.length; i++){
        var len = cells[i].plant.frames.length;
        viewer.showCell(i, (cells[i].cur + 1) % len, true);
      }
      viewer.render();
    }, 450);
  }
});

document.getElementById('resetall').addEventListener('click', function(){
  for (var i = 0; i < viewer.cells.length; i++){
    var c = viewer.cells[i];
    c.cam.yaw = 0.9; c.cam.pitch = 0.55; c.cam.dist = 2.6 * c.bboxRadius; c.cam.target = [0, 0, 0];
  }
  viewer.render();
});
document.getElementById('size').addEventListener('input', function(e){ viewer.sizeMul = +e.target.value; viewer.render(); });
document.getElementById('ref').addEventListener('change', function(e){ viewer.showRef = e.target.checked; viewer.render(); });
window.addEventListener('resize', function(){ viewer.onResize(); });
</script>
</body>
</html>
"""


def render_grid(plants: dict[str, dict]) -> str:
    order = sorted(plants)
    return (_GRID_HTML
            .replace("@TITLE@", "all growth sequences")
            .replace("@RENDERER@", _GRID_RENDERER_JS)
            .replace("@DATA@", json.dumps(plants))
            .replace("@ORDER@", json.dumps(order)))


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show all plants' sequences in one grid HTML page.")
    parser.add_argument(
        "--in-root", type=Path,
        default=SCRIPT_PATH.parents[2] / "sequences_f32_normalized_crop",
        help="Root of the fine-crop *_crop.ply files (default: ./sequences_f32_normalized_crop).",
    )
    parser.add_argument("--out", type=Path, default=None,
                        help="Output HTML path (default: <in-root>/all_sequences_grid.html).")
    parser.add_argument("--viewer-points", type=int, default=40_000,
                        help="Max points per date embedded in the page (0 keeps all). Lower = smaller page.")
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

    out = (args.out or (root / "all_sequences_grid.html")).resolve()
    html = render_grid(plants)
    out.write_text(html, encoding="utf-8")
    print(f"  -> {out}  {vz.human(out.stat().st_size)}  ({len(plants)} plants)")

    if args.open:
        vz.open_in_browser(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
