## 1. colmap and 2dgs recon


## 2. click 8 point to label the circle
```bash
python fit_pot_circle.py --all
```
Fits a circle to 8 rim clicks and normalizes each mesh: pot centre -> origin,
rim -> unit circle in the XY plane. Writes `_normalized.ply` + `_circle.json`
under `sequences_f32_normalized/`.

## 3. flip to +Z (arrow + yes/no)
```bash
python align_pot_orientation.py --all
```
Shows each mesh with a green arrow along +Z (the guessed "up") and the red rim
circle; answer `y` to flip 180 deg about X, `n` to keep. SVD cannot tell which
side of the rim is up, so this settles the sign.

## 4. align the spin: click root -> +X
```bash
conda activate plant
cd Demeter_data
python annotate_plant_root_in_pot.py --all
```
Steps 2-3 fix the rim circle and the +Z sign, but the rotation *about* Z is still
arbitrary per date. Click one point at the plant root/stem; each mesh is rotated
about Z so that heading lands on +X, so every date of a plant shares one heading.
Records a `spin` block in `_circle.json` and rewrites `_normalized.ply` in place.

## 5. coarse crop + review
```bash
python crop_sequences.py --radius 3         
```
coarse crop = keep vertices inside a cylinder of radius `--radius` (in rim-radius
units) around the pot axis, full height. Writes `*_crop.ply` point clouds under
`sequences_f32_normalized_crop/` and a per-plant `review.html` (drag to rotate,
slider scrubs the growth sequence, same camera for every date). `--no-review`
writes pcds only.

## 6. manual fine crop
Copy the coarse crops into `sequences_f32_normalized_crop/` and hand-trim
each `*_crop.ply` (delete stray vertices) to the final plant.

## 7. build viz
```bash
python viz_sequence.py                       # all plants, review.html + index
python viz_sequence.py --plant plant_02      # just one plant's review.html
```
Writes self-contained WebGL viewers into `sequences_f32_normalized_crop/`:
`plant_XX/review.html` (drag = rotate, wheel = zoom, shift+drag = pan, slider +
play scrub the growth sequence; a red unit circle + green +Z axis mark the
labeled frame) and `index.html` (links). No server or CDN — just open a file in
a browser. Dense dates are subsampled (`--viewer-points`) so the files stay small.
