# Constrained Sketch: solver and UI design (Phase 2)

Phase 2 of the dimensions proposal: an opt-in Constrained Sketch with our own
solver. Free sketching stays the default; a sketch only gets relations when
the user switches Constrain on for it. This note covers the data model, the
solver (milestone 1) and the UI on top of it (milestone 2, at the end).

Code: `blender_nurbs/sketchsolve.py` (pure numpy: core, relations, the
planar sketch model), `blender_nurbs/sketch.py` (the record on a curve
object, reading curves as a sketch), `blender_nurbs/sketchui.py` (the UI),
`tests/test_sketchsolve.py`, `tests/test_sketchui.py`.

## Decisions this builds on

1. **The solver works in the sketch's own frame.** A sketch is one curve
   object; its local XY plane is the sketch plane, its local origin the
   sketch origin. The solver only ever sees local coordinates, so moving or
   rotating the object never re-solves anything. Horizontal and vertical mean
   the sketch's X and Y. A uniform object scale multiplies the shown
   dimension values (scaling a sketch scales its dimensions); a non-uniform
   scale is refused until it is applied. Geometry of other objects, when
   referenced later, is projected into the sketch frame at solve time and
   enters as constants.
2. **Each sketch has its own origin and X / Y axes** as things to relate to:
   `"O"`, `"X"`, `"Y"` can stand wherever a point or a line can (on origin,
   on axis, parallel to an axis, distance from an axis). There is no global
   tree of datum planes.
3. **The core has no dimension built in.** It solves scalar unknowns under
   scalar equations. The relation formulas work on points of any dimension:
   they only use dot products and the two axes of the plane a relation is
   measured in. Milestone 1 ships the planar sketch (two unknowns per point,
   the plane's own coordinates). The same rows run on 3D points held on a
   tilted plane (tested), which is the route to 3D relations between curves
   on different planes (2b, later).

## Data model

One JSON record in the ID property `nproto_sketch` of the **curve data
block** (`obj.data`):

```
{"v": 1, "next": 23,
 "points": {"1": [u, v], ...},                    doubles, sketch-plane coordinates
 "curves": {"5": {"t": "line", "p": [1, 2]},
            "9": {"t": "arc", "c": 6, "s": 7, "e": 8, "r": 2.5},     counter-clockwise s -> e
            "12": {"t": "circle", "c": 11, "r": 4.0}},
 "relations": [{"id": 13, "t": "horizontal", "on": [5]},
               {"id": 14, "t": "tangent", "on": [5, 9], "side": 1},
               {"id": 15, "t": "distance", "on": [1, 2], "value": 20.0}],
 "splines": [{"kind": "segs", "curves": [[5, 0], [9, 1]], "cyclic": false}, ...]}
                                                  which spline shows which curves ([curve, reversed])
```

- Points, curves and relations share one id counter (`next`), so a reference
  is never ambiguous and an id is never reused. A relation's id is also its
  age: the order relations were added in.
- The record is the truth, in double precision. Blender's spline points are
  single precision, so the splines are a written copy (the same exact
  constructions the drawing tools use: degree-1 polylines, rational quadratic
  arcs, the 8-point circle). Extrude, Revolve and the rest read the splines
  as they do today, so a driving dimension reaches the 3D body through the
  existing history with no new code.
- Signs are stored with the relation (`side`, `mode`, `sign`): which side of
  a line an arc's centre is on, inside or outside tangency, which way a
  signed distance points. They are read from the geometry once, when the
  relation is made, and never guessed again.
- A driving dimension is a relation with a `value`. Its drawing (where the
  dimension line sits, style) stays a Phase 1 pin in `Scene.nproto_pins`; the
  pin names the sketch object and the relation id, the relation holds the
  number.

**Undo, copies, files.** An ID property is part of Blender's undo, is saved
with the file, and is copied with the data block, so a duplicated sketch
keeps its relations and linked duplicates share one sketch in two places.
Nothing has to be rebuilt after loading. Edit Mode undo restores the splines
but not ID properties, so the two can disagree; the rule is *the splines
win*: when a spline point differs from the record's rounded value, it is
taken as a moved point (a drag target) and the sketch re-solved. The same
rule lets the user move CVs freely with Blender's own tools. (Built in the
next milestone; milestone 1 always writes the splines from the record.)

**File load.** Milestone 1 keeps no module-level state: the record is parsed
for each solve. Any cache added later (a parsed sketch, glyph hit boxes, the
drag's start state) must be registered in `fileload.py`.

## Unknowns

- A point: 2 unknowns (sketch plane) or 3 (free in space, later).
- A line: its two end points. 4 freedoms.
- A circle: centre point and radius. 3 freedoms.
- An arc: centre, start and end points and the radius, with two built-in
  rows `|S - C| = r`, `|E - C| = r`. 7 unknowns, 5 freedoms. Keeping the
  radius as its own unknown lets tangent, radius and concentric relations
  treat arcs and circles alike, and keeping all three points as plain points
  lets arc ends merge with line ends.

Before solving:

- **Lengths are divided by the sketch size**, rounded to a power of two (so
  the scaling itself is exact). All tolerances are then plain numbers, the
  same for a millimetre part and a building.
- **Coincident points are merged** into one unknown pair (union-find, in the
  order the relations were made). Joined ends are then identical, not equal
  to rounding, so chains stay closed for the kernel. Two points joined while
  still apart get two plain rows for that one solve, so they are brought
  together in guarded sub-steps like everything else, and are merged from
  then on.
- **The sketch is split into independent pieces** (unknowns that share no
  row are in different pieces). Each piece is solved, diagnosed and reported
  on its own, so a conflict in one corner does not freeze the rest, and a
  drag only re-solves the piece it touches.

## Relations and their rows

One scalar row per freedom removed, each with a hand-written gradient
(checked against finite differences in the tests). With `u` a line's unit
direction, `cross(a, b)` the plane's signed area, `C, r` a centre and radius:

| Relation | Row(s) |
|---|---|
| coincident, point to point | merged, no row |
| coincident with the origin | `P.x = 0`, `P.y = 0` |
| on: point on a line or axis | `cross(u, P - A) = 0` |
| on: point on a circle or arc | `|P - C| - r = 0` |
| horizontal, vertical | `(B - A).y = 0`, `(B - A).x = 0` |
| parallel | `cross(u1, u2) = 0` (sine of the angle) |
| perpendicular | `u1 . u2 = 0` (cosine) |
| angle | `wrap(atan2(cross(u1, u2), u1 . u2) - a) = 0` |
| distance or length, point to point | `|B - A| - d = 0` |
| distance along an axis | `(B - A).x - s d = 0`, `s` the stored sign |
| distance, point to line | `cross(u, P - A) - s d = 0` |
| radius | `r - R = 0` |
| tangent, line and circle | `cross(u, C - A) - s r = 0`, `s` the stored side |
| tangent, two circles | `|C2 - C1| - (s1 r1 + s2 r2) = 0`, signs by mode (outside, 2 in 1, 1 in 2) |
| tangent where the two share a point P | line: `(P - C) . u = 0`; circles: `cross(P - C1, P - C2) = 0` |
| tangent in a free-form curve's middle | shared point: `cross(d1, d2) = 0` of the two unit directions there; none: the curve's stationary point is on the line / one radius from the centre; two curves: no gap where they run side by side (Milestone 5) |
| curvature in a free-form curve's middle | a curve's end there: `k1 - k2 = 0`; an arc at a shared point: `k cross(T, C - P) - 1 = 0`; a line at a shared point: tangent, and `k = 0`; no shared point: the line through and along the curve's inflection, the circle's centre one radius across the curve where `k = +-1/r` (two rows each) |
| midpoint: point at a line's middle | `cross(u, P - A) = 0`, `(P - (A + B)/2) . u = 0` |
| equal, two lines | `|B1 - A1| - |B2 - A2| = 0` |
| equal, two arcs or circles | `r1 - r2 = 0` |
| fix | `P.x = x0`, `P.y = y0` (the place it had) |
| symmetric: P, Q about a line | `(Q - P) . u = 0`, `cross(u, (P + Q)/2 - A) = 0` |

A line can also be given as two points `[p, q]` in horizontal, vertical,
parallel, perpendicular, length, angle, distance and on, so two points can
be level with no line between them.

Three choices matter:

- **The angle row is the angle itself**, not its sine, so it has one root. A
  sine form is also satisfied half a turn away.
- **Tangency at a shared point needs its own row.** When a line ends on the
  arc it is tangent to, "the centre is one radius from the line" and "the
  end point is on the circle" have the same gradient at the solution: the
  Jacobian loses rank exactly where the sketch is right, the solver crawls
  and the freedom count is wrong. So when the two curves share a point (a
  merged end, or a point that is `on` both), the row is "the radius at P is
  square to the line", or "P and the two centres are in line". The choice is
  made from the sketch's structure, not from numbers, so it never changes
  between runs.
- **Parallel and perpendicular rows are unitless** (sine, cosine), length
  rows are lengths in sketch-size units. Every gradient is then of order 1,
  which is what makes one rank tolerance meaningful.

## The solve step

Damped Newton with the least-norm step. For the piece's rows `r(x)` and
Jacobian `J` (rows = equations):

1. Factor `Jᵀ = Q R` by orthogonalising the rows of `J` one after another,
   **in priority order** (built-in arc rows first, then relations by age).
   A row whose remainder, after removing what the earlier rows span, is
   below `1e-8` of its own length is *dependent*: it gets no column in `Q`
   and takes no part in the step.
2. The step is `dx = -Q R⁻ᵀ r` over the independent rows: of all steps that
   satisfy the linearised relations it is the shortest, so an under-defined
   sketch moves as little as possible and does not wander. `J Jᵀ` is never
   formed (it squares the condition number).
3. Backtrack (halve the step) until the independent rows' residual drops,
   and cap a step at half the sketch size.
4. Stop when every independent row is below `1e-11` (in sketch-size units),
   then take the one further step that is already computed: Newton doubles
   its digits per step, so the result is exact to rounding.

The numpy prototype orthogonalises densely per piece (Gram-Schmidt twice,
which is as orthogonal as Householder). The C++ port does the same with a
sparse Householder QR of `Jᵀ` in the kernel extension (Eigen is already in
`third_party/`), with the same rule: natural column order, a column whose
diagonal falls under the tolerance is dead. One-unknown rows (a radius
dimension, a point on an axis) can then be substituted away before the
factorisation; the prototype keeps them as rows, which Newton solves in one
step.

**Weights.** Scaling a column of `J` by `1/sqrt(w)` makes the step minimise
`sum w dx²` instead. Dragging uses this (below); it is also the hook for
"this curve should rather stay where it is".

## No flipping

Newton from a far start lands on whichever solution is nearest in its own
sense, which is how arcs turn over and tangencies jump inside. Four defences:

1. **Start from the last state.** Always; never from a fresh guess.
2. **Signed forms.** The rows above carry the stored side, mode and sign, so
   the mirrored solution does not satisfy them.
3. **Sub-steps.** A solve does not jump to the new targets. With `r0` the
   residual at the start, it follows `r(x) = (1 - t) r0` for `t` from 0 to 1:
   at `t = 0` the current sketch is an exact solution, and for a dimension
   row this is just the value running from what it measures now to what was
   typed. The first sub-step is sized from `|r0|` (about 14 degrees or a
   quarter of the sketch at a time), doubles after a success and halves
   after a failure.
4. **Guards.** After each sub-step, orientations that no row protects are
   compared with the sub-step's start: every radius stays positive; an arc's
   sweep stays inside (0, 360) and does not jump (its ends may not cross);
   at a shared-point tangency the centre stays on its stored side and two
   arcs stay inside or outside each other; a satisfied parallel or
   perpendicular keeps its sense. A sub-step that breaks a guard counts as
   failed and is halved.

If the sub-steps shrink to nothing, the target cannot be reached without a
flip or at all (a triangle with sides 1, 1, 5). The piece is put back to its
last state and the relations that were being moved are reported.

## Dragging

A drag is the same path with a moving target: at each sub-step the dragged
unknowns are set to `start + t (mouse - start)` and their columns are made
heavy (weight 10⁸), then the piece is solved. Heavy columns hardly move, so
the dragged point stays under the mouse and the rest gives way by the
shortest step. A last pass puts the dragged point exactly on the mouse with
only the rest free to move, and is kept when the relations allow that spot.
When the mouse asks for
something the relations forbid, the heavy point gives way as little as it
must: a point held on an axis slides along it to the foot of the mouse; a
fully fixed point does not move. A drag that would flip something stops at
the last good sub-step, so the sketch is always consistent while dragging.

Each mouse move starts from the previous move's result. Drags are therefore
continuous (a fixed-length line follows its dragged end like a trailer) but
not reversible to the digit; Esc puts back the state the drag started from.
Dragged can be points (one, or a line's two for a body drag) and radii (a
circle's rim).

## Freedoms, redundancy, conflicts

Diagnosed at the solved state, on the unweighted Jacobian, per piece:

- **DOF = unknowns − rank(J)**, rank being the number of independent rows.
- **Which unknowns are still free:** unknown `j` is fixed when row `j` of
  `Q` has length 1 (the null space has nothing there). A curve is fully
  defined when all its unknowns are. This gives the colour states.
- **A dependent row** whose own equation holds (below `1e-7`) is
  *redundant*; one that does not hold is *conflicting*. Its *group* is the
  earlier relations it depends on (non-zero coefficients of its gradient in
  terms of theirs).
- **The suggestion is the dependent relation itself.** Because rows are
  taken in a fixed order, that is always the newest relation of its group:
  the last one added that clashes with what was already there. No pivoting
  by size, no randomness, so the same sketch names the same relation on
  every run and every machine. Older relations win, so adding a conflicting
  relation does not disturb the sketch.
- Point-to-point coincidences are applied before the rows, in age order: one
  joining two points that are already joined is redundant.

Known limit: rank is measured at the solved state. In a special position
(everything on one line, a zero-length edge) a relation can look dependent
there and not elsewhere. FreeCAD and SolveSpace share this; a later step can
confirm at a slightly moved state before reporting.

## Milestone 1

- `sketchsolve.py`: the core (rows, pieces, factorisation, Newton path,
  guards, drag, diagnosis) and the planar `Sketch` of points, lines, arcs and
  circles with: coincident, on (line, circle, axis), horizontal, vertical,
  parallel, perpendicular, tangent (line-arc, arc-arc, both forms), distance
  (point-point, along an axis, point-line), length, angle, radius, and the
  origin and axes as targets.
- `sketch.py`: the record on a curve object, writing the splines, solving
  an object, the scale rule.
- Added with the UI: midpoint, equal, fix, symmetric, lines given as two
  points; `check(loose=True)` (names relations that depend on older ones
  before the sketch is solved; used when a dimension is tried); a guard
  that a line keeps a length (level and upright at once would otherwise
  "hold" on a line shrunk to a point).
- Not yet: NURBS curves (G0 to G2 ends, rigid or scalable), variables,
  references to other objects, 3D relations (2b).

## Numbers (milestone 1, numpy, Apple Silicon)

`tests/test_sketchsolve.py`: 72 checks, 1.6 s under Blender, 150 MB.

| Sketch | Unknowns | Dimension edit and solve | One drag move |
|---|---|---|---|
| Rectangle, fully defined | 8 | 0.4 ms | 0.3 ms |
| Slot (2 lines, 2 arcs, 4 tangencies) | 14 | 0.6 ms | |
| 25 rectangles sharing sides, one piece | 104 | 4 ms | 6 ms |
| 100 rectangles sharing sides, one piece | 404 | 26 ms | 35 ms |

- Solved values are exact to rounding: the slot's six points are within
  3e-16 of their true places; a dragged corner is on the mouse to the bit.
- Every row's gradient matches finite differences to 1e-9, in 2D and on 3D
  points in a tilted plane.
- The report (redundant, conflicting, suggestion) is identical from 12
  random starting positions with the relation list shuffled.
- What the defences buy: the same radius and distance edits with one Newton
  solve straight to the target and no guards leave the slot and the fillet
  corner right (the signed rows are enough there), but put the belt (two
  lines tangent to two circles, where four tangent lines exist) on a wrong
  tangent or fail in 4 of 6 edits. With sub-steps and guards: 0 of 24.

A piece is dense in the prototype, so cost grows with the cube of a piece's
size: fine to a few hundred unknowns per piece, the reason for the sparse
C++ port beyond that.

## Milestone 2: the UI

Code: `blender_nurbs/sketchui.py` (operators, overlay, the dimensions),
the object-level functions in `sketch.py`, hooks in `drawtools.py`,
`drawshapes.py`, `annotate.py` and `draw.py`. Tests: `tests/test_sketchui.py`
(headless), `tests/test_sketch_gui.py` (a second Blender with simulated mouse
and keys; not in CI).

### The current sketch

There is no "sketch mode" and no scene-level state. The **current sketch** is
the active object when it is selected, in Object Mode, and carries a record.
While one is current:

- the drawing tools and Annotate work on its plane and along its axes
  (`SketchMixin._work` returns the sketch's frame in place of the work plane);
- its origin is a snap point, drawn with its X and Y axis lines;
- Draw Line, Rectangle, Circle, Arc, Slot and Polygon draw into it;
- the header shows its state, and the overlay its colours and glyphs.

Selecting something else is all it takes to leave it.

### Constrain

`nproto.sketch_constrain` (Create Curves > Draw, and the
Constrained Sketch panel), by what is selected:

| Selected | Result |
|---|---|
| nothing | an empty sketch on the active work plane (the world's XY plane at the origin when the World is active), made current |
| plain curve objects | one sketch object: the active curve's object keeps its name and history, the others are joined into it |
| one sketch and plain curves | the curves are brought into the sketch (`sketch.absorb`); its relations stay |
| one sketch, in step | Constrain off: the record goes, the curves stay as they are, dimensions become plain annotations at their last places |
| one sketch whose splines were edited by hand | the curves are read again |

**What is read** (`sketch.read_curves`): POLY and order-2 NURBS splines as
lines; order-3 NURBS splines with Bezier knots as 3-CV pieces, each a line
(collinear) or a circle arc; consecutive arc pieces about one centre are one
arc, a full closed run a circle. These are the forms our own tools write
(Draw Line, Rectangle, Slot, Circle, Arc, Polygon). Every other NURBS spline
is a free-form curve (milestone 3). Curves that leave the plane, and Bezier
(handle) splines, refuse the whole Constrain with a message; nothing is
changed.

Two traps that cost time here:

- **The arc's centre comes from its points, not from its weight.** The
  weight is a float32 `cos(half sweep)`; a centre computed from it is off in
  the 8th digit and a radius of 1.5 read as 1.49999994. The centre is where
  the radius at the first point (square to its tangent leg) meets the
  bisector; the weight is only checked.
- **Coordinates are read as the shortest decimal of the float32** (`2.7`,
  not `2.700000048`) when the sketch keeps the object's own frame, so the
  record holds the numbers the user typed.

**Which frame** (`sketch.frame_for`): the active work plane when the curves
lie on it; else the active object's own XY plane when they lie in it (the
object is not moved); else a plane fitted to the points, X along the first
line, the object's origin dropped onto it. The curves stay where they are in
the world in every case.

### Relations kept from geometry

`sketch.infer` looks at new curves against the whole sketch and adds what is
*exactly* there. The tolerance is `DRAWN_TOL` 1e-9 of the sketch's size for
curves drawn with snaps (doubles), `READ_TOL` 1e-5 for existing curves
(float32). Kept:

- ends that meet, shared centres, a centre on an end: coincident;
- an end on another line or arc: on, or midpoint when it is the middle;
- a line along the sketch's X or Y: horizontal, vertical;
- a line and an arc, or two arcs, that meet tangentially: tangent;
- two lines that meet at a right angle and are not already level / upright:
  perpendicular;
- parallel only for lines drawn with Draw Line's **A** lock (two lines that
  happen to run the same way keep nothing);
- a point on the sketch's origin.

Not kept: 15 degree steps other than level and upright (an angle dimension
does that), equal lengths, points on the axes.

After adding, the sketch is solved, and every new relation that `solve`
reports as redundant, conflicting or unsolved is taken out again, newest
first. So a rectangle keeps horizontal x 2 and vertical x 2 and not four
perpendiculars on top, and the freedom count stays honest.

`Curve.nproto_sketch_auto` ("Relations from Snaps", the panel, **A** in the
Sketch tool) switches this off per sketch: then only joined ends are kept.

### Colours, glyphs, the counter

`sketchui.reading(obj)` caches the loaded sketch, `check()` and the display
polylines per object, keyed on the raw record and the splines' shape.

- Curves and points: **blue** with freedoms left, **near-black** when every
  unknown of theirs is fixed, **red** in a conflict. A piece counts as fixed
  from the solver's `free` mask, so half a sketch can already be dark.
- Header (viewport, Analyze area) and panel: `N DOF`, `Fully defined`,
  `Conflict`, `Edited` (splines changed by hand: Constrain reads them
  again), plus `· n redundant`.
- One glyph per relation at its curve (two-curve relations at both), stacked
  when several sit on one curve: ● coincident, `on`, H, V, //, ⊥, T, M, =,
  Fix, Sym. Red: conflicting or not reachable; orange: redundant; a white
  frame marks the one the solver suggests removing.

A relation that the solver cannot reach (horizontal on a side that is held
upright) is **kept**, not refused: the sketch says Conflict and marks it.
`check()` therefore reports rows that do not hold as `unsolved` even when it
does not step.

### The Sketch tool

`nproto.sketch_edit` (Relations). Hover priority: a dimension's label, a
glyph, a point, a curve or axis.

| Input | Does |
|---|---|
| drag a point | it follows the mouse, the rest moves as little as possible (`drag`) |
| drag a line / an arc or circle | both ends follow / the radius follows |
| click a point, curve, axis | picks it (again: unpicks) |
| H V C P N T E M F S | horizontal, vertical, coincident / on, parallel, perpendicular, tangent, equal, midpoint, fix, symmetric between the picks; the hint panel lights the ones that apply |
| click a glyph, or X over one | removes that relation |
| click a driving dimension's label | type a value, Enter |
| Ctrl-click a dimension's label | driving / reference |
| A (nothing picked) | relations from snaps on / off |
| Esc | drops the picks, then ends; right click and Enter end |

Each change is its own undo step. View navigation passes through.

### Drawing into the sketch

- **Draw Line** hands its segments to `sketchui.take_lines` with the lock
  used for each (`A` matters). New points placed on each other exactly share
  one id, so a closed polyline is closed in the record with no extra
  relation.
- **Rectangle, Circle, Arc, Slot, Polygon** make their object as always and
  `sketchui.take_object` brings it into the sketch when it lies on the
  plane. The shape's own object (and its editable primitive parameters) is
  gone then: later size changes are drags or dimensions.
- A curve drawn off the plane, or a free-form one (CV Curve), stays a free
  curve object and says so.

### Driving dimensions are the Phase 1 pins

No second dimension system. A pin placed on a sketch (`sketchui.adopt`, from
`annotate._commit`):

1. Its anchors are tied to the sketch (`attach`): `"sk": point id | "O" |
   curve id` in the anchor ref. Phase 1's point picks on curve corners are
   world points with no object, so `attach` matches them to sketch points by
   position, preferring the current sketch. `annotate.anchor` asks
   `sketchui.live_ref` for the live position, so the dimension follows drags
   and solves. A Linear pin's frame is rebased to the sketch, so horizontal
   stays the sketch's X when the object is turned.
2. A relation with the measured value is tried (`bind`): Linear h / v ->
   distance along an axis, Aligned -> distance, Radius / Diameter -> radius,
   Angle (two lines, or three points) -> angle, Length (of one line) ->
   length. The relation stores `"pin"`, the pin `"drive": {obj, rid}`.
3. When it would over-define the sketch (`check(loose=True)` names it), it
   is removed again and the pin stays a **reference**: it still follows, it
   just does not drive. The report says which it became.

`set_dim` takes what a length or angle field takes: a number, a unit
(`250cm`), a pin's name (`=D1/2`). A value the sketch cannot reach is put
back with a message. A value typed with a name is kept as an expression
(milestone 3). Deleting a pin removes its relation (`prune`, called from all
three delete paths).

Units and scale: values are world lengths; `sketch.py` divides by the
object's uniform scale, so a typed 8 m is 8 m on a sketch scaled x 2.

### Points moved by hand

"The splines win": `sketch.sync(obj)` compares the splines with what the
record would write. Same shape, points elsewhere -> `"moved"`: those points
become a drag, so the relations hold again and the rest follows. Another
shape -> `"edited"`: the state says so and Constrain reads the curves again.
It runs at the start of every sketch action and from the panel's Solve. In
Edit Mode it runs on every depsgraph update (milestone 3).

### File load

`fileload.py` empties `sketchui._state`, `GLYPHS` and `EXPR_BAD` and resets
`_tool`.

## Milestone 3: free-form curves, variables, live editing, references

### Free-form curves

A curve of type `spline` keeps a NURBS spline as it is: its CVs are sketch
points (2 unknowns each), its weights, order and knot flags are constants.
CV Curve and the Ellipse draw into the current sketch through
`sketchui.take_object`; Constrain reads any NURBS spline that is not lines
and circle arcs as one.

**End relations** exist for an open curve with Endpoint knots, at a point it
shares with the other curve (a joined end, or an end held `on` it). With
`P0, P1, P2` the first CVs inward and `t = P1 - P0`:

| Relation | Row(s) |
|---|---|
| tangent (G1) to a line | `cross(t, u) = 0`, the sense kept |
| tangent to an arc or circle | `(P0 - C) . t = 0` (square to the radius), the centre's side kept |
| tangent to another curve's end | `cross(t, t2) = 0`, the joint kept smooth or a cusp as it was |
| curvature (G2) to a line | G1, and `P2` on the line through `P0, P1` |
| curvature to an arc | G1, and `f k - s / r = 0` |
| curvature to another curve's end | G1, and `f k + s f2 k2 = 0` |

`k = cross(P1 - P0, P2 - P1) / |P1 - P0|^3` and the curve's end curvature is
`f k` with `f = (p - 1)/p * u1/u2 * w0 w2 / w1^2` (`p` the degree, `u1, u2`
the first two knot spans from the end, `w` the weights). `f` is a constant
of the spline, read from Blender's knots (`_knots`, checked against
`geom.blender_knots` and against the evaluated curve in the tests).

G2 to a line is not written as "curvature = 0": Newton then lowers the
curvature by stretching the first leg past the third CV. "The third CV on
the line" has no such way out.

**Rigid / Scalable** (D-Cubed's idea). A free curve of n CVs has 2n
freedoms, which drowns the freedom count of a sketch that only wants to
place a styled curve. In either mode every CV is tied to two of them (the
first, and the one farthest from it) by the linear rows
`P_i - P_a - M_i (P_b - P_a) = 0`, `M_i` the similarity that maps the kept
shape's `a -> b` leg onto `a -> i`. That leaves 4 freedoms (Scalable);
Rigid adds `|P_b - P_a| = L` for 3. The rows are built-in (priority 0), so a
relation that fights the shape is the one reported.

**An arc's length** drives as `r * sweep - L = 0` (`length` on an arc).

**15 degree steps.** A line drawn with Shift at a whole step keeps
`angle(X, line) = step` when it goes into the sketch (`infer(steps=True)`).

### Variables and expressions

`variables.py` keeps a scene table `[{name, expr}]` (JSON in the scene's
`nproto_vars`). `measurefield.expand` substitutes a variable's text in
brackets before pins are substituted, so a variable can hold a length with
its unit, a number, or an expression of variables and pins; the field it is
used in decides how the result is read. A name can't be a unit, a pin's
label or malformed, and a variable can't lead back to itself.

A sketch dimension typed with any name stores `"expr"` on its relation.
`sketchui.refresh` evaluates every such relation, sets the ones whose value
changed and solves their sketches, and repeats while values still change (a
dimension that follows another: `=D1/2`), at most 8 rounds: one that never
settles is reported as following itself. It runs after a typed dimension, a
variable change, a drag's release and Solve. An expression without a value
(a name that is gone, no solution) leaves the dimension where it was and is
listed in `EXPR_BAD` for the panel and the pin's colour.

It does not run on every depsgraph update: a dimension on a measurement of
another body follows at the next of those actions.

### Solving while editing

`sketchui._on_depsgraph` (depsgraph_update_post): a sketch in Edit Mode
whose curve data updated runs `sketch.follow`: the spline points that differ
from the record become a drag, and all points are written back. Blender's
transform rewrites the selected points from its own start values on every
mouse move, so nothing drifts: each move is one drag from the last solved
state. A point the sketch derives (an arc's middle CV) is put back. Points
added or removed leave the record alone (`Edited`).

Curve Edit Mode undo keeps only the edit curve, not the record; after
Ctrl+Z the record follows the restored points as a drag, which is the same
"splines win" rule.

### References to other objects

A reference is a point, a straight edge or line, or a circle of another
object, dropped onto the sketch's plane: ordinary sketch points listed in
`Sketch.held`, a line or circle with `"cons"` (not laid out as a spline;
a circle also `"hold"`: its radius is given). The solver holds them with
built-in rows at priority 0, so they never move and a relation that fights
them is the one reported. `Sketch.refs` keeps what each follows: a
`measurepin` reference (a point local to its object, an edge with its
`subsel` anchor, a spline), so it survives rebuilds and goes stale when its
thing is gone.

- **Placed at solve time** (decision 1): `sketch.fresh(obj)` reads every
  reference's place before a solve, a drag or a new value.
- **The sketch follows the other object**: the depsgraph handler runs
  `sketch.follow_refs` on a sketch when an object it refers to changed
  (transform or geometry).
- **Moving the sketch itself solves nothing** (decision 1). Its references
  are dropped anew at the next solve.
- A reference on the sketch itself, or on an object that depends on the
  sketch (its history, or another sketch's references), is refused: the
  handler would chase its own tail. (Milestone 4 adds free curves, faces,
  pierce points and traces; a tilted circle is a curve there, a line seen
  end on its pierce point.)
- A Linear dimension from the current sketch to a point of another object
  makes that point a reference (`sketchui.attach`).

A circle's centre comes from the Measure pipeline's fit and is good to about
1e-9 of its size, not to the last bit.

## Milestone 4: on a free-form curve, segments, curve and face references, 3D

### A free-form curve as a matrix

A spline's weights and knots are constants, so its point at a parameter is
linear in its CVs: `C(t) = R(t) @ P`, and so is every derivative.
`sketchsolve.Basis` holds that for any Blender layout (open, closed, with or
without Endpoint, Bezier knots, weights; `_all_knots` is `geom.blender_knots`
again, checked against the curve Blender draws). Three rows follow, each
with an exact gradient:

| Relation | Row |
|---|---|
| on: point on a free-form curve | `n . (Q - C(t*)) = 0`, `t*` the nearest parameter, `n` the curve's normal there |
| length of a free-form curve | `sum g_k |C'(t_k)| - L = 0` (8 Gauss points a span) |
| radius of curvature at a parameter `u` | `s k(u) R - 1 = 0`, `k = cross(C', C'') / |C'|^3` |

- **On a curve.** `t*` moves with the unknowns, but at the nearest point
  `(Q - C) . C' = 0`, so the derivative through `t*` drops out and the
  gradient is just `n` for the point and `-R_i(t*) n` for CV `i`. The
  nearest parameter is found from 8 samples a span and a Newton step kept in
  that bracket. Past an open curve's end the curve runs on straight, as a
  line does past its ends. Coincident (**C**) on a point and a free-form
  curve means this, and a drawn or constrained end lying on a curve keeps
  it.
- **Length.** A Rigid curve's length is its own: the dimension is redundant
  there. On a Scalable curve it sets the size (one freedom of its four).
- **Radius.** Held at the parameter the dimension was put on (`"u"` in the
  relation and in the pin's anchor, so the leader stays at that place on
  the curve), with the side the curve bends to kept (`"sign"`). The row is
  `k R = 1`, not `1/k = R`, so a curve passing through straight on its way
  has no pole to cross. A straight stretch has no radius to hold.

### One segment of a polyline or chain

`measurepair.piece_ranges` cuts a kernel curve where it may kink: at inner
knots of full multiplicity, which is a polyline's corners and the joints of
a chain of lines and arcs. A curve reference with `"seg"` means the one
piece at its point (`measurepin.resolve`), so:

- **Angle** takes a click on a straight segment of a polyline or chain like
  a straight edge (two segments of one polyline work; the same one twice is
  refused).
- **Linear / Aligned** take a segment's two ends from one click.
- **Length** measures the whole curve as before, or with **S** the segment
  under the mouse. On a constrained sketch it takes the one line or arc by
  default: there every curve is its own.

On a sketch such an anchor is tied to the sketch's own curve (`"sk"`), and
`sketchui.live_el` builds its element from the sketch (an arc of more than
a quarter turn is several kernel pieces but one sketch curve). The Angle
then drives the two lines and the Length the one line or arc.

### Free curves and faces as references

- **A free curve** (kind `curve`): the orthogonal drop of a NURBS curve is
  the NURBS curve of its dropped CVs, with the same weights and knots. The
  reference is a `spline` of the curve's Bezier pieces (`"cons"`, all CVs
  held), so it is exact, not a fit. When the curve gets more or fewer
  spans, its end points keep their ids (relations on the ends survive). A
  point can be put On it, and a sketch curve joined to its end can be
  Tangent or have Curvature with it; its inner CVs are not shown or picked.
  A circle tilted against the sketch is such a curve (an ellipse).
- **A face**: a reference on each edge of its outline, as the sketch sees
  it (line, circle, curve), in one group (`"g"`). Edges seen end on are
  left out, and edges that drop onto one already there are not doubled (a
  wall seen edge on is one line; a cylinder seen from its end one circle).

### Relations in 3D (2b)

Decision 1 stands: each sketch is solved alone in its own plane, and other
geometry enters as constants read at solve time. What was missing is other
geometry that is not *projected* but *met* in space. Two reference kinds do
that:

- **Pierce** (kind `pierce`, **P** in the Reference tool): the point where
  another object's curve or edge goes through the sketch's plane (of
  several, the one nearest the click). A sketch point Coincident with it is
  on that curve in 3D: a profile's end on a rail, wherever the rail and the
  profile's plane go. A line seen end on, clicked without P, becomes its
  pierce point.
- **Trace** (kind `trace`, **T**): the line in which another plane cuts the
  sketch's plane: a flat face, another sketch, or a flat curve's plane.

Why the trace is the whole of G1 and G2 across planes: a curve in plane A
has its tangent in A, one in plane B in B. Where they meet (on the trace,
the only points the planes share) they are G1 in 3D only if the tangents
are parallel, so both lie along A ∩ B: each curve is Tangent to the trace.
For G2 the curvature vectors must agree too; each lies in its own plane
square to the trace, and two different planes share no such direction, so
both are zero: each curve has Curvature with the trace (no bend). So the
existing Tangent / Curvature relations, put on a trace line in each sketch,
are exact 3D G1 / G2 with no new solver rows. A reference line that a
reference point lies on (a pierce point on a trace) counts as "the end is
on it" for those relations.

**Two sketches may refer to each other this way.** A trace of another
sketch's plane (`{"t": "obj"}`) depends on that object's transform only,
not on its curves, and keeps the stretch it had when made, so it is left
out of the circle check: A holds B's trace, B holds A's trace and a pierce
point on A's curve, and when A's curve moves B follows and nothing comes
back.

A pierce point on another sketch's curve is good to single precision (about
1e-7 of the size): it is read from Blender's curve, which holds floats. A
curve end that stops on the plane counts as going through it to that
tolerance.

## Milestone 5: touching a curve's middle, a face's section

### Tangent and Curvature in a free-form curve's middle

Until here Tangent and Curvature with a free-form curve needed one of its
ends. Now the other curve may touch it anywhere. Three forms, chosen from
the sketch's structure (never from numbers), as for arcs:

- **A point on both** (a line's end On the curve, a point On both curves).
  The touching place is that point, so the rows are local: the sine between
  the two directions there is zero (`row_sin_dirs`; the curve's direction is
  taken at the parameter nearest the point, with its derivative through the
  point and through the CVs). An arc may also have Curvature there: its
  centre is the curve's centre of curvature at the point
  (`row_osculate`: `k cross(T, C - P) - 1 = 0`). That row has no stored
  side; an arc that bends the other way than the curve is refused when the
  relation is made, because no continuous path turns a centre through
  radius 0.
- **A curve's end in another curve's middle** (`"end": [k]` with one entry):
  the end is On the other curve, its end tangent along the other's tangent
  there (a stored `sense` keeps it from flipping), and for Curvature the two
  curvatures are equal (`row_kappa`).
- **No shared point** (a line or circle that touches the curve somewhere).
  One row: *the curve's point where it runs along the line is on the line*,
  or *where its distance to the centre is stationary, is one radius away*
  (`row_tan_line_spline`, `row_tan_round_spline`). The parameter of that
  place is found each time by a safeguarded Newton from where it was (the
  hint `rel["u"]`), so the touching place slides along the curve while the
  line rolls. Because the place is a stationary point, its own derivative
  drops out of the gradient (envelope theorem): the row costs a root-find,
  not a bigger system.

The tracked parameter only moves through the solver's guard: a sub-step in
which the stationary place disappears (the line turned until the curve runs
along it nowhere, or the place ran off an open curve's end) is refused. If
the sketch is brought into such a state by hand, the relation is reported
`unsolved` instead of silently jumping to another crest. A relation whose
shared point was removed is reported as a conflict (`row_never`).

Refused, with the reason: a tangent with no place where the curve runs
along the other ("turn or move it roughly tangent first"). (Curvature
between two curves' middles, and what Constrain reads of the bend there:
milestone 6.)

Constrain reads a line, an arc or another free-form curve that touches a
curve's middle as Tangent there, and a click's place on the curve picks
which crest of a wavy curve is meant.

### Places that slide, with no point on both (`"slide": 1`)

Three more relations have no shared point to stand on. Each finds its
place on the curve anew at every evaluation, from where it was, and
follows it through the solver's guard exactly like the line that rolls:

- **Two free-form curves, Tangent** (`row_tan_splines`). The place is a
  *pair* of parameters `(s, t)`: where the curves run side by side, that
  is `A'(s)` along `B'(t)` and `A(s) - B(t)` square to both
  (`_touch_pair`, a 2 x 2 Newton, both parameters stored as `u` and `v`).
  One row: the gap between the two points, measured across B, is zero.
  As before the place's own derivative drops out of the gradient: moving
  `s` moves A along the common direction, moving `t` moves B along it and
  turns the normal about a vector the gap is parallel to. So the row's
  gradient is just the two basis rows times the normal. 20 unknowns for
  two 5-CV curves leave 19 freedoms.
  Where it starts: local minima of the sampled distance between the two
  (one sample of A at a time against B's samples, never all pairs at
  once), each polished by the Newton; the closest to touching wins, or the
  one nearest the click.
- **A line, Curvature** (`rows_curv_line_spline`). A line has no
  curvature, so the place is an inflection of the curve: the parameter
  with `k(t) = 0` nearest the hint (`_bent_at`: sign changes of the
  sampled curvature, then a safeguarded Newton with the third
  derivative). Two rows: that point is on the line, and the curve runs
  along the line there. Here the place is *not* stationary for the rows,
  so its derivative is carried: `dt/dCVs = -k_CVs / k_t`. A curve with no
  inflection is refused ("give it one, or put a point on both first").
  With a point on both, the relation is the local pair instead: tangent
  at the point, and `k = 0` at the point (`kap_spline` as a row).
- **A circle or arc, Curvature** (`rows_curv_round_spline`). The place is
  where the curve is bent like the circle, `k(t) = side / r`, with the
  centre's `side` of the curve stored when the relation is made (the
  closer of the two candidates then). Two rows: the centre is one radius
  across the curve there, and not along it. The place moves with the CVs
  and with the radius (`dt/dr = -(side / r^2) / k_t`). A fixed curve and a
  free circle leave 1 freedom: the circle rolls along the curve as its
  circle of curvature, its radius following the curve's bend. A radius
  the curve is bent to nowhere is refused when the relation is made, and
  reported unsolved when a dimension asks for it later.

`_spline_at` (the curve's point nearest a sketch point, with its
derivatives) keeps its last 8 answers per curve: a Tangent and a Curvature
row on the same end ask for the same place, and the guards ask again for
the state before and after a sub-step. Curvature with a 161-CV section
went from 156 to 79 ms.

### A curved face's section as a reference

"A pierce point of a surface" is, in a planar sketch, a curve: where the
face goes through the sketch's plane. Kind `section` (**T** in the
Reference tool on a face that is not flat; a flat face still gives its
plane's trace).

Why it is the relation one wants: the face's tangent plane meets the
sketch's plane in the section's tangent. So a sketch curve that ends On the
section is **tangent to the face in 3D exactly when it is Tangent to the
section there**. Profiles that must leave a surface tangentially are two
existing relations on one reference.

How the curve is made (`sketch._cut_face`). The kernel's own
plane-intersection curve is a fit, 4e-5 to 1e-3 of the size off the face,
so it only says where to look:

1. The kernel curves that lie on the picked face. It stops a cut at the
   face's seams and poles, so the pieces that go on from one another are
   chained into one cut; of several cuts, the one nearest the click.
2. Points of it are pulled onto the true cut (closest point on the
   surface, then Newton onto the plane); open ends are put on the face's
   outline (edges cut by the plane, by bisection).
3. The cut is split wherever it crosses one of the surface's knot lines or
   its seam, and at poles, so every piece lies in one polynomial patch.
4. **Closed forms**, tried first for every piece:
   - *Extruded and conical faces* (`_ruled_cut`). Where the first and last
     row of the control net differ by one vector (an extrusion) or meet in
     one point (a cone), and any rows between lie on the way from the one
     to the other (the cylinder primitive has 5), the rulings cut by a
     plane are a NURBS curve over the
     profile's own knots: its CVs are the control rulings cut by the plane,
     its weights the profile's times `N . ruling`. A cylinder cut at a
     slant is the exact ellipse with the circle's 9 CVs; a cone gives the
     exact conic; an extruded cubic stays a cubic.
   - *A line of the surface* (`_iso_spans`): where the cut keeps one
     parameter, it is that isoparametric curve, taken from the control net.
     A revolved body cut through its axis gives its profile; a torus cut
     through its axis its circle (9 CVs); a cylinder cut along its axis a
     straight line.

   A closed form is taken where it is within `CLOSED_TOL` = 1e-7 of the
   face's size of the true cut. That is not 0 because object matrices are
   single precision: a sketch plane "through the axis" misses it by about
   1e-7, and the true cut then swerves round each pole.
5. **Any other piece**: quintic Bezier pieces through exact points of the
   cut that match the cut's own first and second derivative there, both
   taken from the surface (`_cut_piece`: once run by the surface parameter
   that changes most, once by arc length with the curvature from
   Meusnier's theorem; the closer of the two is kept). The pieces are
   halved until the curve is within `SECTION_TOL` = 1e-8 of the face's
   size of the true cut, at most 32 per patch crossed. A revolved cubic
   profile cut at a slant: 161 CVs, 1e-8 off, 45 ms; the direction is good
   to about 1e-6.

Refused (the reference is not made, or goes stale): a plane that only
touches the face or grazes it somewhere along the cut (a torus cut along
its Villarceau circles), where no curve within 1e-6 of the size was
reached, and a slanted cut that runs through a pole.

Two kernel traps are handled in `_onto_cut`: its closest point of a pole
can be the opposite pole (then a coarse search of our own starts Newton),
and beside a pole Newton has no direction to turn in (one parameter is
anyone's there), so it first steps off the pole along the line that gets
nearest the plane.

The section is cached per (sketch, object, face) with the object's
revision and both transforms as the stamp, and the cache is emptied on
file load. It follows the face like any reference; if the plane no longer
cuts the face it is marked stale and stays.

### Curvature continuity with a face

A curve in the sketch's plane that leaves the face tangentially lies on the
face *to second order* exactly when its curvature is the section's. Both
are bound by the same equation (Meusnier): curvature times the cosine of
the tilt between the plane and the face's normal equals the face's normal
curvature in that direction, and the plane, the direction and the normal
are the same for both. So **G2 with a face is Curvature with its
section**, at any tilt of the sketch's plane, and no new relation is
needed. (An earlier version of this page said the plane had to hold the
face's normal. That was wrong.)

What it rests on is the section's own curvature. Closed forms have it
exactly. Fitted pieces match the cut's second derivative at their ends and
are within 6e-6 of the true curvature between them (the revolved cubic
profile cut at a slant, 1601 samples against the face's own second
derivatives). In the tests a curve's end On that section with Curvature
has the face's bend to 1e-6, also after its end is dragged along; and a
curve joined to the *end* of an open face's section carries the face on
past its edge (the two ends' G2, exact for an extruded face).

## Milestone 6: kissing curves, the bend read by Constrain, silhouettes, sketches solved together

### Two free-form curves, Curvature in their middles

With a point on both, K is two rows at that point: the two directions
parallel (`row_sin_dirs` of two `dir_spline`), the two curvatures equal up
to the sense the curves run in (`row_kappa` of two `kap_spline`; the sense
is stored as `"sense"` when the relation is made).

With no point on both (`"slide": 1`) the place can't be found from the
curves each time as a Tangent's is: where two curves kiss, the places they
run side by side are no single ones any more (the 2 x 2 system of
`_touch_pair` is singular exactly at a kiss, its determinant is the
difference of the curvatures). So the place's two parameters are
**unknowns of the system themselves** (`_build`'s `ucol`, two columns per
such relation, written back to `"u"` and `"v"`), and the relation is four
rows on them and the CVs (`rows_kiss`): the same point (2), the same
direction, curvature A = sense x curvature B. Two 5-CV curves: 20 + 2
unknowns, 4 rows, 18 freedoms. A guard keeps the parameters on open curves.

Where it starts (`Sketch._kiss_u`): along A, the sign changes of
`curvature A - sense x curvature B at B's point nearest A`, each made exact
by a root find; the one nearest the click, else the one where the curves
are closest to touching. None (curves that bend against each other all
along): refused with the reason.

### Constrain reads the bend in a curve's middle

`sketch._mid_touch` and `_mid_touch_curves` look for a kissing place first
(`_bend_u`, `_kiss_u`: found by the bend, since a kissing place is no
single place the two run side by side at), check that the two are on each
other and parallel there, and report it with `"kiss": 1`; `infer` then adds
Curvature instead of Tangent: a line through a curve's inflection along
it, a circle that is the curve's circle of curvature, two curves that
kiss. A touching place with a point on both is compared by its curvatures
(`_mid_bend`; `|difference| x reach^2 <= tolerance`, a sagitta).

### A curved face's silhouette as a reference

Reference kind `"silhouette"` (the Reference tool's **S**): the outline of
a curved face as the sketch sees it, dropped onto the sketch's plane. It is
what an extrusion of a sketch curve along the sketch's normal touches the
face along; a sketch point On it, or a curve Tangent to it, is on / tangent
to the face's outline in that view. Like a section it is a held free-form
curve (`_section_now(obj, ref, outline=True)`, the same cache), follows the
face, and goes stale when the face shows no outline.

`sketch._outline_face`: the outline is where the face's normal is square
to the sketch's, `g(u, v) = N . (Su x Sv) = 0`.

- **Points.** `g / |Su x Sv|` on a grid of the surface (`surfeval.Surf`,
  every knot line a grid line, 48 or more cells each way), its sign changes
  along the grid's edges each found exactly (a vectorised Illinois root
  find), walked into chains (marching squares; a saddle cell by its
  middle's sign). An outline that lies on a knot line or on the seam is
  found on that line itself (values below 1e-11 count as zero).
- **Rims, seams, poles.** The grid's open rims sit 1e-7 inside (a pole has
  no normal); a chain's end there is moved onto the rim by Newton. At a
  pole the end becomes the pole itself, with the outline's direction and
  bend carried there by a cubic through two exact points 1e-3 and 2e-3 of
  the surface before it (nothing is sound at a pole itself: the outline's
  place along a row is known to 1e-16 / the row's radius). Chains whose
  ends meet in space (over the seam, through a pole) are joined.
- **The face's own edges, cusps.** Points off the trimmed face
  (`F.closest_point`) and points where the outline is seen end on (less
  than 2 % of its direction left in the plane: a cusp of the outline) end
  a chain; the last point on the face is found by halving, to the kernel's
  own sense of the edge (its trim curves are about 1e-5 off a true cut).
- **Pieces.** At a point of the outline its direction in the surface is
  `(-g_v, g_u)`; that, the surface's derivatives up to the third (exact,
  from the control net) and the chain rule give the dropped outline's unit
  tangent and curvature vector there without differences. Quintic pieces
  (`_quintic`) between such points, each checked at three places against
  the true outline (a 2 x 2 Newton: on the outline, and square to the piece
  from the checked point) and halved until within `SECTION_TOL` (1e-8 of
  the face's size). Across a knot line a point is evaluated on the piece's
  own side.
- **Straight outlines** (a cylinder's, a cone's) are one straight piece of
  two CVs.

Measured: an extruded cylinder and the cylinder primitive, any view: a
line, grazing distance to the axis exact to 1e-9 (the sketch's own matrix
is single precision). A sphere: the whole circle, closed, 3.9e-8 of radius
2 at worst, 186 CVs, 0.17 s; a view square to its axis runs through both
poles. A revolved free-form profile at a slant: every checked point's line
along the sketch's normal grazes the face within 2.6e-8. A ball with a
slice cut off: the outline stops at the cut.

Refused: a face seen edge on all over (an extruded sheet seen along its
extrusion), a face that does not turn away from the view anywhere, a flat
face.

### Sketches solved together

Decision 1 stands: a reference is given, and a sketch is solved on its own.
`sketch.solve_together(objs)` (the panel's **Solve Together** with two or
more sketches selected) is the one solve where it is not: a reference of
one member onto another member's curves follows that sketch for this
solve, so a relation in the one moves the other.

- `sketchsolve.solve_joint(sketches, links)` builds every member with its
  own `_build`, gives each row a column map into one `System` (a row's
  function is called on the member's slice of the joint state; nothing in
  the rows changes), and turns each *linked* held point from a constant
  into an unknown with two link rows: `reference = where it is now +
  slopes x (the other member's unknowns - where they are now)`. Then the
  ordinary solver, pieces, guards and diagnosis run on the lot, and each
  member gets its own report back (`_report` on its slice).
- Where relations of two members clash, the one in the member that refers
  to the other is named: members that are referred to come first in the
  row order.
- `sketch._links` finds the slopes by moving each unknown of the member
  referred to by 2 % of its size, writing its splines and reading the
  references again. That is exact for what is dropped onto the plane (a
  line, a free curve: linear in the points) and the local slope for a
  pierce point. `solve_together` solves, reads the references, and where
  one is not where the solve expected it, links again from there (8 rounds
  at most; a pierce point takes 2).
- Afterwards each member is solved once on its own. Its relations onto the
  references now hold only as exactly as they were solved together, and
  what is read back of the other sketch is single precision (Blender's
  curve points): `place_refs` therefore leaves a reference that moved less
  than `REF_TOL` (1e-6 of the sketch's size) where it is, all of it or
  none. Without that a sketch solved together would find its references a
  few 1e-7 off at the next solve and report a clash.

Not live: a point reference (it follows its object, not a curve point),
a trace (a plane), circles' radii (the centre is linked, the radius is read
again each round). Sketches that refer to each other in a circle are still
refused; with Solve Together a relation between two sketches' curves can
live in either one, so the circle is not needed.

### Held points are constants

A reference's points used to be unknowns with two "stay here" rows each.
With a section's or a dense imported curve's hundreds of CVs every point
On it pulled all of them into its piece (0.3 s per relation, 0.9 s per
drag with 321 CVs). They are now constants behind the unknowns in the
state vector (like the origin and the axes): a point On a 201-CV reference
is a piece with 2 unknowns. Rows between constants only are checked once
(holds: redundant; does not: conflict), a held point has no freedoms and a
drag of one is ignored.

### Not built

- Solve Together is one solve, on demand. Dragging in one sketch does not
  move the other while the mouse moves, and no group of sketches is kept
  as "always solved together".
- A silhouette's cusps: the outline stops a little before one (where less
  than 2 % of its direction is left in the plane), and a face's outline is
  one face's (a body's outline over several faces is one reference each).
- A GUI-test step for Solve Together (it is a panel button; tested through
  the operator).
- Expressions do not re-evaluate on every scene change (see above).
- The fixed colour is near-black as the proposal says; on Blender's dark
  theme it is low in contrast and may want a theme-aware colour.
