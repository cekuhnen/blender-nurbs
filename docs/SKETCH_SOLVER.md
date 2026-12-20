# Constrained Sketch: solver design (Phase 2, milestone 1)

Phase 2 of the dimensions proposal: an opt-in Constrained Sketch with our own
solver. Free sketching stays the default; a sketch only gets relations when
the user switches Constrain on for it. This note covers the data model, the
solver and what milestone 1 builds. The UI is the next milestone.

Code: `blender_nurbs/sketchsolve.py` (pure numpy: core, relations, the
planar sketch model), `blender_nurbs/sketch.py` (the record on a curve
object), `tests/test_sketchsolve.py`.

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
- Not yet: NURBS curves (G0 to G2 ends, rigid or scalable), equal,
  symmetric, midpoint, fix, variables, references to other objects, 3D
  relations (2b), all UI.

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

## Next milestone: the UI

In this order, each usable on its own:

1. **Constrain toggle.** On a work plane: a new sketch object in the plane's
   frame that the drawing tools draw into. On selected planar curves: join
   them into one object, re-seat its frame on their plane, recognise lines,
   polylines, exact arcs and circles (the forms the tools write); other
   splines stay free. Off again: the curves stay, the record goes. Header
   counter with the freedoms left; curves coloured free / fully defined /
   conflicting from `state` and `problems`.
2. **Dragging.** A modal drag on a point, a line's body or a circle's rim
   calling `drag` per mouse move; Esc restores. Then "the splines win":
   points moved with Blender's own tools are taken as drag targets.
3. **Relations from snaps.** The drawing tools already know what a click
   snapped to: End / Vertex / Close -> coincident, Edge / On Curve -> on,
   Perpendicular and Tangent -> the same, A / Shift+A -> parallel /
   perpendicular, a 0 or 90 degree lock -> horizontal / vertical. A
   per-sketch toggle (remembered) switches keeping off. Glyphs in the
   overlay next to each relation: hover shows its members, X deletes,
   the suggested one of a conflict is marked.
4. **Driving dimensions** (after the annotations branch is merged): a Phase 1
   Linear / Aligned / Radius / Angle / Length pin whose anchors are in a
   sketch becomes a relation with a value; click the value to type a number
   or `=M1`; Ctrl-click makes it a reference again. A dimension that would
   conflict is placed as a reference, with a note.
5. With these: equal, midpoint, symmetric about an axis or line, fix.
   Then NURBS curve ends (G0 to G2), variables, references to other objects.
