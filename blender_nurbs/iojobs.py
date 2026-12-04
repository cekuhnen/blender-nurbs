"""File jobs that keep Blender drawing while they work (Rhino .3dm import / export).

A job is a generator that does its work between yields. Each yield says what
comes next, as (fraction done, text) or (fraction, text, heavy): heavy = the
next step takes long (meshing a big body, writing the file), so the runner
shows the text before starting it. The generator's return value is the result.

From the UI, start() runs the generator in a modal operator a slice at a time
(about 0.1 s, then Blender redraws). The status bar shows a progress bar with
the text, the viewport shows objects as they are made, view navigation still
works and Esc stops the job (what is done so far is kept, and one undo removes
it). In the background (scripts, tests) run_sync() runs it to the end.
"""

import time
import traceback

import bpy
from bpy.props import StringProperty

SLICE = 0.1          # seconds of work between redraws (at least)
MAX_SLICE = 2.0      # ... and at most, however slow the redraws get
WORK_PER_REDRAW = 3.0  # a slice works this many times as long as the last redraw took
_JOBS = {}           # token -> Job
_NAV = {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE', 'WHEELOUTMOUSE', 'TRACKPADPAN',
        'TRACKPADZOOM', 'MOUSEROTATE', 'MOUSESMARTZOOM', 'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'WINDOW_DEACTIVATE',
        'NDOF_MOTION', 'NDOF_BUTTON_MENU', 'NDOF_BUTTON_FIT', 'NDOF_BUTTON_TOP', 'NDOF_BUTTON_BOTTOM',
        'NDOF_BUTTON_LEFT', 'NDOF_BUTTON_RIGHT', 'NDOF_BUTTON_FRONT', 'NDOF_BUTTON_BACK',
        'NDOF_BUTTON_ISO1', 'NDOF_BUTTON_ISO2', 'NUMPAD_1', 'NUMPAD_2', 'NUMPAD_3', 'NUMPAD_4', 'NUMPAD_5',
        'NUMPAD_6', 'NUMPAD_7', 'NUMPAD_8', 'NUMPAD_9', 'NUMPAD_PERIOD', 'HOME'}


def run_sync(gen, progress=None):
    """Run a job generator to its end and return its result. progress(fraction, text),
    if given, hears every step."""
    try:
        while True:
            step = next(gen)
            if progress is not None:
                progress(step[0], step[1])
    except StopIteration as stop:
        return stop.value


def mapped(gen, at):
    """yield from gen with its fractions mapped through at(); returns gen's result."""
    try:
        step = next(gen)
        while True:
            yield (at(step[0]),) + tuple(step[1:])
            step = next(gen)
    except StopIteration as stop:
        return stop.value


def interactive(context):
    """Whether a job can run modally here (a window to draw in, not the background)."""
    return not bpy.app.background and getattr(context, "window", None) is not None


class JobContext:
    """The context a job's generator works in: the scene, view layer and
    collection the job started in (the active ones may change while it runs),
    the rest from Blender's current context."""

    def __init__(self, context):
        self.scene = context.scene
        self.collection = context.collection or context.scene.collection
        self._view_layer = context.view_layer.name

    @property
    def view_layer(self):
        return self.scene.view_layers.get(self._view_layer) or bpy.context.view_layer

    def evaluated_depsgraph_get(self):
        return bpy.context.evaluated_depsgraph_get()

    def __getattr__(self, name):
        return getattr(bpy.context, name)


class Job:
    def __init__(self, title, make, finish):
        self.title = title      # "Importing part.3dm"
        self.make = make        # make(job_context) -> generator
        self.finish = finish    # finish(context, result, stopped, error) -> (report level set, message)
        self.fraction = 0.0
        self.text = ""
        self.t0 = time.perf_counter()
        self.gen = None
        self.slice_end = None   # when the last slice of work ended (the redraw starts then)
        self.slice = SLICE      # length of the next slice

    def draw(self, header, context):
        layout = header.layout
        layout.label(text=self.title, icon='FILE_REFRESH')
        row = layout.row()
        row.ui_units_x = 12
        row.progress(factor=max(0.0, min(1.0, self.fraction)), type='BAR',
                     text=f"{int(100 * max(0.0, min(1.0, self.fraction)))}%")
        layout.label(text=self.text)
        layout.separator_spacer()
        layout.label(text=f"{time.perf_counter() - self.t0:.0f} s")
        layout.label(text="Stop", icon='EVENT_ESC')


def start(context, title, make, finish, undo=True):
    """Run a job modally (see the module notes); returns the operator set to return."""
    token = f"{id(make):x}{time.perf_counter_ns():x}"
    _JOBS[token] = Job(title, make, finish)
    op = bpy.ops.nproto.file_job if undo else bpy.ops.nproto.file_job_no_undo
    return op('INVOKE_DEFAULT', token=token)


def _draw_status(header, context):
    """The status bar while a job runs (Blender wants a plain function here, not a bound method)."""
    job = next(iter(_JOBS.values()), None)
    if job is not None:
        job.draw(header, context)


def _redraw(context):
    screen = getattr(context, "screen", None)
    for area in (screen.areas if screen else ()):
        if area.type in ('VIEW_3D', 'OUTLINER'):
            area.tag_redraw()


class _Runner:
    token: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        job = _JOBS.get(self.token)
        if job is None:
            return {'CANCELLED'}
        self._job = job
        try:
            job.gen = job.make(JobContext(context))
        except Exception as exc:
            _JOBS.pop(self.token, None)
            self.report({'ERROR'}, f"{job.title} failed: {exc}")
            return {'CANCELLED'}
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.001, window=context.window)
        wm.modal_handler_add(self)
        context.workspace.status_text_set(_draw_status)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        job = self._job
        if event.type == 'ESC' and event.value == 'PRESS':
            try:
                job.gen.close()            # stops at its last yield: what it made is kept
            except Exception:
                pass
            return self._end(context, None, stopped=True)
        if event.type != 'TIMER':
            return {'PASS_THROUGH'} if event.type in _NAV else {'RUNNING_MODAL'}
        now = time.perf_counter()
        if job.slice_end is not None:
            # the time since the last slice is what drawing and updating the scene took: in a scene of
            # tens of thousands of objects that is longer than 0.1 s of work, and fixed slices spent most
            # of an import redrawing. Work at least WORK_PER_REDRAW times as long as the redraw took.
            job.slice = min(MAX_SLICE, max(SLICE, WORK_PER_REDRAW * (now - job.slice_end)))
        end = now + job.slice
        try:
            while True:
                step = next(job.gen)
                job.fraction, job.text = float(step[0]), str(step[1])
                if (len(step) > 2 and step[2]) or time.perf_counter() > end:
                    break
        except StopIteration as stop:
            return self._end(context, stop.value)
        except Exception as exc:
            traceback.print_exc()
            return self._end(context, None, error=exc)
        context.workspace.status_text_set(_draw_status)      # (also redraws the status bar)
        _redraw(context)
        job.slice_end = time.perf_counter()
        return {'RUNNING_MODAL'}

    def _end(self, context, result, stopped=False, error=None):
        job = _JOBS.pop(self.token, self._job)
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        _redraw(context)
        try:
            level, msg = job.finish(context, result, stopped, error)
        except Exception as exc:
            traceback.print_exc()
            level, msg = {'ERROR'}, f"{job.title}: {exc}"
        self.report(level, msg)
        # FINISHED also after Esc or an error: one undo step removes what was made
        return {'FINISHED'}

    def cancel(self, context):          # the window closed under it
        job = _JOBS.pop(self.token, None)
        if job is not None and job.gen is not None:
            job.gen.close()
        context.workspace.status_text_set(None)


class NPROTO_OT_file_job(_Runner, bpy.types.Operator):
    """Run a file import as a job with progress"""
    bl_idname = "nproto.file_job"
    bl_label = "Import File"
    bl_options = {'UNDO', 'INTERNAL'}


class NPROTO_OT_file_job_no_undo(_Runner, bpy.types.Operator):
    """Run a file export as a job with progress"""
    bl_idname = "nproto.file_job_no_undo"
    bl_label = "Export File"
    bl_options = {'INTERNAL'}


classes = (NPROTO_OT_file_job, NPROTO_OT_file_job_no_undo)
