"""The tools Euclid works with, in the OpenAI function format every chat model understands, and what each does in
the workspace. Each answers in words the model can act on (an error says what to do instead)."""
import json

from .workspace import Problem, VIEWS


def _fn(name, description, props, required):
    return {'type': 'function', 'function': {'name': name, 'description': description,
                                             'parameters': {'type': 'object', 'properties': props, 'required': required}}}


SPECS = [
    _fn('write_scad', 'Write (or rewrite) an OpenSCAD file in the workspace. Write the whole file each time. Put the sizes the person '
        'asked for as named variables at the top, in millimetres.',
        {'name': {'type': 'string', 'description': 'a plain file name, like stand.scad'},
         'text': {'type': 'string', 'description': 'the whole OpenSCAD file'},
         'why': {'type': 'string', 'description': 'a few words on what this version changes'}}, ['name', 'text']),
    _fn('read_scad', 'Read a file in the workspace as it is now.', {'name': {'type': 'string'}}, ['name']),
    _fn('list_files', 'The files in the workspace.', {}, []),
    _fn('render', 'Render a file with OpenSCAD. kind "stl" makes the model and measures it (size, volume, pieces, watertight); '
        'kind "png" draws a picture to look at (a view: ' + ', '.join(VIEWS) + ', or all).',
        {'name': {'type': 'string'}, 'kind': {'type': 'string', 'enum': ['stl', 'png']},
         'view': {'type': 'string', 'enum': list(VIEWS) + ['all']}}, ['name']),
    _fn('check', 'Check the current version against what was asked: its size (mm), that it is watertight (one closed body, no holes), '
        'how many pieces, that it sits on the bed (z = 0), its volume.',
        {'name': {'type': 'string'},
         'size': {'type': 'array', 'items': {'type': 'number'}, 'description': '[x, y, z] in mm (any order unless exact_axes)'},
         'tolerance': {'type': 'number', 'description': 'mm, default 0.5'},
         'exact_axes': {'type': 'boolean'}, 'pieces': {'type': 'integer'}, 'on_bed': {'type': 'boolean'},
         'volume_min': {'type': 'number'}, 'volume_max': {'type': 'number'}}, ['name']),
    _fn('finish', 'Say you are done: the file that is the answer, and a short summary for the person (what you made, its size, '
        'anything they should know before printing it).',
        {'name': {'type': 'string'}, 'summary': {'type': 'string'}}, ['name', 'summary']),
]
NAMES = [s['function']['name'] for s in SPECS]


def run(ws, name, args):
    """Do one tool call in the workspace. Returns (text for the model, finished summary or None)."""
    try:
        if name == 'write_scad':
            return ws.write(args.get('name'), args.get('text'), args.get('why', '')), None
        if name == 'read_scad':
            return ws.read(args.get('name')), None
        if name == 'list_files':
            fs = ws.files()
            return ('Files: ' + ', '.join('%s (version %d)' % (f, ws.version(f)) for f in fs)) if fs else 'No files yet.', None
        if name == 'render':
            return ws.render(args.get('name'), args.get('kind') or 'stl', args.get('view') or 'iso'), None
        if name == 'check':
            expect = {k: args[k] for k in ('size', 'tolerance', 'exact_axes', 'pieces', 'on_bed', 'volume_min', 'volume_max') if k in args}
            s = ws.check(args.get('name'), expect)
            lines = ['%s %s: %s' % ('✓' if ok else '✗', what, why) for what, ok, why in s['results']]
            return ('All checks passed:\n' if s['passed'] else 'Not yet:\n') + '\n'.join(lines), None
        if name == 'finish':
            f = args.get('name')
            ws.read(f)                                   # (it has to exist)
            summary = str(args.get('summary') or '').strip() or 'Done.'
            ws.step('finish', file=f, version=ws.version(f), summary=summary)
            return 'Finished.', summary
        return 'error: there\'s no tool called %s (the tools: %s)' % (name, ', '.join(NAMES)), None
    except Problem as e:
        ws.step('problem', tool=name, said=str(e))
        return 'error: ' + str(e), None
    except Exception as e:                              # (a bug here shouldn't end the session: tell the model)
        ws.step('problem', tool=name, said='%s: %s' % (type(e).__name__, e))
        return 'error: %s: %s' % (type(e).__name__, e), None


def args_of(call):
    """A tool call's arguments as a dict (models send them as a JSON string)."""
    a = call.get('function', {}).get('arguments')
    if isinstance(a, dict):
        return a
    try:
        out = json.loads(a or '{}')
        return out if isinstance(out, dict) else {}
    except ValueError:
        return None
