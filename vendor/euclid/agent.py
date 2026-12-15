"""Euclid at work: the loop between the model and its workspace, the way Claude Code works in a project.

The model reads the request, writes OpenSCAD, renders it, measures and checks it, looks at pictures of it, fixes
what's wrong, and says when it's done. Every step lands in the workspace's record, so you can see what it did.
"""
from . import tools
from .workspace import Workspace

SYSTEM = """You are Euclid, a careful 3D designer. You make 3D models in OpenSCAD, in your own workspace, for people to print.

How you work:
1. Read the request. Work out every size in millimetres; if something isn't said, choose a sensible size and say what you chose.
2. Write the model with write_scad: named variables for every size at the top, then modules for each part, then the
   assembled part. Keep it printable: it sits flat on the bed (z = 0), walls at least 1.2 mm thick, no floating
   parts, and overhangs of 45 degrees or less where you can.
3. Render it as an STL (render, kind "stl") and read the measurements. Fix anything that's wrong.
4. Check it (check) against the sizes asked for: it should be watertight and one piece unless asked otherwise.
5. When you can see pictures, draw it (render, kind "png") and look at it.
6. When it passes, call finish with the file and a short summary: what you made, its size, and anything the person
   should know before printing it.

Never pull in files from outside the workspace. Use $fn = 64 or less for curves unless asked for more."""


def run(task, chat, ws=None, root=None, steps=30, think=False, expect=None, on_step=None, system=None):
    """Make what `task` asks for. chat: a model (euclid.model). system: its instructions, if not Euclid's own (a
    sub-model's: Euclid's, then the sub-model's, like Brick Maker's). Returns
    {done, summary, file, passed, steps, folder, messages}: passed is the last check's verdict (None if it never
    checked); messages is the whole conversation, the way the model saw it (what a run that checked out is learned
    from: Euclid-Lambda learns from its teacher's)."""
    ws = ws or Workspace(root or 'euclid-session', task)
    if on_step:
        ws.on_step = on_step
    ws.step('ask', text=task)
    request = task + ('\n\nIt has to pass this check: %s' % expect if expect else '')
    messages = [{'role': 'system', 'content': system or SYSTEM}, {'role': 'user', 'content': request}]
    summary = finished = None
    quiet = 0
    for _ in range(steps):
        msg = chat(messages, tools.SPECS, think=think)
        thought = (msg.get('reasoning') or msg.get('reasoning_content') or '').strip()
        text = (msg.get('content') or '').strip()
        calls = msg.get('tool_calls') or []
        if thought:
            ws.step('think', text=thought[:6000])
        if text:
            ws.step('say', text=text)
        if not calls and not text:
            quiet += 1                    # (it wrote nothing: once more without thinking, then stop, never a blank)
            ws.step('problem', said='the model wrote nothing back' + (' (it ran out of room)' if msg.get('finish_reason') == 'length' else ''))
            if quiet > 1:
                break
            think = False
            messages.append({'role': 'user', 'content': 'You didn\'t write anything. Carry on: use the tools, or call finish.'})
            continue
        messages.append({'role': 'assistant', 'content': text, **({'tool_calls': calls} if calls else {})})
        if not calls:                     # it talked without a tool: remind it how to finish
            messages.append({'role': 'user', 'content': 'Carry on with the tools. When the model passes its check, call finish.'})
            continue
        for c in calls:
            name = c.get('function', {}).get('name', '')
            args = tools.args_of(c)
            if args is None:
                answer, done = 'error: the arguments weren\'t valid JSON; send them again', None
            else:
                answer, done = tools.run(ws, name, args)
                if done is not None:
                    summary, finished = done, args.get('name')
            messages.append({'role': 'tool', 'tool_call_id': c.get('id', ''), 'name': name, 'content': answer})
        if summary is not None:
            break
    checks = [s for s in ws.record['steps'] if s['kind'] == 'check']
    passed = checks[-1]['passed'] if checks else None
    if expect and finished:                # (asked for a check: run it on what it finished with, whatever it did)
        s = ws.check(finished, expect)
        passed = s['passed']
    ws.record['result'] = {'done': summary is not None, 'summary': summary, 'file': finished, 'passed': passed}
    ws.save()
    if ws.on_step:
        ws.on_step({'kind': 'end'})
    return dict(ws.record['result'], steps=len(ws.record['steps']), folder=ws.root, messages=messages)
