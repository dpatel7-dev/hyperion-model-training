"""A model working on its own computer: it's given a task, takes steps (each a tool on the computer), and finishes
by calling done and then telling the person what it did.

    from computer import Computer, agent
    r = agent.run('Make a folder called notes', chat, Computer(folder))
    r['done'], r['messages'], r['steps']

chat(messages, specs) -> the model's reply as an OpenAI-style message dict (content, and tool_calls).
"""
import json

SYSTEM = ('You have your own computer: a Linux machine with a home folder, a terminal (run), its files, and a web browser '
          '(open_page, click, fill_form, back). Use it to do what the person asks, step by step: look before you change '
          'things, check your work (read the file back, run it, look at the page again), and keep everything inside your '
          'home folder. Ask for nothing you can find out yourself. When the task is finished, or can\'t be done, call done '
          'with a short summary, then tell the person what you did in a sentence or two.')


def _args(c):
    f = c.get('function') or {}
    a = f.get('arguments')
    if isinstance(a, dict):
        return a
    try:
        a = json.loads(a or '{}')
    except ValueError:
        return {'_unreadable': str(a)[:200]}
    return a if isinstance(a, dict) else {'_unreadable': str(a)[:200]}


def run(task, chat, computer, steps=30, system=SYSTEM, on_step=None, specs=None):
    """Returns {'done': summary or None, 'answer': its last words, 'messages', 'steps': how many replies}.
    specs: the tools it has (default: all of the computer's)."""
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': task}]
    specs = specs if specs is not None else computer.specs()
    answer, n = None, 0
    for n in range(1, steps + 1):
        msg = dict(chat(messages, specs))
        calls = msg.get('tool_calls') or []
        keep = {k: v for k, v in msg.items() if k in ('role', 'content', 'tool_calls', 'reasoning', 'reasoning_content')}
        keep['role'] = 'assistant'
        messages.append(keep)
        if not calls:
            answer = (msg.get('content') or '').strip()
            break
        for c in calls:
            name = (c.get('function') or {}).get('name', '')
            out = computer.use(name, _args(c))
            messages.append({'role': 'tool', 'tool_call_id': c.get('id', ''), 'name': name, 'content': out})
        if on_step:
            on_step(computer)
    computer.answer = answer
    return {'done': computer.finished, 'answer': answer, 'messages': messages, 'steps': n}
