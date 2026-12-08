"""A sim's result, as a summary for the terminal (no models needed: it only reads the numbers)."""


def text(r):
    """The result, for the terminal."""
    lines = ['', '  %s  (%s, seed %d)' % (r['name'], r['line'], r['seed']), '  ' + r['story'], '']
    for p in r['parts']:
        lines.append('  %s' % p['title'])
        for s in p['score']:
            if s.get('model') is None and s.get('text') is None:
                lines.append('     %-24s the rule: %-18s (no trained model here)' % (
                    s['what'], s.get('rule_text') or '%s%s' % (s['rule'], s['unit'])))
                continue
            mark = {True: '✓ better', False: '✗ worse', None: '='}[s.get('won')]
            lines.append('     %-24s %-28s %s' % (s['what'], s.get('text', ''), mark))
        lines.append('')
    t = r['tally']
    lines.append('  The models did better than the ordinary rules on %d of %d counts.' % (t['won'], t['of']))
    if r['missing']:
        lines.append('  Not here (the rule ran instead): %s' % ', '.join(r['missing']))
    return '\n'.join(lines)
