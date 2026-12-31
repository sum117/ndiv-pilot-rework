#!/usr/bin/env python3
"""Checks a pull request: the text is filled in, visible changes have pictures, and no file is in it that doesn't belong here.
check_pull_request.py [--body FILE] BASE HEAD      without --body, the text comes from the variable PR_BODY"""

import json, os, re, subprocess, sys

UNSEEN = re.compile(r'^(docs|tools|\.github|\.agents|\.claude)/|^[^/]+\.(md|py|toml|txt)$|^py$|^\.gitignore$')
FORBIDDEN = re.compile(r'^(work|out|source/mixamo)/|\.zip$|\.blend1?$')
MEDIA = re.compile(r'!\[[^\]]*\]\([^)]+\)|<(?:img|video)[^>]+src=|https://github\.com/user-attachments/assets/')


def git(*args):
    return subprocess.run(['git', *args], capture_output=True, text=True, check=True).stdout


def sections(body):
    parts = re.split(r'^##\s+(.+?)\s*$', re.sub(r'<!--.*?-->', '', body.replace('\r\n', '\n'), flags=re.S), flags=re.M)
    return {parts[i].lower(): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def problems(body, base, head):
    text = sections(body)
    changed = git('diff', '--name-only', '--diff-filter=d', f'{base}...{head}').split('\n')[:-1]
    for name in ('problem', 'change', 'verification'):
        if not re.sub(r'(?i)\bcloses\s+#\d*', '', text.get(name, '')).strip():
            yield f'Fill in "{name.capitalize()}".'
    if any(not UNSEEN.search(f) for f in changed):
        for name in ('before', 'after'):
            if not MEDIA.search(text.get(name, '')):
                yield f'"{name.capitalize()}" needs a picture or a video.'
    for f in changed:
        if FORBIDDEN.search(f):
            yield f'{f} does not belong in the repository.'
        elif f.endswith('.json'):
            try:
                json.loads(git('show', f'{head}:{f}'))
            except ValueError as e:
                yield f'{f} is not valid JSON: {e}'


if __name__ == '__main__':
    args = sys.argv[1:]
    body = open(args.pop(args.index('--body') + 1)).read() if '--body' in args else os.environ.get('PR_BODY', '')
    found = list(problems(body, *[a for a in args if a != '--body']))
    print('\n'.join(f'- {p}' for p in found) or 'Everything is there.')
    sys.exit(bool(found))
