"""Package local HEAD after checking every reachable commit. Never uploads."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import subprocess


PRIVATE_COMPONENTS = frozenset({'paper', 'poster', 'private_validation', 'runs', 'dist', 'model_cache', '.venv', '.git'})
PRIVATE_PATHS = frozenset({'docs/HUMAN_VALIDATION.md', 'docs/STATE.json', 'scripts/export_review.py'})


def forbidden_path(name):
    parts = PurePosixPath(name).parts
    return (bool(PRIVATE_COMPONENTS.intersection(parts)) or name in PRIVATE_PATHS
            or any(part.startswith('.env') and part != '.env.example' for part in parts)
            or PurePosixPath(name).name == 'human_validation.json')


def git(*args, cwd=None):
    return subprocess.check_output(['git', *args], cwd=cwd)


def verify_history(cwd=None, ref='HEAD'):
    """Checking the current tree alone cannot prevent publishing deleted files."""
    commits = git('rev-list', ref, cwd=cwd).decode().splitlines()
    for commit in commits:
        names = git('ls-tree', '-r', '--name-only', '-z', commit, cwd=cwd).decode().split('\0')
        for name in filter(None, names):
            if forbidden_path(name):
                raise ValueError(f'Private path in publishable history: {commit}:{name}')
    return commits


def package():
    root = Path(git('rev-parse', '--show-toplevel').decode().strip())
    if git('status', '--porcelain', '--untracked-files=no').strip():
        raise SystemExit('Commit source changes locally before packaging')
    commits = verify_history()
    names = list(filter(None, git('ls-tree', '-r', '--name-only', '-z', 'HEAD').decode().split('\0')))
    out = root / 'dist'
    out.mkdir(exist_ok=True)
    subprocess.run(['git', 'archive', '--format=zip', f'--output={out / "source.zip"}', 'HEAD'], check=True)
    manifest = []
    for name in names:
        data = git('show', f'HEAD:{name}')
        manifest.append({'path':name, 'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()})
    commit = commits[0]
    author = git('show', '-s', '--format=%an <%ae>', 'HEAD').decode().strip()
    committer = git('show', '-s', '--format=%cn <%ce>', 'HEAD').decode().strip()
    archive_hash = hashlib.sha256((out / 'source.zip').read_bytes()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps({'commit':commit, 'author':author, 'committer':committer,
        'history_commits':commits, 'archive_sha256':archive_hash, 'files':manifest}, indent=2) + '\n')
    (out / 'initial.patch').write_bytes(git('show', '--format=fuller', '--no-ext-diff', 'HEAD'))
    lines = ['# Upload review — local package', '', f'Commit: `{commit}`', '',
             f'Author: `{author}`', f'Committer: `{committer}`', '',
             f'Source ZIP SHA256: `{archive_hash}`', '',
             f'Checked every tree in {len(commits)} reachable commit(s). Private-only backup refs are not part of this history.', '',
             'Git destination: private `rsun17/prompt-fragility-probes`, branch `main`.',
             'Colab uploads require separate approval; this script never uploads.', '',
             'Excluded from the entire publishable history: paper, poster, personal validation workflow/instructions, checker, review records, receipts, generated runs, original course materials, credentials, weights and environments.', '',
             'Colab will receive an approved manifest and its expected SHA256, after local validation; no personal validation record is required there.', '',
             'Exact content diff: `initial.patch`. Per-file SHA256: `manifest.json`. Archive: `source.zip`.', '',
             '| Path | Bytes |', '|---|---:|']
    lines += [f"| `{r['path']}` | {r['bytes']} |" for r in manifest]
    (out / 'UPLOAD_REVIEW.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'commit':commit, 'files':len(names), 'history_commits':len(commits),
                      'archive_sha256':archive_hash, 'review':str(out/'UPLOAD_REVIEW.md')}))


if __name__ == '__main__':
    package()
