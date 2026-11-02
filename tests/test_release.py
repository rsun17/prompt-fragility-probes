"""Ensure excluding today's files also excludes their Git history."""
import importlib.util
from pathlib import Path
import subprocess
import pytest

spec = importlib.util.spec_from_file_location('package_release', Path(__file__).resolve().parents[1]/'scripts/package_release.py')
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, stderr=subprocess.DEVNULL).decode().strip()


def test_private_path_in_ancestor_cannot_be_packaged(tmp_path):
    git(tmp_path, 'init', '-q')
    git(tmp_path, 'config', 'user.name', 'Fixture')
    git(tmp_path, 'config', 'user.email', 'fixture@example.invalid')
    (tmp_path/'paper').mkdir()
    (tmp_path/'paper/main.tex').write_text('Private fixture only')
    (tmp_path/'README.md').write_text('Public fixture')
    git(tmp_path, 'add', '.')
    git(tmp_path, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'initial')
    git(tmp_path, 'rm', '-q', 'paper/main.tex')
    git(tmp_path, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'remove')
    with pytest.raises(ValueError, match='paper/main.tex'):
        release.verify_history(tmp_path)
    # A new root retains only today's allowed tree; private backups stay local.
    old = git(tmp_path, 'rev-parse', 'HEAD')
    git(tmp_path, 'update-ref', 'refs/local-only/backup', old)
    tree = git(tmp_path, 'rev-parse', 'HEAD^{tree}')
    clean = git(tmp_path, 'commit-tree', tree, '-m', 'clean root')
    assert release.verify_history(tmp_path, clean) == [clean]


@pytest.mark.parametrize('path', [
    'paper/main.tex', 'poster/main.tex', 'private_validation/workflow.py',
    'docs/HUMAN_VALIDATION.md', 'docs/STATE.json', 'scripts/export_review.py',
    'data/human_validation.json', 'runs/pilot/manifest.jsonl', '.env.local',
])
def test_local_material_is_rejected(path):
    assert release.forbidden_path(path)


def test_generic_validation_code_is_publishable():
    assert not release.forbidden_path('src/prompt_fragility/validation.py')
    assert not release.forbidden_path('tests/test_cli_validation.py')
