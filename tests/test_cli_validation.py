from pathlib import Path
import hashlib
import json
from unittest.mock import patch
import pytest
from prompt_fragility.budget import recommend_allocation
from prompt_fragility.io import load_config, write_json, file_digest, write_jsonl
from prompt_fragility.generate import make_manifest
from prompt_fragility.validation import load_verified_manifest


def manifest_fixture(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/smoke.json')
    rows = make_manifest(config)
    path = tmp_path / 'manifest.jsonl'
    write_jsonl(path, rows)
    return config, path, rows


def test_budget_preserves_twice_candidate_cap_and_headroom():
    result = recommend_allocation(screening_s=1, feature_s=1, panel_s=12, gpu_hourly_usd=20)
    assert result['recommended_eligible_target'] == 400
    assert result['estimates'][0]['estimated_usd'] == pytest.approx(400*16/3600*20)
    assert result['not_purchase_authorization'] is True


def test_manifest_requires_external_digest_and_rejects_changed_data(tmp_path):
    _, path, expected = manifest_fixture(tmp_path)
    sha = file_digest(path)
    for invalid in (None, '', 'a'*63, 'g'*64):
        with pytest.raises(ValueError, match='manifest-sha256'):
            load_verified_manifest(path, invalid)
    rows, verification = load_verified_manifest(path, sha.upper())
    assert rows == expected
    assert verification['manifest_sha256'] == sha
    assert not {'reviewer', 'checker_sha256', 'templates_reviewed'} & verification.keys()
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='mismatch'):
        load_verified_manifest(path, sha)


def test_matching_hash_does_not_replace_structural_checks(tmp_path):
    _, path, rows = manifest_fixture(tmp_path)
    rows[0]['gold'] = 'NO' if rows[0]['gold'] == 'YES' else 'YES'
    write_jsonl(path, rows)
    with pytest.raises(ValueError):
        load_verified_manifest(path, file_digest(path))
    path.write_bytes(b'')
    with pytest.raises(ValueError, match='empty'):
        load_verified_manifest(path, hashlib.sha256(b'').hexdigest())


def test_wrong_digest_prevents_backend_loading(tmp_path):
    from prompt_fragility.cli import infer
    config, _, _ = manifest_fixture(tmp_path)
    with patch('prompt_fragility.inference.run_inference') as backend:
        with pytest.raises(ValueError, match='mismatch'):
            infer(config, tmp_path, 'hf', '0'*64)
        backend.assert_not_called()
    assert not (tmp_path/'manifest_verification.json').exists()


def test_hf_uses_verified_snapshot_without_private_receipts(tmp_path):
    from prompt_fragility.cli import infer
    config, path, expected = manifest_fixture(tmp_path)
    sha = file_digest(path)
    # If the CLI rereads the manifest after verification, this test fails.
    with patch('prompt_fragility.cli.read_jsonl', side_effect=AssertionError('second read')):
        with patch('prompt_fragility.inference.run_inference', return_value={'status':'mock'}) as backend:
            assert infer(config, tmp_path, 'hf', sha) == {'status':'mock'}
    assert backend.call_args.args[1] == expected
    assert (tmp_path/'manifest_verification.json').exists()
    assert not (tmp_path/'human_validation.json').exists()


def test_precision_cannot_silently_change(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root/'configs/smoke.json').read_text())
    config['model']['dtype'] = 'bfloat16'
    path = tmp_path/'changed.json'
    write_json(path, config)
    with pytest.raises(ValueError, match='FP16'):
        load_config(path)
