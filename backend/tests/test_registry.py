import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pixel_drift import api
from pixel_drift.registry import list_checkpoints, resolve_checkpoint
from pixel_drift.train import train, load_policy
from pixel_drift.physics import N_ACTIONS


@pytest.mark.parametrize('name', ['qlearning', 'sarsa', 'dqn', 'ppo'])
def test_registry_resume_matches_uninterrupted(name, tmp_path):
    final = train(name, 6, seed=13, output=tmp_path, checkpoint_every=3)
    versions = list_checkpoints(tmp_path, name)
    assert {v['episodes'] for v in versions} == {0, 3, 6}
    middle = next(v for v in versions if v['episodes'] == 3)
    _, original_path = resolve_checkpoint(tmp_path, name, final['checkpoint'])
    original_bytes = original_path.read_bytes()
    resumed = train(name, 3, seed=99, output=tmp_path, resume=middle['id'], checkpoint_every=3)
    assert resumed['episodes'] == 6 and resumed['seed'] == 13
    assert resumed['parent'] == middle['id']
    assert resumed['resumeMode'] == 'full'
    assert resumed['history'] == final['history']
    assert original_path.read_bytes() == original_bytes
    _, new_path = resolve_checkpoint(tmp_path, name, resumed['checkpoint'])
    with np.load(original_path) as old, np.load(new_path) as new:
        for key in old.files:
            if key != 'meta':
                np.testing.assert_array_equal(old[key], new[key], err_msg=key)
        if name in ('dqn', 'ppo'):
            assert json.loads(str(old['meta']))['rngState'] == json.loads(str(new['meta']))['rngState']


def test_race_selects_different_checkpoints_of_same_algorithm(tmp_path, monkeypatch):
    final = train('qlearning', 6, seed=13, output=tmp_path, checkpoint_every=3)
    zero = next(v for v in list_checkpoints(tmp_path, 'qlearning') if v['episodes'] == 0)
    monkeypatch.setattr(api, 'MODEL_DIR', tmp_path)
    with TestClient(api.app) as client:
        result = client.post('/api/race', json={'seed': 11, 'equalStart': True, 'drivers': [
            {'name': 'Zero', 'model': 'qlearning', 'checkpoint': zero['id']},
            {'name': 'Trained', 'model': 'qlearning', 'checkpoint': final['checkpoint']},
        ]})
        assert result.status_code == 200, result.text
        replay = result.json()
        assert replay['drivers'][0]['checkpoint'] == zero['id']
        assert replay['drivers'][1]['checkpoint'] == final['checkpoint']
        assert replay['frames'][0][0]['x'] == replay['frames'][0][1]['x']
        for index, checkpoint in enumerate((zero['id'], final['checkpoint'])):
            q, _ = load_policy('qlearning', tmp_path, checkpoint)
            decision = replay['frames'][1][index]['decision']
            assert len(decision['q']) == N_ACTIONS
            np.testing.assert_allclose(decision['q'], q[decision['state']], atol=1e-4)
        assert client.post('/api/race', json={'drivers': [{'name':'Bad','model':'qlearning','checkpoint':'../bad'}]}).status_code == 409
        models = client.get('/api/models').json()
        assert next(m for m in models if m['id']=='qlearning')['latestCheckpoint'] == final['checkpoint']
