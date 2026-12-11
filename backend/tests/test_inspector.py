import numpy as np
from fastapi.testclient import TestClient
from pixel_drift.api import app
from pixel_drift.physics import advance, encode_state, features, initial, N_ACTIONS
from pixel_drift.race import predict_actions, simulate_race
from pixel_drift.track import generate


def test_prediction_matches_real_physics():
    track = generate(100, 'ice')
    car = initial(10., .25, 80.)
    forecast = predict_actions(track, car, 8)
    assert len(forecast['paths']) == N_ACTIONS
    for path in forecast['paths']:
        current = car
        total = 0.
        assert np.allclose(path['points'][0], track.pose(*car[:3])[:2])
        for point in path['points'][1:]:
            current, reward, finished = advance(current, path['action'], track.curvature, track.ds, track.grip)
            total += reward
            assert np.allclose(point, track.pose(*current[:3])[:2])
        assert path['reward'] == round(total, 3)
        assert path['collisions'] == int(current[5] - car[5])


def test_decision_before_after_and_endpoint():
    track = generate(100, 'ice')
    replay = simulate_race(track, ['greedy', 'heuristic'], {})
    for driver in range(2):
        for i in range(1, len(replay['frames'])):
            frame = replay['frames'][i][driver]
            d = frame['decision']
            if d is None:
                continue
            before = tuple(d['before'])
            after, reward, _ = advance(before, d['action'], track.curvature, track.ds, track.grip)
            assert np.allclose(d['after'], after)
            assert d['state'] == encode_state(features(before, track.curvature, track.ds, track.grip))
            assert d['reward'] == round(reward, 3)
            assert np.allclose([frame['x'],frame['y']], track.pose(*after[:3])[:2], atol=.001)
            prior = replay['frames'][i-1][driver]
            assert np.allclose([prior['x'],prior['y']], track.pose(*before[:3])[:2], atol=.001)
    client = TestClient(app)
    payload = {'seed':100, 'surface':'ice', 'car':replay['frames'][1][0]['decision']['before'], 'steps':1}
    response = client.post('/api/predict',json=payload)
    assert response.status_code == 200
    decision = replay['frames'][1][0]['decision']
    chosen = response.json()['paths'][decision['action']]
    assert np.allclose(chosen['points'][1],track.pose(*decision['after'][:3])[:2])
    assert client.post('/api/predict',json={**payload,'steps':21}).status_code == 422
    assert client.post('/api/predict',json={**payload,'surface':'invalid'}).status_code == 400


def test_batch_prediction_preserves_frame_indices_and_matches_single():
    client = TestClient(app)
    track = generate(100, 'ice')
    replay = simulate_race(track, ['heuristic'], {})
    cars = [None] + [f[0]['decision']['before'] for f in replay['frames'][1:5]] + [None]
    body = {'seed':100, 'surface':'ice', 'cars':cars, 'steps':5}
    response = client.post('/api/predict-batch', json=body)
    assert response.status_code == 200
    predictions = response.json()['predictions']
    assert len(predictions) == len(cars)
    assert predictions[0] is None and predictions[-1] is None
    for i in range(1, len(cars)-1):
        single = client.post('/api/predict', json={'seed':100,'surface':'ice','car':cars[i],'steps':5})
        assert predictions[i] == single.json()
    invalid = list(cars[1]); invalid[3] = 133
    assert client.post('/api/predict-batch', json={**body,'cars':[invalid]}).status_code == 400
    assert client.post('/api/predict-batch', json={**body,'cars':[None]*402}).status_code == 422
    assert client.post('/api/predict-batch', json={**body,'steps':21}).status_code == 422
