import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs/recording_svm'


def test_recording_results():
    rows = json.loads((DATA / 'predictions.json').read_text())
    wifi = [r for r in rows if 'wifiScore' in r]
    assert len(wifi) == 928
    assert sum((r['wifiScore'] >= 0) == r['label'] for r in wifi) == 674
    local = [r for r in rows if r['group'] == 'S01']
    assert len(local) == 20
    for rep in range(1, 6):
        assert len({r['activity'] for r in local if r['rep'] == rep}) == 4
    assert {r['id'] for r in local if (r['sessionScore'] >= 0) != r['label']} == {'fall_forward5', 'sit_down3'}
    stress = json.loads((DATA / 'empty_room.json').read_text())
    assert len(stress) == 59 and max(stress) < 0


def test_offline_models():
    script = (ROOT / 'demo/data.js').read_text()
    html = (ROOT / 'Nigraan.html').read_text()
    assert script in html and (ROOT / 'demo/lab.js').read_text() in html
    data = json.loads(script.split('=', 1)[1].rstrip(';'))
    for clip in data['clips']:
        model = data['sessionModels'][str(clip['rep'])]
        x = (np.array(clip['features']) - model['mean']) / model['scale']
        kernel = np.exp(-model['gamma'] * np.sum((model['sv'] - x)**2, axis=1))
        assert np.isclose(kernel @ model['coef'] + model['bias'], clip['sessionScore'])
