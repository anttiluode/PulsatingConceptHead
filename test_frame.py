import json
import sys
import numpy as np
import frame_exam as f


def fixture():
    rng = np.random.default_rng(42)
    streams = np.repeat(np.arange(16), 64)
    x = rng.normal(size=(len(streams), 32)).astype('f')
    x[np.arange(len(x)), streams//2] += 6
    return dict(text_stream=streams, text_token=np.arange(len(x)),
                text_token_str=np.array([' dog']*len(x)), text_L21=x,
                U=rng.normal(size=(32, 16)), words=np.array(list(map(str,range(32)))),
                cal_L21=rng.normal(size=(100,32)), riddle_L21=x[::128],
                riddle_target=np.arange(8))


def test_no_future_reads():
    x = fixture()['text_L21']
    keys = np.eye(32)[:8]
    a = f.four_scan(x[:30], keys)
    np.testing.assert_allclose(a, f.four_scan(x, keys)[:30])


def test_sibling_equivalence_and_period():
    tree = f.Tree(np.eye(4), list('abcd'))
    z = np.arange(tree.size)
    assert f.gnloop.curve(tree,z,1) == f.gnloop.curve(tree,z,2)
    assert f.steady(f.gnloop.ecg.response_table(256)) > 0
    assert f.steady(dict.fromkeys(f.gnloop.Q_RANGE,0.)) == 0


def test_replay(tmp_path, monkeypatch):
    h = fixture()
    np.savez(tmp_path/'h.npz', **h)
    monkeypatch.setattr(sys, 'argv', ['frame_exam.py','--layers','L21','--out',str(tmp_path),
                                     '--harvest',str(tmp_path/'h.npz')])
    f.main()
    m = json.loads((tmp_path/'frame_report.json').read_text())['layers']['L21']['frames']
    assert m['scan4']['accuracy'] > .95
    assert m['scan4_fold0']['permutation_p'] < .01
    assert m['scan4']['switch']['n'] == 112
    assert '/*DATA*/null' not in (tmp_path/'L21.html').read_text(encoding='utf-8')
