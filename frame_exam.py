"""CPU-only second exam. See FRAME.md for estimands and limitations."""
import argparse
import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import itertools
import json
from pathlib import Path
import numpy as np
from head import Lockpick, Readings
from tree import Tree
import gnloop


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def smooth(x, alpha=0.125):
    out = x.copy()
    for i in range(1, len(x)):
        out[i] = (1-alpha)*out[i-1] + alpha*x[i]
    return out


def split_streams(ids, tokens, skip=16):
    if not np.array_equal(np.unique(ids), np.arange(16)):
        raise ValueError("Expected 16 held streams from harvest.py in opening/seed order")
    rows = [np.flatnonzero(ids == i) for i in range(16)]
    rows = [r[skip:] for r in rows]
    for a, b in zip(rows[::2], rows[1::2]):
        n = min(len(a), len(b))
        if np.array_equal(tokens[a[:n]], tokens[b[:n]]):
            raise ValueError("Identical or truncated pair cannot test independent recall")
    if min(map(len, rows)) < 16:
        raise ValueError("Need >=16 tokens per continuation after prefix removal")
    return rows


def four_scan(x, keys):
    """Keep reading the current leader, then the three least recently visited rivals."""
    scores = np.zeros(8)
    last = np.full(8, -1)
    result = []
    for t, row in enumerate(x):
        order = np.argsort(last, kind='stable')
        if t < 2:
            pick = order[:4]
        else:
            winner = scores.argmax()
            pick = np.r_[winner, order[order != winner][:3]]
        y = keys[pick] @ row
        decay = np.where(last[pick] < 0, 0, .875 ** (t-last[pick]))
        scores[pick] = decay*scores[pick] + (1-decay)*y
        last[pick] = t
        result.append(scores.copy())
    return np.array(result)


def methods(x, keys, random_axes):
    # Four signed differences. Positive and negative nominate opposite members.
    taps = x @ (keys[:4]-keys[4:]).T
    dense = x @ keys.T
    result = dict(fast8=dense, slow8=smooth(dense), fast4=np.c_[taps, -taps],
                  scan4=four_scan(x, keys), random4=smooth((x @ random_axes) @ unit(keys @ random_axes).T))
    result['slow4'] = smooth(result['fast4'])
    return result


def accuracy(matrix):
    return float(np.trace(matrix)/8)


def frames(h, z):
    ids, tokens = h['text_stream'], h['text_token']
    rows = split_streams(ids, tokens)
    axes = np.random.default_rng(42).standard_normal((z.shape[1], 4)).astype('f')
    # One independent exemplar per opening. Reverse the roles, never pool streams.
    conf = {}
    replay, switches = [], {}
    for fold in (0, 1):
        ref, test = rows[fold::2], rows[1-fold::2]
        means = np.stack([z[r].mean(0) for r in ref])
        centre = means.mean(0)
        keys = unit(means-centre)
        vocab, ix = np.unique(tokens, return_inverse=True)
        ix = ix.reshape(-1)
        counts = np.stack([np.bincount(ix[r], minlength=len(vocab)) for r in ref])
        bow = unit(counts.astype(float))
        for i, r in enumerate(test):
            x = z[r]-centre
            outputs = methods(x, keys, axes)
            # Same causal decay for the observed-token baseline.
            outputs['tokens'] = smooth(bow[:, ix[r]].T)
            for name, scores in outputs.items():
                pred = scores.argmax(1)
                conf.setdefault(name, np.zeros((8, 8)))[i] += np.bincount(
                    pred[8:], minlength=8)/(2*(len(r)-8))
            replay.append(dict(fold=fold, opening=i, tokens=h['text_token_str'][r].tolist(),
                               slow=outputs['slow4'].argmax(1).tolist(),
                               fast=outputs['fast8'].argmax(1).tolist(),
                               taps=outputs['slow4'][:, :4].round(4).tolist(),
                               scan=outputs['scan4'].argmax(1).tolist()))
            # Hidden splice, fixed 16+16 positions. No reset at the boundary.
            for j, other in enumerate(test):
                tail = other[-16:]
                prefix = r[-32:-16] if len(r) >= 32 else None
                if prefix is None:
                    continue
                stream = z[np.r_[prefix, tail]]-centre
                for name, scores in methods(stream, keys, axes).items():
                    pred = scores.argmax(1)
                    key = 'stay' if i == j else 'switch'
                    switches.setdefault(name, {}).setdefault(key, []).append(pred[16:] == j)
    result = {}
    for name, m in conf.items():
        result[name] = dict(accuracy=accuracy(m), by_opening=m.diagonal().tolist())
        for kind, a in switches.get(name, {}).items():
            result[name][kind] = dict(n=len(a), accuracy_by_tick=np.mean(a, axis=0).tolist())
    # One primary association test. Permute matching of whole passages, never individual tokens.
    # Only fold 0 here, so predictions and their adaptive schedules stay fixed.
    matrix = np.array([np.bincount(s['scan'][8:], minlength=8)/(len(s['scan'])-8)
                       for s in replay[:8]])
    perm = np.array(list(itertools.permutations(range(8))))
    null = matrix[np.arange(8), perm].sum(1)
    result['scan4_fold0'] = dict(accuracy=accuracy(matrix),
                                 permutation_p=float(np.mean(null >= np.trace(matrix)-1e-10)))
    return result, replay


def steady(table):
    start, period, trace = gnloop.ecg.find_cycle(gnloop.loop(table), max_ticks=4000)
    if period is None:
        return None
    active = np.array(trace[start:start+period])[:, 2] > 0
    return int(np.sum(active & ~np.roll(active, 1)))


def listener(tree, zr, targets):
    """Contrast the answer against the strongest *other* word on the same riddle."""
    leaf = zr[:, tree.leaf_of]
    rows = []
    for z, scores, w in zip(zr, leaf, targets):
        if w < 0:
            continue
        rival = int(next(i for i in np.argsort(-scores) if i != w))
        record = []
        for candidate in (w, rival):
            node = tree.leaf_of[candidate]
            group = tree.children[tree.parent[node]]
            table = gnloop.curve(tree, z, node)
            beats = steady(table)
            record.append([float(scores[candidate]), int(scores[candidate] > 1.), float(np.clip(z[group]/4, 0, 1).sum()),
                           None if beats is None else int(beats > 0)])
        rows.append(record)
    result = {}
    for j, name in enumerate(('word_z', 'threshold_z_gt_1', 'sibling_sum', 'cycle_pulse')):
        pairs = [(a[j], b[j]) for a, b in rows if None not in (a[j], b[j])]
        result[name] = dict(n=len(pairs), unresolved=len(rows)-len(pairs),
                            paired_win=float(np.mean([(a>b)+.5*(a==b) for a,b in pairs])) if pairs else None)
        if j in (1, 3) and pairs:
            result[name].update(answer_rate=float(np.mean([a for a,b in pairs])),
                                rival_rate=float(np.mean([b for a,b in pairs])))
    return result


def search(tree, cal, test):
    reader = Readings(tree, cal)
    z = reader.z(test)
    truth = reader.word_z(z).argmax(1)
    results = {}
    for backtrack, name in ((True, 'pick'), (False, 'greedy')):
        rows = [Lockpick(tree, backtrack=backtrack).run(row, 60) for row in z]
        reads = np.array([a['reads'] for a in rows])
        results[name] = dict(hit=float(np.mean([a['word']==w for a,w in zip(rows,truth)])),
                             reads=float(reads.mean()),
                             expected_random=float(np.minimum(1, reads/tree.N).mean()))
    return results, z


def run(h, layer, geometry):
    cal = h['cal_'+layer].astype('f')
    test = h['riddle_'+layer].astype('f')
    text = h['text_'+layer].astype('f')
    mu, sd = cal.mean(0), cal.std(0)+1e-6
    frame, replay = frames(h, (text-mu)/sd)
    old, zr = search(geometry, cal, test)
    gn = listener(geometry, zr, h['riddle_target'])
    # Correlation of word columns across calibration positions, never held streams.
    activity = Tree(((cal-mu)/sd).T, geometry.words)
    new, _ = search(activity, cal, test)
    return dict(frames=frame, geometry=old, coactivation=new, listener=gn), replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--harvest', default='runs/harvest.npz')
    parser.add_argument('--out', default='runs/frames')
    parser.add_argument('--layers', nargs='+', default=['L21','final'],
                        choices=['L7','L14','L21','final'])
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    with np.load(args.harvest, allow_pickle=False) as h:
        geometry = Tree(h['U'].astype('f'), h['words'].tolist())
        report = dict(bank=geometry.N, layers={})
        for layer in args.layers:
            print('Reading', layer, flush=True)
            result, replay = run(h, layer, geometry)
            report['layers'][layer] = result
            print('  story', {k: round(v['accuracy'], 3) for k,v in result['frames'].items()})
            print('  riddle pick', {k: result[k]['pick']['hit'] for k in ('geometry','coactivation')})
            print('  paired win', {k:v['paired_win'] for k,v in result['listener'].items()})
            template = Path(__file__).with_name('replay.html').read_text(encoding='utf-8')
            payload = json.dumps(dict(layer=layer, rows=replay), allow_nan=False).replace('<',r'\u003c')
            (out/f'{layer}.html').write_text(template.replace('/*DATA*/null',payload), encoding='utf-8')
        (out/'frame_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('Saved report and standalone replay in', out)


if __name__ == '__main__':
    main()
