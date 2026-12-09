"""Regenerate the C tuning diagnosis and geometry cited by the ROBOT report.

Run from the repository root: python report/individual/reproduce_robot_evidence.py
Uses the given simulator/tracker and never edits stored experiment results.
"""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / 'src'), str(root / 'src' / 'robot')]
from day23_common.lab import Lab
from robot_lab import experiments as E

lab = Lab(E)
res = lab.load('2A202604015')
rows, events = [], []
for seed in res['seeds']['tuning']:
    env = lab.env(seed, 'normal')
    outs, _ = E.run(env, E.Config(**res['C']['chosen_config']))
    diagnosis = E.diagnose(env, outs)
    events += [{'seed': seed, **event} for event in diagnosis.pop('_events')]
    rows.append({'seed': seed, 'split': 'tuning', 'density': 'normal', **diagnosis})
lab.write_csv('diagnose_C_tuning', rows)
lab.write_csv('diagnose_C_tuning_events', events)
print('C diagnosis regenerated from C chosen_config, tuning only.')
# Replay geometry around the immediate lookalike switch in the C event log.
env = lab.env(res['seeds']['tuning'][0], 'normal')
outs, _ = E.run(env, E.Config(**res['C']['chosen_config']))
E.view(env, outs, lab.res_dir / 'view_C_tuning0_normal.html', title='C · seed 547703')
evidence = []
for k in (437, 438, 439):
    for person in (0, 1):
        if person not in env.gt_ids[k]:
            continue
        gi = list(env.gt_ids[k]).index(person)
        box = env.gt_boxes[k][gi]
        tb = np.array([b for _, b in outs[k]]).reshape(-1, 4)
        sims = E.iou_matrix(box[None], tb)[0]
        for j in np.flatnonzero(sims >= .5):
            evidence.append({'seed': env.seed, 'config': 'C-chosen', 't_s': k / 10,
                             'person': person, 'track_id': outs[k][j][0], 'iou': round(float(sims[j]), 6),
                             'gt_box': box.round(3).tolist(), 'track_box': tb[j].round(3).tolist()})
lab.write_csv('lookalike_C_frames', evidence)
print(json.dumps(evidence, ensure_ascii=False, indent=2))
