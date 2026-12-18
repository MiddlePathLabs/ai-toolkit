"""Runner subjects-mode tests (pure logic, monkeypatched embedders).

Always runs: no face models needed. The runner's model-facing methods are
monkeypatched with synthetic L2-normalized embeddings around orthogonal base
directions, so within-subject cosines are high and cross-subject near zero.
"""

import numpy as np
import pytest

from toolkit.identity_eval import IdentityEvalRunner
from toolkit.identity_eval.refs import (
    confirmed_subject_meta,
    face_subject_override,
    load_selection,
    prune_selection,
    save_selection,
)
from toolkit.identity_eval.runner import RESULTS_VERSION, RESULTS_VERSION_SUBJECTS
from toolkit.identity_eval.subjects import resolve_subject_votes

pytestmark = pytest.mark.integration

DIM = 8


def _vec(base, noise, rng):
    v = np.zeros(DIM)
    v[base] = 1.0
    v += noise * rng.randn(DIM)
    return v / np.linalg.norm(v)


def _subject_vectors(base, n, rng, noise=0.05):
    return [_vec(base, noise, rng) for _ in range(n)]


class _FakeEmbedder:
    def __init__(self, sig):
        self.model_sig = sig


def _runner(tmp_path, monkeypatch, models=('m1',)):
    runner = IdentityEvalRunner(job_name='job', output_root=str(tmp_path))
    embedders = {m: _FakeEmbedder(f'fake:{m}') for m in models}
    monkeypatch.setattr(runner, '_embedders', lambda: embedders)
    monkeypatch.setattr(runner, '_face_vectors', lambda face: dict(face.get('vectors') or {}))
    return runner


def _ref_record(key, faces, status='ok', sha='sha-x'):
    return {
        'path': key,
        'name': key.rsplit('/', 1)[-1],
        'sha': sha,
        'status': status,
        'faces': [
            {'index': i, 'bbox': [0, 0, 10, 10], 'kps': [[0, 0]] * 5, 'det_score': 0.9, 'vectors': vectors}
            for i, vectors in enumerate(faces)
        ],
    }


def _two_subject_refsets(rng):
    avecs = np.stack(_subject_vectors(0, 4, rng))
    bvecs = np.stack(_subject_vectors(1, 4, rng))
    return {
        'training': {
            0: {'matrices': {'m1': avecs}, 'members': [{'key': f'a{i}.jpg', 'face_index': 0} for i in range(4)]},
            1: {'matrices': {'m1': bvecs}, 'members': [{'key': f'b{i}.jpg', 'face_index': 0} for i in range(4)]},
        },
        'combined': None,
    }


def test_resolve_subject_votes_rules():
    assert resolve_subject_votes({}) == (None, 'review', None)
    agree = {'m1': {'subject': 0, 'margin': 0.5}, 'm2': {'subject': 0, 'margin': 0.3}}
    assert resolve_subject_votes(agree) == (0, 'assigned', 0.3)
    abstain = {'m1': {'subject': 0, 'margin': 0.5}, 'm2': {'subject': None, 'margin': None}}
    assert resolve_subject_votes(abstain) == (None, 'review', None)
    disagree = {'m1': {'subject': 0, 'margin': 0.5}, 'm2': {'subject': 1, 'margin': 0.4}}
    assert resolve_subject_votes(disagree) == (None, 'review', None)


def test_selection_subject_helpers():
    assert face_subject_override(None, 0) is None
    assert face_subject_override({'face_subjects': {'1': 2}}, 1) == 2
    assert face_subject_override({'face_subjects': {'1': 2}}, 0) is None
    assert face_subject_override({'face_subjects': {'1': True}}, 1) is None
    assert confirmed_subject_meta(None) is None
    assert confirmed_subject_meta({'subjects': {'confirmed': False, 'subjects': []}}) is None
    meta = {'confirmed': True, 'subjects': [{'id': 0, 'name': 'A'}]}
    assert confirmed_subject_meta({'subjects': meta}) == meta


def test_prune_selection_carries_subjects():
    selection = {
        'version': 1,
        'training_refs': {'a.jpg': {'excluded': True}},
        'external_refs': {},
        'sample_picks': {'s.jpg': {'face_index': 0}},
        'subjects': {'confirmed': True, 'subjects': [{'id': 0, 'name': 'A'}]},
    }
    pruned = prune_selection(selection, [], [])
    assert pruned['subjects'] == selection['subjects']
    assert pruned['sample_picks'] == selection['sample_picks']


def test_serialize_refsets_both_modes():
    pooled = {'training': {'n': 3, 'hash': 'h', 'skipped': {}, 'loo': {'m1': 0.5}, 'matrices': {}, 'members': []}}
    legacy = IdentityEvalRunner._serialize_refsets(pooled, subjects_mode=False)
    assert legacy['training']['n'] == 3 and 'subjects' not in legacy['training']
    per_subject = {'training': {0: {'n': 2, 'hash': 'h0', 'skipped': {}, 'loo': {}}, 1: {'n': 1, 'hash': 'h1', 'skipped': {}, 'loo': {}}}}
    totals = {'training': {'excluded': 1, 'unassigned': 2}}
    v5 = IdentityEvalRunner._serialize_refsets(per_subject, subjects_mode=True, skipped_totals=totals)
    assert [s['id'] for s in v5['training']['subjects']] == [0, 1]
    assert v5['training']['subjects'][0]['n'] == 2
    assert v5['training']['skipped'] == {'excluded': 1, 'unassigned': 2}
    assert RESULTS_VERSION_SUBJECTS == RESULTS_VERSION + 1


def test_subject_assignment_lookup_overrides_win(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    proposal = {
        'faces': [
            {'key': 'a.jpg', 'face_index': 0, 'status': 'anchor', 'subject': 0},
            {'key': 'b.jpg', 'face_index': 0, 'status': 'review', 'subject': None},
            {'key': 'c.jpg', 'face_index': 1, 'status': 'proposed', 'subject': 1},
        ]
    }
    selection = {'training_refs': {'c.jpg': {'face_subjects': {'1': 0}}}}
    lookup = runner._subject_assignment_lookup(proposal, selection)
    assert lookup[('a.jpg', 0)] == 0
    assert ('b.jpg', 0) not in lookup
    assert lookup[('c.jpg', 1)] == 0  # selection override beats the proposal


def test_build_subject_refsets_groups_and_skips(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    rng = np.random.RandomState(100)
    avecs = _subject_vectors(0, 3, rng)
    bvecs = _subject_vectors(1, 2, rng)
    images = [
        _ref_record('a0.jpg', [{'m1': avecs[0]}], sha='s0'),
        _ref_record('a1.jpg', [{'m1': avecs[1]}], sha='s1'),
        _ref_record('b0.jpg', [{'m1': bvecs[0]}], sha='s2'),
        _ref_record('multi.jpg', [{'m1': avecs[2]}, {'m1': bvecs[1]}], status='needs_review', sha='s3'),
        _ref_record('stranger.jpg', [{'m1': _vec(2, 0.05, rng)}], sha='s4'),
        _ref_record('excluded.jpg', [{'m1': avecs[0]}], sha='s5'),
    ]
    entries = {'excluded.jpg': {'excluded': True}}
    lookup = {
        ('a0.jpg', 0): 0, ('a1.jpg', 0): 0, ('b0.jpg', 0): 1,
        ('multi.jpg', 0): 0, ('multi.jpg', 1): 1,
        # stranger.jpg deliberately unassigned
    }
    refsets, skipped = runner._build_subject_refsets(images, entries, 'training', lookup)
    assert set(refsets) == {0, 1}
    assert refsets[0]['n'] == 3 and refsets[1]['n'] == 2
    assert refsets[0]['matrices']['m1'].shape == (3, DIM)
    # exclusions and unassigned faces are source-level facts, not one
    # subject's: they never land on a per-subject refset
    assert skipped['unassigned'] == 1
    assert skipped['excluded'] == 1
    assert refsets[0]['skipped'] == {'error': 0}
    assert refsets[0]['loo']['m1'] is not None
    merged = runner._merge_subject_refsets(refsets, None)
    assert merged[0]['n'] == 3 and merged[1]['n'] == 2


def test_face_records_subjects_scores_and_assignment(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    rng = np.random.RandomState(110)
    refsets = _two_subject_refsets(rng)
    a_face = {'index': 0, 'bbox': [0, 0, 1, 1], 'kps': None, 'det_score': 0.9, 'vectors': {'m1': _vec(0, 0.05, rng)}}
    stranger_face = {'index': 0, 'bbox': [0, 0, 1, 1], 'kps': None, 'det_score': 0.9, 'vectors': {'m1': _vec(2, 0.05, rng)}}
    records = runner._face_records_subjects([a_face, stranger_face], refsets, ['training'], {'m1': 0.5})
    assigned, stranger = records
    # v5 score shape: model -> source -> subject id -> mean/max
    assert set(assigned['scores']['m1']['training']) == {'0', '1'}
    assert assigned['scores']['m1']['training']['0']['mean'] > 0.9
    assert assigned['scores']['m1']['training']['1']['mean'] < 0.2
    assert assigned['subject'] == 0 and assigned['subject_status'] == 'assigned'
    assert stranger['subject'] is None and stranger['subject_status'] == 'review'
    # legacy per-face closest-ref shape: model -> source -> reference
    assert set(assigned['closest_ref']['m1']) == {'training'}
    assert assigned['closest_ref']['m1']['training']['subject'] == 0
    assert assigned['closest_ref']['m1']['training']['key'] is not None


def test_score_sample_subjects_status_and_collision(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    rng = np.random.RandomState(120)
    refsets = _two_subject_refsets(rng)
    ctx = {'thresholds': {'m1': 0.5}, 'proposal': {'subjects': []}}

    def face(vec, index=0):
        return {'index': index, 'bbox': [0, 0, 1, 1], 'kps': None, 'det_score': 0.9, 'vectors': {'m1': vec}}

    # single A-like face -> evaluated, primary keeps the legacy shape
    out = runner._score_sample_subjects({'warnings': [], 'faces': []}, [face(_vec(0, 0.05, rng))], refsets, ['training'], ctx)
    assert out['status'] == 'evaluated'
    assert out['primary']['m1']['training']['mean'] > 0.9
    assert set(out['primary']['m1']['training']) == {'mean', 'max'}

    # single stranger face -> ambiguous, no primary
    out = runner._score_sample_subjects({'warnings': [], 'faces': []}, [face(_vec(2, 0.05, rng))], refsets, ['training'], ctx)
    assert out['status'] == 'ambiguous' and out['primary'] is None

    # two faces both assigned to subject 0 -> collision flags
    out = runner._score_sample_subjects(
        {'warnings': [], 'faces': []},
        [face(_vec(0, 0.05, rng), 0), face(_vec(0, 0.05, rng), 1)],
        refsets, ['training'], ctx,
    )
    assert out['status'] == 'ambiguous'
    assert all(f['subject_status'] == 'collision' for f in out['faces'])
    assert any('duplication' in w for w in out['warnings'])


def test_selection_roundtrip_with_subjects(tmp_path):
    path = str(tmp_path / 'selection.json')
    selection = {
        'version': 1,
        'training_refs': {'a.jpg': {'face_subjects': {'0': 0, '1': 1}}},
        'external_refs': {},
        'sample_picks': {},
        'subjects': {'confirmed': True, 'subjects': [{'id': 0, 'name': 'A'}, {'id': 1, 'name': 'B'}]},
    }
    save_selection(path, selection)
    loaded = load_selection(path)
    assert loaded['subjects']['confirmed'] is True
    assert face_subject_override(loaded['training_refs']['a.jpg'], 1) == 1
    assert confirmed_subject_meta(loaded)['subjects'][1]['name'] == 'B'
