"""Subject-view and scoped-pick tests (pure logic, synthetic v5 documents).

Always runs. Builds minimal v5-shaped results documents by hand -- the same
shape runner.py writes in subjects mode -- and checks the v4 view transform,
pick scoping and the leakage integration.
"""

import numpy as np
import pytest

from toolkit.identity_eval.checkpoint_compare import build_checkpoint_report
from toolkit.identity_eval.leakage import detect_leakage, resolve_picks, valid_pick
from toolkit.identity_eval.subjects import subject_view

pytestmark = pytest.mark.integration


def _face(index, subject, scores_by_subject, status='assigned'):
    """A v5 face record: scores {model: {source: {subject_id: {mean, max}}}}."""
    return {
        'index': index,
        'bbox': [0, 0, 1, 1],
        'kps': None,
        'det_score': 0.9,
        'subject': subject,
        'subject_status': status,
        'scores': {
            'arcface': {
                'training': {
                    str(sid): {'mean': mean, 'max': mean}
                    for sid, mean in scores_by_subject.items()
                }
            }
        },
    }


def _sample(filename, faces, status='ambiguous', step=1000):
    return {
        'filename': filename,
        'path': f'/samples/{filename}',
        'step': step,
        'prompt_idx': 0,
        'seed': 1,
        'is_raw': False,
        'status': status,
        'face_count': len(faces),
        'primary': None,
        'faces': faces,
        'warnings': [],
    }


def _v5_results(samples):
    return {
        'version': 5,
        'job': 'job',
        'completed': True,
        'subjects_mode': True,
        'subjects': [{'id': 0, 'name': 'A'}, {'id': 1, 'name': 'B'}],
        'sources': ['training'],
        'refsets': {
            'training': {
                'subjects': [
                    {'id': 0, 'n': 10, 'hash': 'h0', 'skipped': {}, 'loo': {'arcface': 0.6}},
                    {'id': 1, 'n': 9, 'hash': 'h1', 'skipped': {}, 'loo': {'arcface': 0.65}},
                ]
            },
            'combined': None,
        },
        'samples': samples,
    }


def _corpus():
    """One sample per interesting case."""
    solo_a = _sample('solo_a.jpg', [_face(0, 0, {0: 0.7, 1: 0.1})], status='evaluated')
    solo_a['primary'] = solo_a['faces'][0]['scores']  # v5 primary shape; view rebuilds it
    solo_b = _sample('solo_b.jpg', [_face(0, 1, {0: 0.1, 1: 0.75})], status='evaluated')
    both = _sample('both.jpg', [_face(0, 0, {0: 0.72, 1: 0.12}), _face(1, 1, {0: 0.15, 1: 0.7})])
    collision = _sample('collision.jpg', [_face(0, 0, {0: 0.7, 1: 0.1}), _face(1, 0, {0: 0.68, 1: 0.1}, status='collision')])
    unassigned = _sample('unassigned.jpg', [_face(0, None, {0: 0.2, 1: 0.2}, status='review')])
    no_face = _sample('no_face.jpg', [], status='failed')
    no_face['warnings'] = ['no face detected']
    return _v5_results([solo_a, solo_b, both, collision, unassigned, no_face])


def test_subject_view_transforms_and_filters():
    results = _corpus()
    view = subject_view(results, 0)
    assert view['version'] == 4
    assert view['subjects_mode'] is False
    assert view['subject_view'] == 0
    by_name = {s['filename']: s for s in view['samples']}
    # solo A stays evaluated with legacy-shaped primary
    assert by_name['solo_a.jpg']['status'] == 'evaluated'
    assert by_name['solo_a.jpg']['primary']['arcface']['training'] == {'mean': 0.7, 'max': 0.7}
    # solo B drops out of subject 0's view
    assert 'solo_b.jpg' not in by_name
    # A+B sample auto-resolves via the assignment (default pick)
    both = by_name['both.jpg']
    assert both['status'] == 'evaluated'
    assert both['picked_subject'] is True and both['subject_face_index'] == 0
    assert both['primary']['arcface']['training'] == {'mean': 0.72, 'max': 0.72}
    # the other subject's face keeps its cross-subject scores (confusion signal)
    assert both['faces'][1]['scores']['arcface']['training'] == {'mean': 0.15, 'max': 0.15}
    # collision stays ambiguous for a user pick
    assert by_name['collision.jpg']['status'] == 'ambiguous'
    # unassigned face sample drops out; no-face sample passes through
    assert 'unassigned.jpg' not in by_name
    assert by_name['no_face.jpg']['status'] == 'failed'
    # refsets shrink to the subject's legacy-shaped entry
    assert view['refsets']['training'] == {'n': 10, 'hash': 'h0', 'skipped': {}, 'loo': {'arcface': 0.6}}
    assert view['refsets']['combined'] is None


def test_subject_view_user_pick_overrides_assignment():
    results = _corpus()
    picks = {'both.jpg': {'face_index': 1, 'subject': 0}}  # user says face 1 is subject 0
    view = subject_view(results, 0, picks)
    both = next(s for s in view['samples'] if s['filename'] == 'both.jpg')
    assert both['status'] == 'ambiguous'  # left for resolve_picks to apply
    resolved, used = resolve_picks(view['samples'], picks, subject_id=0)
    assert used == 1
    picked = next(s for s in resolved if s['filename'] == 'both.jpg')
    assert picked['status'] == 'evaluated'
    assert picked['subject_face_index'] == 1
    assert picked['primary']['arcface']['training'] == {'mean': 0.15, 'max': 0.15}


def test_scoped_pick_does_not_leak_across_subjects():
    results = _corpus()
    picks = {'both.jpg': {'face_index': 0, 'subject': 1}}  # scoped to subject 1
    view0 = subject_view(results, 0, picks)
    both0 = next(s for s in view0['samples'] if s['filename'] == 'both.jpg')
    # in subject 0's view the pick does not apply; auto-assignment stands
    assert both0['status'] == 'evaluated' and both0['subject_face_index'] == 0
    resolved0, used0 = resolve_picks(view0['samples'], picks, subject_id=0)
    assert used0 == 0
    # in subject 1's view the pick applies (face 0 named as subject 1)
    view1 = subject_view(results, 1, picks)
    both1 = next(s for s in view1['samples'] if s['filename'] == 'both.jpg')
    assert both1['status'] == 'ambiguous'
    resolved1, used1 = resolve_picks(view1['samples'], picks, subject_id=1)
    assert used1 == 1


def test_unscoped_pick_on_other_subjects_face_does_not_apply():
    results = _corpus()
    picks = {'both.jpg': {'face_index': 1}}  # no scope; face 1 is assigned to subject 1
    sample = next(s for s in results['samples'] if s['filename'] == 'both.jpg')
    assert valid_pick(sample, picks, subject_id=0) is None
    assert valid_pick(sample, picks, subject_id=1) is not None
    # legacy call (no subject_id) is unchanged
    assert valid_pick(sample, picks) is not None


def test_absent_mark_scoping():
    results = _corpus()
    picks = {'solo_a.jpg': {'subject_absent': True, 'subject': 1}}
    view0 = subject_view(results, 0, picks)
    resolved0, _ = resolve_picks(view0['samples'], picks, subject_id=0)
    solo0 = next(s for s in resolved0 if s['filename'] == 'solo_a.jpg')
    assert solo0['status'] == 'evaluated'  # absent for subject 1 only
    view1 = subject_view(results, 1, picks)
    resolved1, _ = resolve_picks(view1['samples'], picks, subject_id=1)
    # solo A is not in subject 1's view at all (no face of subject 1)
    assert all(s['filename'] != 'solo_a.jpg' for s in resolved1)
    # unscoped absent applies in every view
    picks_all = {'both.jpg': {'subject_absent': True}}
    view0b = subject_view(results, 0, picks_all)
    resolved0b, _ = resolve_picks(view0b['samples'], picks_all, subject_id=0)
    both0b = next(s for s in resolved0b if s['filename'] == 'both.jpg')
    assert both0b['status'] == 'subject_absent' and both0b['primary'] is None


def test_leakage_honors_auto_resolved_and_cross_subject_scores():
    """The confusion signal rides the existing leakage machinery."""
    results = _corpus()
    # make the B face in the A+B sample resemble subject A strongly
    both = next(s for s in results['samples'] if s['filename'] == 'both.jpg')
    both['faces'][1]['scores']['arcface']['training']['0'] = {'mean': 0.66, 'max': 0.66}
    view = subject_view(results, 0)
    block = detect_leakage(view, None, ['arcface'], ['training'], subject_id=0)
    # only the collision sample is unpicked; the auto-resolved A+B sample is
    # evaluable via its assignment markers
    assert block['counts']['unpicked_multi'] == 1
    flagged = [f for f in block['faces'] if f['filename'] == 'both.jpg']
    assert flagged, 'cross-subject face at/above the LOO band should be flagged'
    assert flagged[0]['levels']['arcface']['training'] == 'likely_duplicate'


def test_report_stamps_subject_and_builds_from_view():
    results = _corpus()
    view = subject_view(results, 0)
    report = build_checkpoint_report(view, None, None, None, picks=None, subject_id=0)
    assert report['subject'] == 0
    assert report['version'] == 5
    # legacy call leaves the stamp off
    plain = build_checkpoint_report(results, None, None, None, picks=None)
    assert 'subject' not in plain


def _video_sample(filename, subject, face_counts=(1, 1, 1), status='evaluated'):
    """A v5 video sample as the runner writes it in subjects mode."""
    frame_scores = {
        0: {'mean': 0.9, 'max': 0.9},
        1: {'mean': 0.1, 'max': 0.1},
    }
    face = _face(0, subject, {0: 0.9, 1: 0.1})
    return {
        'filename': filename,
        'path': f'/samples/{filename}',
        'step': 1000,
        'prompt_idx': 0,
        'seed': 1,
        'is_raw': False,
        'status': status,
        'face_count': 1,
        'media': 'video',
        'still_path': f'/frames/{filename}.f0.jpg',
        'subject': subject,
        'primary': {'arcface': {'training': {'mean': 0.42, 'max': 0.5}}},
        'faces': [face],
        'warnings': [],
        'video': {
            'total_frames': 40,
            'frames_sampled': len(face_counts),
            'counts': {'single': sum(1 for c in face_counts if c == 1), 'multi': 0, 'none': 0},
            'frames': [
                {
                    'frame_index': i * 10,
                    'face_count': 1,
                    'scores': {'arcface': {'training': {str(sid): dict(vals) for sid, vals in frame_scores.items()}}},
                }
                for i in range(len(face_counts))
            ],
            'representative_frame': 0,
            'frame0': {'arcface': {'training': {str(sid): dict(vals) for sid, vals in frame_scores.items()}}},
            'frame_spread': {'arcface': {'training': 0.1}},
        },
    }


def test_subject_view_keeps_the_clip_level_video_numbers():
    """A video's primary is the median over the clip, not one frame's score."""
    results = _v5_results([_video_sample('clip_a.mp4', 0), _video_sample('clip_b.mp4', 1)])
    view = subject_view(results, 0)
    by_name = {s['filename']: s for s in view['samples']}
    # the clip belongs to subject 0 only
    assert set(by_name) == {'clip_a.mp4'}
    clip = by_name['clip_a.mp4']
    # primary stays the runner's median, not the representative frame's 0.9
    assert clip['primary'] == {'arcface': {'training': {'mean': 0.42, 'max': 0.5}}}
    assert clip['status'] == 'evaluated'
    assert clip['video']['frame_spread'] == {'arcface': {'training': 0.1}}
    # per-frame scores and frame0 are cut down to this subject (legacy shape)
    assert clip['video']['frame0'] == {'arcface': {'training': {'mean': 0.9, 'max': 0.9}}}
    assert clip['video']['frames'][0]['scores'] == {'arcface': {'training': {'mean': 0.9, 'max': 0.9}}}
    # a user pick lets a clip from another subject into this view
    picks = {'clip_b.mp4': {'face_index': 0, 'subject': 0}}
    assert 'clip_b.mp4' in {s['filename'] for s in subject_view(results, 0, picks)['samples']}
