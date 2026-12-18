"""Subject proposal engine tests (pure logic, synthetic embeddings).

Always runs: no face models or dataset fixtures needed. Vectors are
synthetic L2-normalized embeddings around orthogonal base directions, so
within-subject cosines are high and cross-subject cosines near zero.
"""

import numpy as np
import pytest

from toolkit.identity_eval.subjects import (
    REASON_COLLISION,
    REASON_LOW_CONFIDENCE,
    REASON_MODEL_DISAGREEMENT,
    REASON_NO_ANCHORS,
    average_linkage,
    otsu_threshold,
    propose_subjects,
)

pytestmark = pytest.mark.integration

DIM = 8


def _vec(base, noise, rng):
    v = np.zeros(DIM)
    v[base] = 1.0
    v += noise * rng.randn(DIM)
    return v / np.linalg.norm(v)


def _subject_vectors(base, n, rng, noise=0.05):
    return [_vec(base, noise, rng) for _ in range(n)]


def _face(key, face_index, vectors, status='ok', source='training', excluded=False, confirmed=None, image_key=None):
    return {
        'key': key,
        'image_key': image_key or key,
        'source': source,
        'face_index': face_index,
        'status': status,
        'excluded': excluded,
        'confirmed_subject': confirmed,
        'vectors': vectors,
    }


def _two_subject_faces(seed=0, noise=0.05, models=('m1',)):
    """6 solo-A anchors, 6 solo-B anchors, one A+B image, one A+stranger image."""
    rng = np.random.RandomState(seed)
    faces = []
    avecs = _subject_vectors(0, 6, rng, noise)
    bvecs = _subject_vectors(1, 6, rng, noise)
    for i, v in enumerate(avecs):
        faces.append(_face(f'a{i}.jpg', 0, {m: v for m in models}))
    for i, v in enumerate(bvecs):
        faces.append(_face(f'b{i}.jpg', 0, {m: v for m in models}))
    # A+B image: face 0 = A-like, face 1 = B-like
    faces.append(_face('ab.jpg', 0, {m: _vec(0, noise, rng) for m in models}, status='needs_review'))
    faces.append(_face('ab.jpg', 1, {m: _vec(1, noise, rng) for m in models}, status='needs_review'))
    # A+stranger image: face 0 = A-like, face 1 = stranger (orthogonal to both)
    faces.append(_face('as.jpg', 0, {m: _vec(0, noise, rng) for m in models}, status='needs_review'))
    faces.append(_face('as.jpg', 1, {m: _vec(2, noise, rng) for m in models}, status='needs_review'))
    return faces


def _by_key(doc, key, face_index):
    for f in doc['faces']:
        if f['key'] == key and f['face_index'] == face_index:
            return f
    raise AssertionError(f'face {key}#{face_index} missing from proposal')


# --------------------------------------------------------------------- otsu

def test_otsu_separates_bimodal_values():
    values = np.concatenate([np.random.RandomState(1).rand(50) * 0.1, 0.8 + np.random.RandomState(2).rand(50) * 0.1])
    threshold = otsu_threshold(values)
    assert 0.1 < threshold < 0.8


def test_otsu_constant_and_empty_inputs():
    assert otsu_threshold([]) == 0.0
    assert otsu_threshold([0.5, 0.5, 0.5]) == 0.5


# --------------------------------------------------------- average linkage

def test_average_linkage_splits_clean_groups():
    rng = np.random.RandomState(3)
    vectors = np.stack(_subject_vectors(0, 5, rng) + _subject_vectors(1, 5, rng))
    clusters = average_linkage(vectors, threshold=0.5)
    assert sorted(len(c) for c in clusters) == [5, 5]


def test_average_linkage_resists_single_bridge_pair():
    """One mutually-similar cross-subject pair must not chain the clusters.

    Regression test for the Phase 0 spike failure: single-linkage connected
    components merged all anchors through one above-threshold bridge edge.
    """
    rng = np.random.RandomState(4)
    a = _subject_vectors(0, 5, rng, noise=0.02)
    b = _subject_vectors(1, 5, rng, noise=0.02)

    def mixed(primary, secondary, weight):
        v = np.zeros(DIM)
        v[primary] = 1.0
        v[secondary] = weight
        return v / np.linalg.norm(v)

    # a[0] and b[0] resemble each other (cosine ~0.55, above the 0.5
    # threshold) while each still resembles its own group far more (~0.96)
    a[0] = mixed(0, 1, 0.3)
    b[0] = mixed(1, 0, 0.3)
    vectors = np.stack(a + b)
    threshold = 0.5

    # single linkage chains through the bridge edge: one component of 10
    sims = vectors @ vectors.T
    np.fill_diagonal(sims, -1.0)
    parent = list(range(10))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(10):
        for j in range(i + 1, 10):
            if sims[i, j] >= threshold:
                parent[find(i)] = find(j)
    assert len({find(i) for i in range(10)}) == 1

    # average linkage keeps the two subjects apart
    clusters = average_linkage(vectors, threshold)
    assert sorted(len(c) for c in clusters) == [5, 5]


# ------------------------------------------------------------ propose_subjects

def _recompute_average_linkage(vectors, threshold):
    """From-scratch average linkage: the incremental update must match it."""
    sims = vectors @ vectors.T
    clusters = [[i] for i in range(len(vectors))]
    while len(clusters) > 1:
        best, best_val = None, -np.inf
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                value = float(np.mean(sims[np.ix_(clusters[i], clusters[j])]))
                if value > best_val:
                    best_val, best = value, (i, j)
        if best_val < threshold:
            break
        i, j = best
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
    return clusters


def _canonical(clusters):
    return sorted(tuple(sorted(c)) for c in clusters)


def test_average_linkage_matches_a_from_scratch_recompute():
    """The incremental cluster update must not drift from the plain definition."""
    rng = np.random.RandomState(31)
    for _ in range(40):
        n = rng.randint(2, 24)
        k = rng.randint(1, 4)
        centers = rng.randn(k, DIM)
        vectors = np.stack([centers[rng.randint(k)] + 0.4 * rng.randn(DIM) for _ in range(n)])
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        threshold = rng.uniform(0.1, 0.9)
        assert _canonical(average_linkage(vectors, threshold)) == _canonical(
            _recompute_average_linkage(vectors, threshold)
        )


def test_average_linkage_handles_a_large_reference_set():
    """Refs discovery runs this on every solo reference photo, per model.

    Recomputing every cluster pair from scratch took ~40s at 400 anchors, which
    would stall discovery; the incremental update stays far below that.
    """
    import time

    rng = np.random.RandomState(41)
    vectors = np.stack(_subject_vectors(0, 200, rng, noise=0.1) + _subject_vectors(1, 200, rng, noise=0.1))
    started = time.time()
    clusters = average_linkage(vectors, threshold=0.5)
    elapsed = time.time() - started
    assert sorted(len(c) for c in clusters) == [200, 200]
    assert elapsed < 10.0


def test_clean_two_subject_proposal():
    faces = _two_subject_faces(seed=10)
    doc = propose_subjects(faces, ['m1'])
    assert doc['counts']['anchors'] == 12
    assert len(doc['subjects']) == 2
    ids = {s['id'] for s in doc['subjects']}
    assert len(ids) == 2
    # anchors keep their cluster membership
    a_doc = _by_key(doc, 'a0.jpg', 0)
    b_doc = _by_key(doc, 'b0.jpg', 0)
    assert a_doc['status'] == 'anchor' and b_doc['status'] == 'anchor'
    assert a_doc['subject'] != b_doc['subject']
    # A+B image faces proposed to different subjects, matching the anchors
    assert _by_key(doc, 'ab.jpg', 0)['subject'] == a_doc['subject']
    assert _by_key(doc, 'ab.jpg', 1)['subject'] == b_doc['subject']
    assert _by_key(doc, 'ab.jpg', 0)['status'] == 'proposed'
    # stranger face rejected to review
    stranger = _by_key(doc, 'as.jpg', 1)
    assert stranger['status'] == 'review'
    assert REASON_LOW_CONFIDENCE in stranger['reasons']
    assert _by_key(doc, 'as.jpg', 0)['subject'] == a_doc['subject']


def test_collision_rule_sends_both_faces_to_review():
    """Two faces of one image proposed as the same subject -> both review."""
    rng = np.random.RandomState(20)
    faces = []
    for i, v in enumerate(_subject_vectors(0, 6, rng)):
        faces.append(_face(f'a{i}.jpg', 0, {'m1': v}))
    for i, v in enumerate(_subject_vectors(1, 6, rng)):
        faces.append(_face(f'b{i}.jpg', 0, {'m1': v}))
    # both faces of one image look like subject A (the lookalike case)
    faces.append(_face('lookalike.jpg', 0, {'m1': _vec(0, 0.05, rng)}, status='needs_review'))
    faces.append(_face('lookalike.jpg', 1, {'m1': _vec(0, 0.05, rng)}, status='needs_review'))
    doc = propose_subjects(faces, ['m1'])
    for fi in (0, 1):
        d = _by_key(doc, 'lookalike.jpg', fi)
        assert d['status'] == 'review'
        assert REASON_COLLISION in d['reasons']
        assert d['subject'] is None
    assert any('collision' in n for n in doc['notes'])


def test_model_disagreement_goes_to_review():
    """A face proposed to different subjects by two models -> review."""
    rng = np.random.RandomState(30)
    faces = []
    avecs = _subject_vectors(0, 6, rng)
    bvecs = _subject_vectors(1, 6, rng)
    for i, v in enumerate(avecs):
        faces.append(_face(f'a{i}.jpg', 0, {'m1': v, 'm2': v}))
    for i, v in enumerate(bvecs):
        faces.append(_face(f'b{i}.jpg', 0, {'m1': v, 'm2': v}))
    # m1 sees an A-like face; m2 sees a B-like face for the same image face
    faces.append(_face('ab.jpg', 0, {'m1': _vec(0, 0.05, rng), 'm2': _vec(1, 0.05, rng)}, status='needs_review'))
    faces.append(_face('ab.jpg', 1, {'m1': _vec(1, 0.05, rng), 'm2': _vec(1, 0.05, rng)}, status='needs_review'))
    doc = propose_subjects(faces, ['m1', 'm2'])
    contested = _by_key(doc, 'ab.jpg', 0)
    assert contested['status'] == 'review'
    assert REASON_MODEL_DISAGREEMENT in contested['reasons']
    # the agreeing face still resolves
    agreed = _by_key(doc, 'ab.jpg', 1)
    assert agreed['status'] == 'proposed'


def test_confirmed_override_wins_over_proposal():
    faces = _two_subject_faces(seed=40)
    a_subject = None
    doc0 = propose_subjects(faces, ['m1'])
    a_subject = _by_key(doc0, 'a0.jpg', 0)['subject']
    b_subject = _by_key(doc0, 'b0.jpg', 0)['subject']
    # user confirms ab.jpg face 0 as subject B (contradicting the proposal)
    for f in faces:
        if f['key'] == 'ab.jpg' and f['face_index'] == 0:
            f['confirmed_subject'] = b_subject
    doc = propose_subjects(faces, ['m1'], previous=doc0)
    overridden = _by_key(doc, 'ab.jpg', 0)
    assert overridden['status'] == 'confirmed'
    assert overridden['subject'] == b_subject
    # untouched faces keep their proposed subjects with stable ids
    assert _by_key(doc, 'a0.jpg', 0)['subject'] == a_subject
    assert _by_key(doc, 'ab.jpg', 1)['subject'] == b_subject


def test_subject_ids_stable_across_reruns():
    faces = _two_subject_faces(seed=50)
    doc1 = propose_subjects(faces, ['m1'])
    ids1 = {f['key']: f['subject'] for f in doc1['faces'] if f['subject'] is not None}
    # re-run with one extra anchor image added
    rng = np.random.RandomState(51)
    faces.append(_face('a6.jpg', 0, {'m1': _vec(0, 0.05, rng)}))
    doc2 = propose_subjects(faces, ['m1'], previous=doc1)
    ids2 = {f['key']: f['subject'] for f in doc2['faces'] if f['subject'] is not None}
    for key, sid in ids1.items():
        assert ids2.get(key) == sid, f'subject id changed for {key}'
    assert _by_key(doc2, 'a6.jpg', 0)['subject'] == ids1['a0.jpg']


def test_no_anchors_everything_needs_review():
    rng = np.random.RandomState(60)
    faces = [
        _face('multi.jpg', 0, {'m1': _vec(0, 0.05, rng)}, status='needs_review'),
        _face('multi.jpg', 1, {'m1': _vec(1, 0.05, rng)}, status='needs_review'),
    ]
    doc = propose_subjects(faces, ['m1'])
    assert doc['subjects'] == []
    assert doc['counts']['review'] == 2
    for f in doc['faces']:
        assert REASON_NO_ANCHORS in f['reasons']


def test_excluded_faces_stay_out_of_the_proposal():
    faces = _two_subject_faces(seed=70)
    for f in faces:
        if f['key'] == 'b0.jpg':
            f['excluded'] = True
    doc = propose_subjects(faces, ['m1'])
    keys = {f['key'] for f in doc['faces']}
    assert 'b0.jpg' not in keys
    # the remaining B anchors still form a subject
    assert len(doc['subjects']) == 2


def test_single_subject_dataset_proposes_one_subject():
    rng = np.random.RandomState(80)
    faces = [_face(f'a{i}.jpg', 0, {'m1': v}) for i, v in enumerate(_subject_vectors(0, 8, rng))]
    doc = propose_subjects(faces, ['m1'])
    assert len(doc['subjects']) == 1
    assert doc['counts']['anchors'] == 8


def test_proposal_document_is_json_serializable():
    import json

    faces = _two_subject_faces(seed=90)
    doc = propose_subjects(faces, ['m1', 'm2'] if False else ['m1'])
    json.dumps(doc)
    assert doc['version'] == 1
    assert set(doc['thresholds']) == {'m1'}
