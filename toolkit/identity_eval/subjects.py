"""Auto subject proposal for multi-subject reference sets (fork-only).

Best-effort partition of reference faces into subjects, computed from the
embeddings discovery already cached. Single-face images anchor the
clustering; every other face is assigned to its best-matching subject.
Nothing here is confirmed state: the panel shows the proposal and the user
confirms or corrects it (``selection.json`` ``face_subjects`` overrides win
over any proposal).

Method (per model; models are never averaged or merged):

- anchors: included single-face reference images without a confirmed override
- threshold: Otsu split of the pairwise anchor cosines (deterministic)
- clustering: average-linkage agglomerative, stopped at the threshold.
  Single-linkage connected components were tried first and chain through a
  single bridge pair (Phase 0 spike, docs/identity_eval_multi_subject_plan.md)
- assignment: mean cosine to each subject's anchor vectors; below the
  model's own threshold the model abstains
- cross-model: clusters are matched into groups by anchor overlap; a face is
  only proposed when every active model agrees on the group, otherwise review
- collision: two faces of one image resolving to the same subject both go to
  review, regardless of confidence (the Phase 0 spike's only collision was a
  confirmed lookalike false-accept, with zero false positives elsewhere)

Subject ids stay stable across re-runs: fresh groups inherit ids from the
previous proposal by anchor-key overlap, so ``face_subjects`` overrides and
subject names keep pointing at the same person when new images are added.
"""

import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .scoring import round3

PROPOSAL_VERSION = 1
MIN_CLUSTER_SIZE = 2

REASON_LOW_CONFIDENCE = 'low_confidence'
REASON_MODEL_DISAGREEMENT = 'model_disagreement'
REASON_COLLISION = 'collision'
REASON_NO_ANCHORS = 'no_anchors'


def otsu_threshold(values, bins: int = 64) -> float:
    """Deterministic two-class split of pairwise cosines.

    Maximizes between-class variance over a histogram of the values; the
    same-person mode (high cosines) separates from the cross-person mode.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return 0.0
    low, high = float(values.min()), float(values.max())
    if low == high:
        return low
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-9)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(np.cumsum(hist[::-1]), 1e-9))[::-1]
    variance = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(centers[int(np.argmax(variance))])


def average_linkage(vectors: np.ndarray, threshold: float) -> List[List[int]]:
    """Agglomerative clustering with average linkage, stopped at ``threshold``.

    Returns clusters as lists of row indices. Average linkage needs the whole
    cross-cluster cosine mass to be high before merging, so one bridge pair
    cannot chain two subjects together.

    The cross-cluster similarity matrix is maintained incrementally (average
    linkage has a closed-form size-weighted update), so a merge costs O(k)
    instead of re-averaging every pair: a few hundred anchors stay well under
    a second, where recomputing from scratch was cubic.
    """
    n = len(vectors)
    if n == 0:
        return []
    affinity = np.array(vectors @ vectors.T, dtype=np.float64)
    sizes = np.ones(n, dtype=np.float64)
    members: List[List[int]] = [[i] for i in range(n)]
    live = list(range(n))
    while len(live) > 1:
        block = affinity[np.ix_(live, live)]
        np.fill_diagonal(block, -np.inf)
        flat = int(np.argmax(block))
        keep_row, drop_col = divmod(flat, block.shape[1])
        if block[keep_row, drop_col] < threshold:
            break
        keep, drop = live[keep_row], live[drop_col]
        total = sizes[keep] + sizes[drop]
        merged = (sizes[keep] * affinity[keep, :] + sizes[drop] * affinity[drop, :]) / total
        affinity[keep, :] = merged
        affinity[:, keep] = merged
        affinity[keep, keep] = -np.inf
        sizes[keep] = total
        members[keep] = members[keep] + members[drop]
        affinity[drop, :] = -np.inf
        affinity[:, drop] = -np.inf
        live.pop(live.index(drop))
    return [members[i] for i in live]


def _match_groups(clusters_by_model: Dict[str, List[set]], models: List[str]) -> List[dict]:
    """Match per-model clusters into cross-model groups by anchor overlap.

    Every model clusters the same anchor faces, so membership overlap
    identifies the same person across models. Greedy best-overlap matching;
    a cluster that matches no group of the other models starts a partial
    group (its faces will land in review with ``model_disagreement``).
    """
    groups: List[dict] = []
    for model in models:
        for ci, cluster in enumerate(clusters_by_model.get(model, [])):
            best_group, best_overlap = None, 0
            for group in groups:
                if model in group['models']:
                    continue
                overlap = len(cluster & group['anchors'])
                if overlap > best_overlap:
                    best_overlap, best_group = overlap, group
            if best_group is not None:
                best_group['models'][model] = ci
                best_group['anchors'] |= cluster
            else:
                groups.append({'models': {model: ci}, 'anchors': set(cluster)})
    return groups


def _stable_subject_ids(groups: List[dict], anchor_keys: List[str], previous: Optional[dict]) -> List[int]:
    """Map fresh groups to subject ids, inheriting from the previous proposal.

    Groups are processed in deterministic order (by smallest anchor key);
    each inherits the id of the previous subject with the largest anchor-key
    overlap, or receives a fresh id when nothing overlaps.
    """
    previous_subjects = {s['id']: set(s.get('anchor_keys') or []) for s in (previous or {}).get('subjects', [])}
    used = set(previous_subjects)
    order = sorted(range(len(groups)), key=lambda g: min(anchor_keys[i] for i in groups[g]['anchors']))
    ids: List[Optional[int]] = [None] * len(groups)
    next_id = max(used) + 1 if used else 0
    for g in order:
        keys = {anchor_keys[i] for i in groups[g]['anchors']}
        best_id, best_overlap = None, 0
        for pid, pkeys in previous_subjects.items():
            if pid in ids:
                continue
            overlap = len(keys & pkeys)
            if overlap > best_overlap:
                best_overlap, best_id = overlap, pid
        if best_id is not None:
            ids[g] = best_id
        else:
            while next_id in used:
                next_id += 1
            ids[g] = next_id
            used.add(next_id)
            next_id += 1
    return [int(i) for i in ids]


def resolve_subject_votes(votes: Dict[str, dict]) -> Tuple[Optional[int], str, Optional[float]]:
    """Resolve per-model subject votes into one assignment.

    ``votes`` maps model name to ``{'subject': int|None, 'score', 'margin'}``.
    Every active model must vote for the same subject; any abstention or
    disagreement resolves to review. Returns ``(subject_id|None, status,
    margin)`` where status is 'assigned' or 'review' and margin is the
    smallest per-model margin (the weakest evidence).
    """
    if not votes:
        return None, 'review', None
    subjects = [v.get('subject') for v in votes.values()]
    if any(s is None for s in subjects) or len(set(subjects)) != 1:
        return None, 'review', None
    margins = [v.get('margin') for v in votes.values() if v.get('margin') is not None]
    return subjects[0], 'assigned', (min(margins) if margins else None)


def _subject_frame_scores(frame_scores: Optional[dict], subject_id: int) -> dict:
    """One video frame's v5 scores cut down to one subject (legacy shape)."""
    return {
        model: {
            source: (per_source.get(str(subject_id)) or {'mean': None, 'max': None})
            for source, per_source in per_model.items()
        }
        for model, per_model in (frame_scores or {}).items()
    }


def subject_view(results: dict, subject_id: int, picks: Optional[dict] = None) -> dict:
    """v4-shaped view of subjects-mode (v5) results for one subject.

    Post-processing (checkpoint report, drift, leakage) was built for the
    single-subject v4 shape; rather than threading a subject dimension
    through all of it, this transforms a v5 document into the equivalent
    v4 document for one subject, so every consumer works unchanged:

    - every face's ``scores`` become legacy-shaped, taken against this
      subject's refsets (a different subject's face therefore carries its
      cross-subject scores -- the confusion signal leakage already checks)
    - a sample with exactly one face assigned to this subject resolves to
      ``evaluated`` with that face's scores as ``primary`` (the assignment
      acts as the default pick; markers ``picked_subject`` /
      ``subject_face_index`` are set so leakage treats the other faces as
      non-subject faces)
    - a user pick scoped to this subject (or unscoped on a face assigned to
      it) wins over the auto-assignment: the sample is left for
      ``resolve_picks(..., subject_id=...)`` to resolve
    - samples with no face of this subject and no pick drop out of the view;
      failed/no-face samples pass through (they are subject-agnostic)
    - video samples keep what the runner derived from the whole clip
      (``primary`` = median over the frames assigned to this subject,
      ``frame_spread``, and the frame-consistency status); a video belongs to
      the view only when the clip's majority subject is this subject (or the
      user picked it), and its per-frame scores are cut down to this subject
    - ``refsets`` shrink to this subject's legacy-shaped entry

    Absent marks are not applied here; ``resolve_picks`` handles them with
    subject scope (unscoped absent marks apply to every subject view).
    """
    pick_map = picks if isinstance(picks, dict) else {}
    view_samples = []
    for sample in results.get('samples') or []:
        faces = sample.get('faces') or []
        if not faces:
            view_samples.append(sample)
            continue
        pick = pick_map.get(sample.get('filename') or '')
        has_user_pick = False
        if isinstance(pick, dict) and not pick.get('subject_absent'):
            index = pick.get('face_index')
            scope = pick.get('subject')
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(faces):
                face = faces[index]
                if scope == subject_id or (scope is None and face.get('subject') == subject_id):
                    has_user_pick = True
        view_faces = []
        for face in faces:
            view_face = dict(face)
            view_face['scores'] = {
                model: {
                    source: (per_source.get(str(subject_id)) or {'mean': None, 'max': None})
                    for source, per_source in per_model.items()
                }
                for model, per_model in (face.get('scores') or {}).items()
            }
            view_faces.append(view_face)
        # 'collision' (two faces of one sample claimed the subject) stays
        # assigned on purpose: the sample must remain visible for review
        assigned = [
            i for i, face in enumerate(faces)
            if face.get('subject') == subject_id and face.get('subject_status') in ('assigned', 'collision')
        ]
        out = dict(sample)
        out['faces'] = view_faces
        if sample.get('media') == 'video':
            # the runner already resolved the clip (majority subject, median
            # primary, frame spread); only the per-frame scores are per
            # subject here
            if sample.get('subject') != subject_id and not has_user_pick:
                continue
            video = sample.get('video')
            if isinstance(video, dict):
                view_video = dict(video)
                view_video['frames'] = [
                    {**frame, 'scores': _subject_frame_scores(frame.get('scores'), subject_id)}
                    for frame in (video.get('frames') or [])
                ]
                view_video['frame0'] = _subject_frame_scores(video.get('frame0'), subject_id)
                out['video'] = view_video
            if not has_user_pick and len(faces) > 1 and len(assigned) == 1:
                # multi-face representative frame: mark the subject face so
                # leakage treats the others as non-subject faces
                out['picked_subject'] = True
                out['subject_face_index'] = assigned[0]
            view_samples.append(out)
            continue
        if has_user_pick:
            # leave the status for resolve_picks(subject_id=...) to apply
            view_samples.append(out)
            continue
        if len(assigned) == 1:
            out['status'] = 'evaluated'
            out['primary'] = view_faces[assigned[0]]['scores']
            if len(faces) > 1:
                # multi-face sample resolved by assignment: mark it like a
                # pick so leakage treats the other faces as non-subject
                # faces; single-face samples keep legacy auto-subject
                # semantics (no pick markers)
                out['picked_subject'] = True
                out['subject_face_index'] = assigned[0]
            view_samples.append(out)
            continue
        if len(assigned) >= 2:
            out['status'] = 'ambiguous'
            out['primary'] = None
            view_samples.append(out)
            continue
        # no face of this subject and no pick: not part of this view
    view = {key: value for key, value in results.items() if key != 'samples'}
    view['version'] = 4
    view['subjects_mode'] = False
    view['subject_view'] = subject_id
    view['samples'] = view_samples
    refsets = {}
    for source, entry in (results.get('refsets') or {}).items():
        if not isinstance(entry, dict) or not isinstance(entry.get('subjects'), list):
            refsets[source] = None
            continue
        match = next((s for s in entry['subjects'] if s.get('id') == subject_id), None)
        refsets[source] = (
            {'n': match['n'], 'hash': match['hash'], 'skipped': match.get('skipped'), 'loo': match.get('loo')}
            if match
            else None
        )
    view['refsets'] = refsets
    return view


def propose_subjects(
    faces: List[dict],
    models: List[str],
    previous: Optional[dict] = None,
    subject_meta: Optional[dict] = None,
    job: Optional[str] = None,
) -> dict:
    """Compute the subject proposal over reference faces.

    ``faces`` entries carry ``key`` (canonical selection key), ``image_key``,
    ``source``, ``face_index``, ``status`` ('ok' single-face / 'needs_review'
    multi-face), ``excluded``, ``confirmed_subject`` (override or None) and
    ``vectors`` ({model: L2-normalized embedding}). Returns a JSON-serializable
    proposal document; see module docstring for the method.
    """
    notes: List[str] = []
    now = datetime.datetime.now().isoformat(timespec='seconds')
    meta_subjects = {s['id']: s for s in (subject_meta or {}).get('subjects', []) if isinstance(s, dict) and 'id' in s}

    scoped = [
        f for f in faces
        if not f.get('excluded') and all(f.get('vectors', {}).get(m) is not None for m in models)
    ]
    confirmed = [f for f in scoped if f.get('confirmed_subject') is not None]
    pool = [f for f in scoped if f.get('confirmed_subject') is None]
    anchors = sorted(
        (f for f in pool if f.get('status') == 'ok'),
        key=lambda f: (f['key'], f['face_index']),
    )

    face_docs: Dict[tuple, dict] = {}

    def face_doc(f: dict) -> dict:
        k = (f['key'], f['face_index'])
        if k not in face_docs:
            face_docs[k] = {
                'key': f['key'],
                'source': f.get('source'),
                'face_index': f['face_index'],
                'status': 'review',
                'subject': None,
                'reasons': [],
                'per_model': {},
            }
        return face_docs[k]

    for f in confirmed:
        doc = face_doc(f)
        doc['status'] = 'confirmed'
        doc['subject'] = int(f['confirmed_subject'])

    thresholds: Dict[str, float] = {}
    subjects: List[dict] = []
    group_of_anchor: Dict[int, int] = {}  # anchor index -> group index
    anchor_group_subject: Dict[int, Optional[int]] = {}

    if not anchors:
        notes.append('no single-face anchor images; every face needs review')
        for f in pool:
            doc = face_doc(f)
            doc['reasons'] = [REASON_NO_ANCHORS]
    else:
        anchor_keys = [f['key'] for f in anchors]
        index_of = {(f['key'], f['face_index']): i for i, f in enumerate(anchors)}
        clusters_by_model: Dict[str, List[set]] = {}
        cluster_vectors: Dict[str, List[np.ndarray]] = {}
        anchor_cluster: Dict[str, Dict[int, Optional[int]]] = {}
        for model in models:
            X = np.stack([f['vectors'][model] for f in anchors])
            pairwise = X @ X.T
            upper = pairwise[np.triu_indices(len(X), k=1)]
            threshold = otsu_threshold(upper)
            thresholds[model] = threshold
            clusters = average_linkage(X, threshold)
            multi = [set(c) for c in clusters if len(c) >= MIN_CLUSTER_SIZE]
            clusters_by_model[model] = multi
            cluster_vectors[model] = [X[sorted(c)] for c in multi]
            membership = {}
            for ci, c in enumerate(multi):
                for ai in c:
                    membership[ai] = ci
            anchor_cluster[model] = membership

        groups = _match_groups(clusters_by_model, models)
        # deterministic group order for id assignment
        groups.sort(key=lambda g: min(anchor_keys[i] for i in g['anchors']))
        subject_ids = _stable_subject_ids(groups, anchor_keys, previous)
        for gi, group in enumerate(groups):
            sid = subject_ids[gi]
            partial = any(m not in group['models'] for m in models)
            if partial:
                notes.append(f'subject {sid} was found by only some models; its faces need review')
            name = None
            if sid in meta_subjects:
                name = meta_subjects[sid].get('name')
            if name is None and previous:
                for s in previous.get('subjects', []):
                    if s.get('id') == sid:
                        name = s.get('name')
                        break
            subjects.append({
                'id': sid,
                'name': name,
                'anchor_count': len(group['anchors']),
                'anchor_keys': sorted(anchor_keys[i] for i in group['anchors']),
                'partial': partial,
            })
            for ai in group['anchors']:
                group_of_anchor[ai] = gi
                anchor_group_subject[ai] = sid

        # per-model cluster -> group index (for assignment resolution)
        cluster_group: Dict[str, Dict[int, int]] = {
            model: {ci: gi for gi, group in enumerate(groups) for m, ci in group['models'].items() if m == model}
            for model in models
        }

        # ---- resolve every pooled face
        for f in pool:
            doc = face_doc(f)
            key_index = (f['key'], f['face_index'])
            is_anchor = key_index in index_of
            ai = index_of.get(key_index)
            per_model = {}
            proposed_groups = []
            reasons = []
            for model in models:
                vec = f['vectors'][model]
                if is_anchor:
                    ci = anchor_cluster[model].get(ai)
                    if ci is None:
                        per_model[model] = {'subject': None, 'score': None, 'margin': None}
                        reasons.append(REASON_LOW_CONFIDENCE)
                        proposed_groups.append(None)
                        continue
                    gi = cluster_group[model].get(ci)
                    score = float(np.mean(cluster_vectors[model][ci] @ vec))
                    per_model[model] = {
                        'subject': subject_ids[gi] if gi is not None else None,
                        'score': round3(score),
                        'margin': None,
                    }
                    proposed_groups.append(gi)
                    continue
                # non-anchor: mean cosine to each multi-member cluster
                best_ci, best_score, second_score = None, -np.inf, -np.inf
                for ci, cvecs in enumerate(cluster_vectors[model]):
                    score = float(np.mean(cvecs @ vec))
                    if score > best_score:
                        best_score, second_score, best_ci = score, best_score, ci
                    elif score > second_score:
                        second_score = score
                if best_ci is None or best_score < thresholds[model]:
                    per_model[model] = {'subject': None, 'score': round3(best_score) if best_ci is not None else None, 'margin': None}
                    reasons.append(REASON_LOW_CONFIDENCE)
                    proposed_groups.append(None)
                    continue
                gi = cluster_group[model].get(best_ci)
                margin = best_score - second_score if second_score > -np.inf else None
                per_model[model] = {
                    'subject': subject_ids[gi] if gi is not None else None,
                    'score': round3(best_score),
                    'margin': round3(margin) if margin is not None else None,
                }
                proposed_groups.append(gi)
            doc['per_model'] = per_model

            if any(g is None for g in proposed_groups):
                doc['status'] = 'review'
                doc['reasons'] = sorted(set(reasons)) or [REASON_LOW_CONFIDENCE]
                continue
            if len(set(proposed_groups)) != 1:
                doc['status'] = 'review'
                doc['reasons'] = [REASON_MODEL_DISAGREEMENT]
                continue
            gi = proposed_groups[0]
            partial = any(m not in groups[gi]['models'] for m in models)
            if partial:
                doc['status'] = 'review'
                doc['reasons'] = [REASON_MODEL_DISAGREEMENT]
                continue
            doc['status'] = 'anchor' if is_anchor else 'proposed'
            doc['subject'] = subject_ids[gi]

        # ---- collision rule: two faces of one image, same subject -> review
        by_image: Dict[str, List[tuple]] = {}
        for (key, face_index), doc in face_docs.items():
            if doc['status'] in ('anchor', 'proposed') and doc['subject'] is not None:
                by_image.setdefault(key, []).append((face_index, doc))
        for key, entries in by_image.items():
            seen = {}
            for face_index, doc in entries:
                seen.setdefault(doc['subject'], []).append((face_index, doc))
            for subject, colliding in seen.items():
                if len(colliding) > 1:
                    for face_index, doc in colliding:
                        doc['status'] = 'review'
                        doc['subject'] = None
                        doc['reasons'] = sorted(set(doc['reasons']) | {REASON_COLLISION})
                    notes.append(f'collision on {key}: two faces proposed as subject {subject}; both need review')

    # carry confirmed subjects that no fresh group inherited (overrides still point at them)
    present_ids = {s['id'] for s in subjects}
    for f in confirmed:
        sid = int(f['confirmed_subject'])
        if sid not in present_ids:
            present_ids.add(sid)
            name = meta_subjects.get(sid, {}).get('name')
            subjects.append({'id': sid, 'name': name, 'anchor_count': 0, 'anchor_keys': [], 'partial': True})
            notes.append(f'subject {sid} has confirmed faces but no fresh cluster; kept from confirmations')

    subjects.sort(key=lambda s: s['id'])
    counts = {
        'anchors': sum(1 for d in face_docs.values() if d['status'] == 'anchor'),
        'proposed': sum(1 for d in face_docs.values() if d['status'] == 'proposed'),
        'review': sum(1 for d in face_docs.values() if d['status'] == 'review'),
        'confirmed': sum(1 for d in face_docs.values() if d['status'] == 'confirmed'),
    }
    return {
        'version': PROPOSAL_VERSION,
        'job': job,
        'generated_at': now,
        'models': list(models),
        'thresholds': {m: round3(t) for m, t in thresholds.items()},
        'subjects': subjects,
        'faces': sorted(face_docs.values(), key=lambda d: (d['key'], d['face_index'])),
        'counts': counts,
        'notes': notes,
    }
