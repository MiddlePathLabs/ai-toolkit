"""Orchestration for identity evaluation: reference discovery and sample scoring.

One runner instance serves one CLI invocation (either ``refs`` or ``run``);
models load lazily inside :meth:`discover_refs` / :meth:`run` so nothing is
resident during normal sample viewing. Results are written incrementally
and atomically, so killing the worker mid-run leaves a valid partial
``results.json``.

Storage layout (all under ``output/<job>/identity_eval/``)::

    refs.json          discovery output (per-image face status)
    selection.json     user exclusions + face picks (edited via the API)
    external_refs/     user-added reference images, sha256-named
    emb_cache/         per-image detection + embedding cache
    results.json       per-sample scores (partial-valid)
    progress.json      live progress for the status route
"""

import datetime
import hashlib
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import refs as refs_mod
from . import subjects as subjects_mod
from .arcface import ArcFaceEmbedder
from .cache import EmbeddingCache
from .detector import DetectedFace, FaceDetector
from .device import ensure_cuda_dlls, resolve_device
from .models import find_arcface, find_sface, sha256_file
from . import video as video_mod
from .scoring import loo_band, median_scores, parse_sample_filename, round3, score_face, spread_scores
from .sface import SFaceEmbedder

# v2: sample faces gained per-face ``kps`` (5-point landmarks) so the
# Phase 2d pose signal can run in post-processing. Nothing validates this
# on read; older documents simply lack the field and the pose signal skips.
# v3: sample faces gained ``closest_ref`` (per model per source: which
# reference face is the single nearest, and its cosine) for the Phase 2e
# inspection view; older documents lack it and the UI hides the crop.
# v4: video samples (``media: 'video'``) carry a ``video`` block (per-frame
# scores, counts, representative frame, frame0, frame_spread) and a
# ``still_path`` JPEG of the representative frame; image records unchanged.
# v5: multi-subject mode (selection.json subjects.confirmed) -- refsets are
# per subject, face ``scores`` nest a subject level
# ({model: {source: {subject_id: {mean, max}}}}) and faces carry ``subject``
# assignment fields. Single-subject runs keep writing v4 unchanged.
RESULTS_VERSION = 4
RESULTS_VERSION_SUBJECTS = 5


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec='seconds')


def _atomic_json(path: str, payload) -> None:
    tmp = path + '.tmp'
    import json

    with open(tmp, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)


def _read_json(path: str):
    import json

    try:
        with open(path, 'r', encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def try_load(loader, what: str, device: str, on_warning: Callable[[str], None]):
    """Load a model on ``device``; a CUDA failure falls back to CPU.

    Returns ``(model, error)`` -- exactly one is None. Fallbacks are
    reported through ``on_warning`` so they land in the result's device
    warnings.
    """
    try:
        return loader(device), None
    except Exception as e:  # noqa: BLE001 -- CUDA init/OOM degrade to CPU
        if device == 'cpu':
            return None, f'{what} load failed: {e}'
        on_warning(f'{what} CUDA load failed ({e}); retrying on CPU')
        try:
            return loader('cpu'), None
        except Exception as e2:  # noqa: BLE001
            return None, f'{what} load failed on CPU too: {e2}'


class IdentityEvalRunner:
    def __init__(
        self,
        job_name: str,
        output_root: str,
        models_dir: Optional[str] = None,
        device_mode: str = 'auto',
        db_path: Optional[str] = None,
        insightface_root: Optional[str] = None,
        emit: Optional[Callable[[dict], None]] = None,
        video_frames: int = video_mod.DEFAULT_FRAME_COUNT,
    ):
        self.job_name = job_name
        self.video_frames = max(1, int(video_frames))
        self.output_root = output_root
        self.models_dir = models_dir or os.path.join(os.getcwd(), 'models', 'face')
        self.device_mode = device_mode
        self.db_path = db_path
        self.insightface_root = insightface_root
        self.emit = emit or (lambda payload: None)

        self.job_dir = os.path.join(output_root, job_name)
        self.identity_dir = os.path.join(self.job_dir, 'identity_eval')
        self.external_dir = os.path.join(self.identity_dir, 'external_refs')
        self.cache_dir = os.path.join(self.identity_dir, 'emb_cache')
        self.refs_path = os.path.join(self.identity_dir, 'refs.json')
        self.subjects_path = os.path.join(self.identity_dir, 'subjects.json')
        self.results_path = os.path.join(self.identity_dir, 'results.json')
        self.progress_path = os.path.join(self.identity_dir, 'progress.json')
        os.makedirs(self.external_dir, exist_ok=True)
        self.cache = EmbeddingCache(self.cache_dir)

        # populated by _load_models
        self.device: Optional[str] = None
        self.gpu_id: int = 0
        self.device_warnings: List[str] = []
        self.detector: Optional[FaceDetector] = None
        self.arcface: Optional[ArcFaceEmbedder] = None
        self.sface: Optional[SFaceEmbedder] = None
        self.model_notes: List[str] = []

    # ------------------------------------------------------------------ models

    def _load_models(self) -> None:
        """Resolve the device, then load detector + active embedders.

        Any CUDA load failure falls back to CPU for that component with a
        recorded warning (never crashes the whole run).
        """
        if self.detector is not None:
            return
        device, warnings, gpu_id = resolve_device(self.device_mode, self.db_path, self.job_name)
        self.device_warnings = list(warnings)
        self.device = device
        self.gpu_id = gpu_id
        if device != 'cpu':
            # cuDNN lives in torch/lib (the worker never imports torch); ORT
            # sessions create fine without it and then die on the first Conv
            self.model_notes.extend(ensure_cuda_dlls())

        def make_detector(dev):
            return FaceDetector(
                device=dev,
                insightface_root=self.insightface_root,
                models_dir=self.models_dir,
                gpu_id=self.gpu_id,
            )

        detector, error = try_load(make_detector, 'face detector', device, self.device_warnings.append)
        if detector is None:
            raise RuntimeError(error or 'no face detector available')
        self.detector = detector
        if detector.backend == 'yunet':
            self.model_notes.append('detection via YuNet (buffalo_l absent)')

        arcface_status = find_arcface(self.insightface_root)
        if arcface_status.available:
            embedder, error = try_load(
                lambda dev: ArcFaceEmbedder(device=dev, insightface_root=self.insightface_root, gpu_id=self.gpu_id),
                'ArcFace',
                device,
                self.device_warnings.append,
            )
            if embedder is not None:
                self.arcface = embedder
            else:
                self.device_warnings.append(error)
        sface_status = find_sface(self.models_dir)
        if sface_status.available:
            embedder, error = try_load(
                lambda dev: SFaceEmbedder(self.models_dir, device=dev, gpu_id=self.gpu_id),
                'SFace',
                device,
                self.device_warnings.append,
            )
            if embedder is not None:
                self.sface = embedder
                self.device_warnings.extend(embedder.status.notes)
            else:
                self.device_warnings.append(error)
        if self.arcface is None and self.sface is None:
            raise RuntimeError(
                'no recognition model available: ArcFace needs ~/.insightface/models/buffalo_l, '
                f'SFace needs {os.path.join(self.models_dir, "face_recognition_sface_2021dec.onnx")} '
                '(see docs/identity_eval.md)'
            )

    def _embedders(self) -> dict:
        out = {}
        if self.arcface is not None:
            out['arcface'] = self.arcface
        if self.sface is not None:
            out['sface'] = self.sface
        return out

    def _refs_missing_models(self, refs_doc: dict) -> bool:
        """True when any reference face lacks an embedding for a currently
        active model (discovery predates installing that model)."""
        signatures = [embedder.model_sig for embedder in self._embedders().values()]
        for source in ('training', 'external'):
            for record in refs_doc.get(source, {}).get('images', []):
                for face in record.get('faces', []):
                    embeddings = face.get('embeddings') or {}
                    if any(sig not in embeddings for sig in signatures):
                        return True
        return False

    def _models_report(self) -> dict:
        arcface_status = find_arcface(self.insightface_root)
        sface_status = find_sface(self.models_dir)
        return {
            'arcface': {**arcface_status.to_dict(), 'active': self.arcface is not None},
            'sface': {**sface_status.to_dict(), 'active': self.sface is not None},
            'detector': self.detector.backend if self.detector else None,
            'notes': self.model_notes,
        }

    # ------------------------------------------------------------------ images

    def _read_image(self, path: str):
        """(sha256, BGR ndarray or None) -- one file read for both."""
        import cv2

        try:
            with open(path, 'rb') as handle:
                data = handle.read()
        except OSError:
            return None, None
        image_sha = sha256_file(path)
        if not data:
            return image_sha, None
        array = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)  # BGR, passthrough to models
        return image_sha, image

    def _face_vectors(self, face_entry: dict) -> Dict[str, np.ndarray]:
        return {
            name: vec
            for name, vec in (
                (name, self.cache.get_embedding(face_entry, embedder.model_sig))
                for name, embedder in self._embedders().items()
            )
            if vec is not None
        }

    def _process_image(self, path: str) -> dict:
        """Detection + embeddings for one image, cache-first.

        Returns ``{sha, status, error, entry}`` where status is one of
        ok / no_face / multi_face / error and entry is the saved cache entry.
        """
        image_sha, image = self._read_image(path)
        if image is None:
            return {'sha': image_sha, 'status': 'error', 'error': 'unreadable image file', 'entry': None}
        return self._process_array(image_sha, image)

    def _process_array(self, image_sha: str, image) -> dict:
        """Detection + embeddings for one decoded BGR image (or video frame)."""
        entry = self.cache.load(image_sha, self.detector.det_sig)
        fresh = entry is None
        if fresh:
            detection = self.detector.detect(image)
            entry = self.cache.entry_from_detection(image_sha, self.detector.det_sig, detection)
        recomputed = False
        for face_entry in entry.get('faces', []):
            missing = [
                name
                for name, embedder in self._embedders().items()
                if self.cache.get_embedding(face_entry, embedder.model_sig) is None
            ]
            if not missing:
                continue
            recomputed = True
            face = DetectedFace(
                index=face_entry['index'],
                bbox=tuple(face_entry['bbox']),
                kps=np.asarray(face_entry['kps'], dtype=np.float32),
                det_score=face_entry['det_score'],
            )
            for name in missing:
                embedding = self._embedders()[name].embed(image, face)
                self.cache.set_embedding(face_entry, self._embedders()[name].model_sig, embedding)
        if fresh or recomputed:
            self.cache.save(entry)
        face_count = len(entry.get('faces', [])) if entry else 0
        status = 'ok' if face_count == 1 else 'no_face' if face_count == 0 else 'multi_face'
        return {'sha': image_sha, 'status': status, 'error': None, 'entry': entry}

    # ------------------------------------------------------------------ refs

    def load_job_config(self) -> Optional[dict]:
        import sqlite3

        if not self.db_path or not os.path.isfile(self.db_path):
            return None
        try:
            connection = sqlite3.connect(f'file:{self.db_path}?mode=ro', uri=True, timeout=5.0)
            try:
                row = connection.execute('SELECT job_config FROM Job WHERE name = ?', (self.job_name,)).fetchone()
            finally:
                connection.close()
        except Exception:  # noqa: BLE001
            return None
        if not row or not row[0]:
            return None
        import json

        try:
            return json.loads(row[0])
        except ValueError:
            return None

    def discover_refs(self) -> dict:
        """Detect faces in every training + external reference image."""
        self._load_models()
        started = _now()
        self._write_progress({'phase': 'refs', 'done': 0, 'total': 0, 'running': True, 'started_at': started})

        config = self.load_job_config()
        training = refs_mod.discover_training_refs(config)
        training_paths = training['images']
        external_paths = [
            os.path.join(self.external_dir, name)
            for name in sorted(os.listdir(self.external_dir))
            if name.lower().endswith(refs_mod.IMAGE_EXTENSIONS)
        ]

        selection = refs_mod.load_selection(refs_mod.selection_path(self.identity_dir))
        selection = refs_mod.prune_selection(
            selection,
            training_paths,
            [os.path.basename(p) for p in external_paths],
        )
        refs_mod.save_selection(refs_mod.selection_path(self.identity_dir), selection)

        total = len(training_paths) + len(external_paths)
        self._write_progress({'phase': 'refs', 'done': 0, 'total': total, 'running': True, 'started_at': started})
        overall = [0]

        def run_batch(paths, source):
            images = []
            for path in paths:
                result = self._process_image(path)
                record = {
                    'path': os.path.abspath(path),
                    'name': os.path.basename(path),
                    'sha': result['sha'],
                    'status': {'ok': 'ok', 'multi_face': 'needs_review', 'no_face': 'no_face', 'error': 'error'}[result['status']],
                    'error': result['error'],
                    'faces': [face for face in (result['entry'] or {}).get('faces', [])],
                }
                images.append(record)
                overall[0] += 1
                self.emit({'type': 'progress', 'phase': 'refs', 'source': source, 'done': overall[0], 'total': total})
                self._write_progress(
                    {'phase': 'refs', 'done': overall[0], 'total': total, 'running': True, 'started_at': started}
                )
            return images

        training_images = run_batch(training_paths, 'training')
        external_images = run_batch(external_paths, 'external')
        document = {
            'version': RESULTS_VERSION,
            'job': self.job_name,
            'generated_at': _now(),
            'device': {'requested': self.device_mode, 'resolved': self.device, 'gpu': self.gpu_id, 'warnings': self.device_warnings},
            'models': self._models_report(),
            'training': {'datasets': training['datasets'], 'images': training_images, 'warnings': training['warnings']},
            'external': {'images': external_images},
            'warnings': list(self.device_warnings),
        }
        _atomic_json(self.refs_path, document)
        self._write_progress({'phase': 'refs', 'done': total, 'total': total, 'running': False, 'started_at': started})
        # best-effort subject proposal: a failure here must not fail discovery
        try:
            proposal = self.compute_subject_proposal(document, selection)
            self.emit({'type': 'subjects', 'subjects': len(proposal['subjects']), 'counts': proposal['counts']})
        except Exception as e:  # noqa: BLE001 -- additive feature, discovery already succeeded
            self.emit({'type': 'warning', 'message': f'subject proposal failed: {e}'})
        self.emit({'type': 'done', 'command': 'refs', 'refs_path': self.refs_path, 'training': len(training_images), 'external': len(external_images)})
        return document

    # ------------------------------------------------------------------ subjects

    def load_subject_proposal(self) -> Optional[dict]:
        """The persisted subject proposal, or None when missing/stale."""
        doc = _read_json(self.subjects_path)
        if not isinstance(doc, dict) or doc.get('version') != subjects_mod.PROPOSAL_VERSION:
            return None
        return doc

    def _proposal_faces(self, refs_doc: dict, selection: dict) -> List[dict]:
        """Engine input: every reference face with its cached vectors."""
        faces = []
        for source in ('training', 'external'):
            entries = selection.get('external_refs' if source == 'external' else 'training_refs', {}) or {}
            for record in refs_doc.get(source, {}).get('images', []):
                status = record.get('status')
                if status not in ('ok', 'needs_review'):
                    continue
                key = record['name'] if source == 'external' else refs_mod.canonical_ref_key(record['path'])
                choice = entries.get(key) or {}
                excluded = bool(choice.get('excluded'))
                for face_entry in record.get('faces', []):
                    faces.append({
                        'key': key,
                        'image_key': key,
                        'source': source,
                        'face_index': face_entry['index'],
                        'status': status,
                        'excluded': excluded,
                        'confirmed_subject': refs_mod.face_subject_override(choice, face_entry['index']),
                        'vectors': self._face_vectors(face_entry),
                    })
        return faces

    def compute_subject_proposal(self, refs_doc: Optional[dict] = None, selection: Optional[dict] = None) -> dict:
        """Run the subject proposal engine over discovered references.

        Persists ``subjects.json`` next to ``refs.json``. Subject ids stay
        stable across re-runs via the previous proposal, so confirmed
        overrides and names keep pointing at the same person.
        """
        self._load_models()
        if refs_doc is None:
            refs_doc = _read_json(self.refs_path)
        if not refs_doc:
            raise RuntimeError('no reference discovery found; run refs discovery first')
        if selection is None:
            selection = refs_mod.load_selection(refs_mod.selection_path(self.identity_dir))
        models = list(self._embedders())
        if not models:
            raise RuntimeError('no recognition model active; cannot compute a subject proposal')
        proposal = subjects_mod.propose_subjects(
            self._proposal_faces(refs_doc, selection),
            models,
            previous=self.load_subject_proposal(),
            subject_meta=selection.get('subjects'),
            job=self.job_name,
        )
        _atomic_json(self.subjects_path, proposal)
        return proposal

    def _subject_assignment_lookup(self, proposal: dict, selection: dict) -> Dict[tuple, int]:
        """(key, face_index) -> subject id for reference faces.

        Proposal assignments (anchor/proposed/confirmed) plus selection
        ``face_subjects`` overrides applied on top, so edits made after the
        last discovery still win without a re-run.
        """
        lookup: Dict[tuple, int] = {}
        for face in proposal.get('faces', []):
            if face.get('status') in ('anchor', 'proposed', 'confirmed') and face.get('subject') is not None:
                lookup[(face['key'], face['face_index'])] = int(face['subject'])
        for section in ('training_refs', 'external_refs'):
            for key, entry in (selection.get(section) or {}).items():
                if not isinstance(entry, dict):
                    continue
                mapping = entry.get('face_subjects')
                if not isinstance(mapping, dict):
                    continue
                for face_index, subject_id in mapping.items():
                    try:
                        fi = int(face_index)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(subject_id, int) and not isinstance(subject_id, bool):
                        lookup[(key, fi)] = subject_id
        return lookup

    # ------------------------------------------------------------------ run

    def _build_refset(self, images: List[dict], selection_entries: dict, source: str) -> Optional[dict]:
        """Reference matrices per model from discovery records + selection.

        Training-ref selection keys use :func:`canonical_ref_key` -- the
        same lowercase/forward-slash form the UI writes and reads.
        """
        embedders = self._embedders()
        vectors: Dict[str, List[np.ndarray]] = {name: [] for name in embedders}
        members: List[dict] = []
        included = 0
        skipped = {'excluded': 0, 'needs_review': 0, 'no_face': 0, 'error': 0}
        hash_parts = []
        for record in images:
            key = record['name'] if source == 'external' else refs_mod.canonical_ref_key(record['path'])
            choice = selection_entries.get(key) or {}
            if choice.get('excluded'):
                skipped['excluded'] += 1
                continue
            if record['status'] == 'error' or record['status'] == 'no_face':
                skipped[record['status']] += 1
                continue
            if record['status'] == 'needs_review':
                pick = choice.get('face_index')
                if not isinstance(pick, int) or pick < 0 or pick >= len(record['faces']):
                    skipped['needs_review'] += 1
                    continue
                face_index = pick
            else:
                face_index = 0
            face_entry = record['faces'][face_index]
            face_vectors = self._face_vectors(face_entry)
            # every active model must have an embedding for this face; a
            # record missing one is skipped, not crashed on (stale refs.json
            # after installing a model is refreshed before we get here, so
            # this only catches unreadable images)
            if not face_vectors or any(name not in face_vectors for name in embedders):
                skipped['error'] += 1
                continue
            for name in embedders:
                vectors[name].append(face_vectors[name])
            included += 1
            hash_parts.append(f"{record['sha']}:{face_index}")
            # row-aligned membership: which reference image/face each matrix
            # row is (same key form as the selection lookup), so scoring can
            # name the single nearest reference (Phase 2e closest_ref)
            members.append({'key': key, 'face_index': face_index})
        if included == 0:
            return None
        refset_hash = hashlib.sha256(json.dumps(sorted(hash_parts)).encode('utf-8')).hexdigest()[:16]
        matrices = {name: np.stack(vecs) for name, vecs in vectors.items() if vecs}
        return {
            'n': included,
            'hash': refset_hash,
            'skipped': skipped,
            'matrices': matrices,
            'members': members,
            'loo': {name: round3(loo_band(matrix)) for name, matrix in matrices.items()},
        }

    def _build_subject_refsets(self, images: List[dict], selection_entries: dict, source: str, lookup: Dict[tuple, int]) -> Tuple[Dict[int, dict], dict]:
        """Per-subject reference matrices from discovery records + assignment lookup.

        Subjects-mode counterpart of :meth:`_build_refset`: each included face
        joins the subject the lookup names (proposal assignment or confirmed
        override); faces with no assignment are skipped as ``unassigned`` and
        stay visible for review instead of being silently pooled.

        Returns ``({subject_id: refset}, skipped)`` with the legacy refset
        shape plus internal ``hash_parts`` (used to merge combined refsets).
        ``skipped`` counts what the *source* left out and is not attributable
        to one subject (exclusions and undetectable images happen before any
        assignment, unassigned faces belong to none); only each subject's own
        embedding failures reach its refset's ``skipped``.
        """
        embedders = self._embedders()
        per_subject: Dict[int, dict] = {}
        skipped = {'excluded': 0, 'needs_review': 0, 'no_face': 0, 'error': 0, 'unassigned': 0}
        for record in images:
            key = record['name'] if source == 'external' else refs_mod.canonical_ref_key(record['path'])
            choice = selection_entries.get(key) or {}
            if choice.get('excluded'):
                skipped['excluded'] += 1
                continue
            if record['status'] in ('error', 'no_face'):
                skipped[record['status']] += 1
                continue
            for face_entry in record.get('faces', []):
                face_index = face_entry['index']
                subject_id = lookup.get((key, face_index))
                if subject_id is None:
                    skipped['unassigned'] += 1
                    continue
                face_vectors = self._face_vectors(face_entry)
                if not face_vectors or any(name not in face_vectors for name in embedders):
                    skipped['error'] += 1
                    continue
                bucket = per_subject.setdefault(
                    subject_id,
                    {'vectors': {name: [] for name in embedders}, 'members': [], 'hash_parts': [], 'errors': 0},
                )
                for name in embedders:
                    bucket['vectors'][name].append(face_vectors[name])
                bucket['members'].append({'key': key, 'face_index': face_index})
                bucket['hash_parts'].append(f"{record['sha']}:{face_index}")
        refsets = {
            subject_id: self._finalize_refset(
                {name: np.stack(vecs) for name, vecs in bucket['vectors'].items() if len(vecs)},
                bucket['members'],
                bucket['hash_parts'],
                {'error': bucket['errors']},
            )
            for subject_id, bucket in per_subject.items()
            if bucket['members']
        }
        return refsets, skipped

    def _merge_subject_refsets(self, *refset_maps: Optional[Dict[int, dict]]) -> Dict[int, dict]:
        """Merge per-source subject refsets into combined ones (subjects mode).

        Combined = training + external matrices concatenated per subject, with
        hash, members and LOO recomputed on the merged set.
        """
        merged: Dict[int, dict] = {}
        for refset_map in refset_maps:
            for subject_id, refset in (refset_map or {}).items():
                bucket = merged.setdefault(subject_id, {'vectors': {}, 'members': [], 'hash_parts': [], 'skipped': {}})
                for name, matrix in refset['matrices'].items():
                    bucket['vectors'].setdefault(name, []).append(matrix)
                bucket['members'].extend(refset['members'])
                bucket['hash_parts'].extend(refset.get('hash_parts') or [])
                for key, value in refset['skipped'].items():
                    bucket['skipped'][key] = bucket['skipped'].get(key, 0) + value
        out = {}
        for subject_id, bucket in merged.items():
            if not bucket['members']:
                continue
            matrices = {name: np.concatenate(mats) for name, mats in bucket['vectors'].items()}
            out[subject_id] = self._finalize_refset(
                matrices,
                bucket['members'],
                bucket['hash_parts'],
                bucket['skipped'],
            )
        return out

    @staticmethod
    def _finalize_refset(matrices: Dict[str, np.ndarray], members: List[dict], hash_parts: List[str], skipped: dict) -> dict:
        """Assemble the public refset shape from per-model matrices."""
        refset_hash = hashlib.sha256(json.dumps(sorted(hash_parts)).encode('utf-8')).hexdigest()[:16]
        return {
            'n': len(members),
            'hash': refset_hash,
            'skipped': skipped,
            'matrices': matrices,
            'members': members,
            'hash_parts': hash_parts,
            'loo': {name: round3(loo_band(matrix)) for name, matrix in matrices.items()},
        }

    def _face_records_subjects(self, faces: List[dict], refsets: Dict[str, Optional[dict]], sources: List[str], thresholds: Dict[str, float]) -> List[dict]:
        """Per-face records in subjects mode.

        Scores run against every subject refset (v5 shape:
        ``{model: {source: {subject_id: {mean, max}}}}``). The subject
        assignment votes per model against one evidence source (combined when
        present, else the first active source) and resolves through
        :func:`subjects_mod.resolve_subject_votes`: every model must agree and
        clear its proposal threshold, otherwise the face stays unassigned for
        review.
        """
        scored_sources = sources + (['combined'] if refsets.get('combined') else [])
        evidence_source = 'combined' if refsets.get('combined') else (sources[0] if sources else None)
        out = []
        for face_entry in faces:
            vectors = self._face_vectors(face_entry)
            scores = {}
            for name, vec in vectors.items():
                per_source = {}
                for source in scored_sources:
                    refset_map = refsets.get(source) or {}
                    per_source[source] = {
                        str(sid): (
                            score_face(refset['matrices'][name], vec)
                            if name in refset['matrices'] and vec is not None
                            else {'mean': None, 'max': None}
                        )
                        for sid, refset in refset_map.items()
                    }
                scores[name] = per_source
            votes = {}
            for name, vec in vectors.items():
                refset_map = refsets.get(evidence_source) or {}
                means = {
                    sid: float(np.mean(refset['matrices'][name] @ vec))
                    for sid, refset in refset_map.items()
                    if name in refset['matrices'] and vec is not None
                }
                if not means:
                    votes[name] = {'subject': None, 'score': None, 'margin': None}
                    continue
                ordered = sorted(means.items(), key=lambda kv: (-kv[1], kv[0]))
                best_sid, best = ordered[0]
                second = ordered[1][1] if len(ordered) > 1 else None
                threshold = thresholds.get(name)
                if threshold is not None and best < threshold:
                    votes[name] = {'subject': None, 'score': round3(best), 'margin': None}
                else:
                    votes[name] = {
                        'subject': best_sid,
                        'score': round3(best),
                        'margin': round3(best - second) if second is not None else None,
                    }
            subject, status, margin = subjects_mod.resolve_subject_votes(votes)
            # nearest reference overall (inspection view), across subjects --
            # same shape as the legacy per-face record: {model: {source: ref}}
            closest_ref = {}
            for name, vec in vectors.items():
                best = None
                for sid, refset in (refsets.get(evidence_source) or {}).items():
                    if name not in refset['matrices'] or vec is None:
                        continue
                    sims = refset['matrices'][name] @ vec
                    index = int(np.argmax(sims))
                    if best is None or sims[index] > best[0]:
                        member = refset['members'][index] if index < len(refset['members']) else {}
                        best = (float(sims[index]), member, sid)
                if best is not None:
                    closest_ref.setdefault(name, {})[evidence_source] = {
                        'key': best[1].get('key'),
                        'face_index': best[1].get('face_index'),
                        'sim': round3(best[0]),
                        'subject': best[2],
                    }
            out.append({
                'index': face_entry['index'],
                'bbox': face_entry['bbox'],
                'kps': face_entry.get('kps'),
                'det_score': face_entry['det_score'],
                'scores': scores,
                'subject': subject,
                'subject_status': status,
                'subject_margin': margin,
                'subject_votes': votes,
                'closest_ref': closest_ref,
            })
        return out

    def _switch_to_cpu(self, reason: str) -> None:
        """Drop all loaded models and reload them on CPU.

        Used when CUDA fails at inference time (e.g. cuDNN DLL missing from
        the search path): session creation succeeds, so :meth:`try_load`'s
        load-time fallback never fires -- the error only surfaces on the
        first Conv node. Embedding cache keys carry no device component, so
        anything embedded before the switch stays valid.
        """
        self.device_warnings.append(reason)
        self.model_notes.append('device switched to CPU after a CUDA inference failure')
        self.device_mode = 'cpu'
        self.device = None
        self.detector = None
        self.arcface = None
        self.sface = None
        self._load_models()

    @staticmethod
    def _serialize_refsets(refsets: Dict[str, Optional[dict]], subjects_mode: bool, skipped_totals: Optional[Dict[str, dict]] = None) -> dict:
        """Public refsets block for results.json (v4 pooled / v5 per subject).

        In subjects mode each entry carries the source's inclusion ``skipped``
        totals once (``excluded`` / ``no_face`` / ``unassigned`` are not
        attributable to a subject) plus one entry per subject whose own
        ``skipped`` only counts its embedding failures.
        """
        if subjects_mode:
            return {
                name: (
                    {
                        'skipped': (skipped_totals or {}).get(name) or {},
                        'subjects': [
                            {
                                'id': sid,
                                'n': refset['n'],
                                'hash': refset['hash'],
                                'skipped': refset['skipped'],
                                'loo': refset['loo'],
                            }
                            for sid, refset in sorted(refset_map.items())
                        ],
                    }
                    if refset_map
                    else None
                )
                for name, refset_map in refsets.items()
            }
        return {
            name: (
                {
                    'n': refset['n'],
                    'hash': refset['hash'],
                    'skipped': refset['skipped'],
                    'loo': refset['loo'],
                }
                if refset
                else None
            )
            for name, refset in refsets.items()
        }

    def _score_with_cuda_fallback(self, path: str, refsets: Dict[str, Optional[dict]], sources: List[str], subjects_ctx: Optional[dict] = None) -> dict:
        """Score one sample, degrading to CPU if CUDA fails mid-inference."""
        try:
            if subjects_ctx is None:
                return self._score_sample(path, refsets, sources)
            return self._score_sample(path, refsets, sources, subjects_ctx)
        except Exception as e:  # noqa: BLE001 -- CUDA inference errors degrade, others raise
            text = str(e)
            if self.device == 'cpu' or not ('cuda' in text.lower() or 'onnxruntime' in text.lower()):
                raise
            self._switch_to_cpu(f'CUDA inference failed ({text.strip()[:200]}); continuing on CPU')
            if subjects_ctx is None:
                return self._score_sample(path, refsets, sources)
            return self._score_sample(path, refsets, sources, subjects_ctx)

    def run(self, sample_paths: List[str], sources: Optional[List[str]] = None) -> dict:
        """Score samples against the selected reference sets."""
        self._load_models()
        sources = [s for s in (sources or ['training']) if s in ('training', 'external')]
        if not sources:
            raise ValueError("sources must include 'training' and/or 'external'")
        refs_doc = _read_json(self.refs_path)
        if not refs_doc:
            raise RuntimeError('no reference discovery found; run refs discovery first')
        if self._refs_missing_models(refs_doc):
            # e.g. SFace was installed after discovery: reference records
            # predate the newly active model. Re-run discovery (cache-first,
            # only the missing model's embeddings are computed) instead of
            # crashing on the stale records.
            self.emit({'type': 'progress', 'phase': 'refs', 'done': 0, 'total': 0, 'reason': 'newly active model; refreshing reference embeddings'})
            refs_doc = self.discover_refs()
        if not sample_paths:
            raise ValueError('no samples to evaluate')

        started = _now()
        self._write_progress({'phase': 'samples', 'done': 0, 'total': len(sample_paths), 'running': True, 'started_at': started})
        self.emit({'type': 'started', 'phase': 'samples', 'total': len(sample_paths), 'device': self.device})

        selection = refs_mod.load_selection(refs_mod.selection_path(self.identity_dir))
        subject_meta = refs_mod.confirmed_subject_meta(selection)
        subjects_mode = subject_meta is not None
        subjects_ctx = None
        refsets: Dict[str, Optional[dict]] = {}
        subject_skipped: Dict[str, dict] = {}
        if subjects_mode:
            proposal = self.load_subject_proposal()
            if proposal is None:
                # confirmed mode but no persisted proposal (e.g. file removed):
                # recompute from the discovery records, cache-first
                proposal = self.compute_subject_proposal(refs_doc, selection)
            thresholds = proposal.get('thresholds') or {}
            lookup = self._subject_assignment_lookup(proposal, selection)
            for source in sources:
                images = refs_doc.get(source, {}).get('images', [])
                entries = selection.get('external_refs' if source == 'external' else 'training_refs', {})
                refsets[source], subject_skipped[source] = self._build_subject_refsets(images, entries, source, lookup)
            if len(sources) == 2:
                refsets['combined'] = self._merge_subject_refsets(refsets.get('training'), refsets.get('external'))
            else:
                refsets['combined'] = None
            subjects_ctx = {'thresholds': thresholds, 'proposal': proposal, 'skipped': subject_skipped}
        else:
            for source in sources:
                images = refs_doc.get(source, {}).get('images', [])
                entries = selection.get('external_refs' if source == 'external' else 'training_refs', {})
                refsets[source] = self._build_refset(images, entries, source)
            if len(sources) == 2:
                combined_images = list(refs_doc.get('training', {}).get('images', [])) + list(refs_doc.get('external', {}).get('images', []))
                combined_entries = {**selection.get('training_refs', {}), **selection.get('external_refs', {})}
                refsets['combined'] = self._build_refset(combined_images, combined_entries, 'combined')
            else:
                refsets['combined'] = None

        active_sources = [s for s in sources if refsets.get(s)] or []
        if not active_sources and not refsets.get('combined'):
            if subjects_mode:
                raise RuntimeError(
                    'no subject reference sets have members; confirm the subject proposal or assign faces to subjects'
                )
            raise RuntimeError(
                'reference set is empty after exclusions; enable references or pick faces for multi-face ones'
            )

        results = {
            'version': RESULTS_VERSION_SUBJECTS if subjects_mode else RESULTS_VERSION,
            'job': self.job_name,
            'created_at': started,
            'updated_at': started,
            'completed': False,
            'sources': active_sources,
            'subjects_mode': subjects_mode,
            'device': {'requested': self.device_mode, 'resolved': self.device, 'gpu': self.gpu_id, 'warnings': self.device_warnings},
            'models': self._models_report(),
            'refsets': self._serialize_refsets(refsets, subjects_mode, subject_skipped),
            'samples': [],
            'warnings': list(self.device_warnings),
        }
        if subjects_mode:
            results['subjects'] = (subjects_ctx['proposal'].get('subjects') or [])
            results['thresholds'] = subjects_ctx['thresholds']

        for done, path in enumerate(sample_paths, start=1):
            results['samples'].append(self._score_with_cuda_fallback(path, refsets, active_sources, subjects_ctx))
            results['updated_at'] = _now()
            # a mid-run CUDA failure may have switched devices; keep the
            # recorded device + warnings in sync with what actually ran
            results['device'] = {
                'requested': self.device_mode,
                'resolved': self.device,
                'gpu': self.gpu_id,
                'warnings': self.device_warnings,
            }
            results['warnings'] = list(self.device_warnings)
            _atomic_json(self.results_path, results)
            self.emit({'type': 'progress', 'phase': 'samples', 'done': done, 'total': len(sample_paths)})
            self._write_progress(
                {'phase': 'samples', 'done': done, 'total': len(sample_paths), 'running': True, 'started_at': started}
            )

        results['completed'] = True
        results['updated_at'] = _now()
        _atomic_json(self.results_path, results)
        self._write_progress({'phase': 'samples', 'done': len(sample_paths), 'total': len(sample_paths), 'running': False, 'started_at': started})
        self.emit({'type': 'done', 'command': 'run', 'results_path': self.results_path, 'samples': len(sample_paths)})
        return results

    def _score_sample(self, path: str, refsets: Dict[str, Optional[dict]], sources: List[str], subjects_ctx: Optional[dict] = None) -> dict:
        parsed = parse_sample_filename(path)
        record = {
            'path': os.path.abspath(path),
            'filename': os.path.basename(path),
            'file_sha': None,
            'step': parsed['step'] if parsed else None,
            'prompt_idx': parsed['prompt_idx'] if parsed else None,
            'seed': parsed['seed'] if parsed else None,
            'is_raw': parsed['is_raw'] if parsed else False,
            'status': 'failed',
            'face_count': 0,
            'error': None,
            'primary': None,
            'faces': [],
            'warnings': [],
        }
        if video_mod.is_video(path):
            return self._score_video(path, record, refsets, sources, subjects_ctx)
        processed = self._process_image(path)
        record['file_sha'] = processed['sha']
        entry = processed['entry']
        if processed['status'] == 'error':
            record['error'] = processed['error']
            record['warnings'].append(processed['error'])
            return record
        faces = entry.get('faces', [])
        record['face_count'] = len(faces)
        if processed['status'] == 'no_face':
            record['warnings'].append('no face detected')
            return record

        if subjects_ctx:
            return self._score_sample_subjects(record, faces, refsets, sources, subjects_ctx)

        record['faces'] = self._face_records(faces, refsets, sources)
        record['status'] = 'evaluated' if len(faces) == 1 else 'ambiguous'
        if len(faces) > 1:
            record['warnings'].append('multiple faces; scores shown per face (Phase 2 adds a subject face picker)')
        if record['status'] == 'evaluated':
            record['primary'] = record['faces'][0]['scores']
        return record

    def _score_sample_subjects(self, record: dict, faces: List[dict], refsets: Dict[str, Optional[dict]], sources: List[str], subjects_ctx: dict) -> dict:
        """Image-sample scoring in subjects mode (results v5).

        Every face is scored against every subject refset and assigned through
        cross-model votes. Two faces assigned to the same subject raise a
        duplication flag (feeds leakage post-processing) instead of silently
        double-counting. A single-face sample is ``evaluated`` only when its
        face cleared assignment; ``primary`` keeps the legacy shape, taken
        from the assigned subject's scores.
        """
        record.setdefault('primary', None)
        record['faces'] = self._face_records_subjects(faces, refsets, sources, subjects_ctx['thresholds'])
        by_subject: Dict[int, List[dict]] = {}
        for face in record['faces']:
            if face.get('subject') is not None:
                by_subject.setdefault(face['subject'], []).append(face)
        for subject_id, group in by_subject.items():
            if len(group) > 1:
                for face in group:
                    face['subject_status'] = 'collision'
                record['warnings'].append(f'two faces assigned to subject {subject_id}; possible duplication')
        if len(faces) == 1:
            face = record['faces'][0]
            if face.get('subject') is not None and face.get('subject_status') == 'assigned':
                record['status'] = 'evaluated'
                sid = str(face['subject'])
                record['primary'] = {
                    model: {
                        source: per_source.get(sid, {'mean': None, 'max': None})
                        for source, per_source in per_model.items()
                    }
                    for model, per_model in face['scores'].items()
                }
            else:
                record['status'] = 'ambiguous'
                record['warnings'].append('single face matched no subject confidently; needs review')
        else:
            record['status'] = 'ambiguous'
            record['warnings'].append('multiple faces; per-face subject assignments shown')
        return record

    def _score_video(self, path: str, record: dict, refsets: Dict[str, Optional[dict]], sources: List[str], subjects_ctx: Optional[dict] = None) -> dict:
        """Score a video sample on a fixed set of evenly spaced frames.

        Still one record per video (pairing in checkpoint_compare keys on
        prompt/seed/step). ``primary`` is the per-model, per-source median
        over the single-face frames; ``faces`` (and their bboxes, landmarks,
        closest refs) come from one representative frame, the frame nearest
        the clip middle with the majority face-count class, whose JPEG still
        is saved for the UI's face crops. Multi-face picks therefore address
        the representative frame's faces.

        Subjects mode (v5): single-face frames also carry a subject
        assignment; the sample subject is the strict-majority assignment
        across assigned frames, and ``primary`` medians only the frames
        assigned to that subject.
        """
        record['media'] = 'video'
        record['file_sha'] = sha256_file(path)
        total, frames = video_mod.read_frames(path, self.video_frames)
        if not frames:
            record['error'] = 'unreadable video file'
            record['warnings'].append(record['error'])
            return record

        per_frame = []
        for frame_index, image in frames:
            processed = self._process_array(video_mod.frame_sha(record['file_sha'], frame_index), image)
            faces = processed['entry'].get('faces', []) if processed['entry'] else []
            per_frame.append({'frame_index': frame_index, 'image': image, 'faces': faces})

        counts = {
            'single': sum(1 for f in per_frame if len(f['faces']) == 1),
            'multi': sum(1 for f in per_frame if len(f['faces']) > 1),
            'none': sum(1 for f in per_frame if not f['faces']),
        }
        frame_docs = []
        for frame in per_frame:
            doc = {'frame_index': frame['frame_index'], 'face_count': len(frame['faces']), 'scores': None}
            if len(frame['faces']) == 1:
                if subjects_ctx:
                    face_record = self._face_records_subjects(frame['faces'], refsets, sources, subjects_ctx['thresholds'])[0]
                    doc['scores'] = face_record['scores']
                    doc['subject'] = face_record.get('subject')
                    doc['subject_status'] = face_record.get('subject_status')
                else:
                    doc['scores'] = self._face_records(frame['faces'], refsets, sources, closest=False)[0]['scores']
            frame_docs.append(doc)
        middle = (total - 1) / 2.0

        def nearest_middle(candidates):
            return min(candidates, key=lambda f: (abs(f['frame_index'] - middle), f['frame_index']))

        video_doc = {
            'total_frames': total,
            'frames_sampled': len(per_frame),
            'counts': counts,
            'frames': frame_docs,
            'representative_frame': None,
            'frame0': next((d['scores'] for d in frame_docs if d['frame_index'] == 0), None),
            'frame_spread': None,
        }
        record['video'] = video_doc

        # status needs a strict majority of *sampled* frames: frames where a
        # face happens to be detectable are themselves a selection, so one
        # single-face frame among four empty ones is not "evaluated"
        n = len(per_frame)
        if counts['single'] == 0 and counts['multi'] == 0:
            record['warnings'].append('no face detected in any sampled frame')
            return record
        if counts['none'] * 2 > n:
            record['warnings'].append(f"no face in {counts['none']}/{n} sampled frames (most of the clip)")
            return record

        if counts['single'] * 2 > n:
            chosen = nearest_middle([f for f in per_frame if len(f['faces']) == 1])
            record['status'] = 'evaluated'
        else:
            multi = [f for f in per_frame if len(f['faces']) > 1]
            chosen = nearest_middle(multi or [f for f in per_frame if f['faces']])
            record['status'] = 'ambiguous'
            reason = (
                f"multiple faces in {counts['multi']}/{n} sampled frames"
                if counts['multi'] * 2 > n
                else f"face count varies across frames (single {counts['single']}, multi {counts['multi']}, none {counts['none']})"
            )
            record['warnings'].append(f"{reason}; faces shown from frame {chosen['frame_index']}")
        if counts['none']:
            record['warnings'].append(f"no face in {counts['none']}/{len(per_frame)} sampled frames")

        video_doc['representative_frame'] = chosen['frame_index']
        record['face_count'] = len(chosen['faces'])
        if subjects_ctx:
            record['faces'] = self._face_records_subjects(chosen['faces'], refsets, sources, subjects_ctx['thresholds'])
        else:
            record['faces'] = self._face_records(chosen['faces'], refsets, sources)
        stem = os.path.splitext(record['filename'])[0]
        record['still_path'] = video_mod.save_still(
            chosen['image'], os.path.join(self.identity_dir, 'frames'), f"{stem}.f{chosen['frame_index']}.jpg"
        )

        if subjects_ctx:
            # sample subject: strict majority of assigned single-face frames
            assigned = [d for d in frame_docs if d.get('subject') is not None and d.get('subject_status') == 'assigned']
            tallies: Dict[int, int] = {}
            for d in assigned:
                tallies[d['subject']] = tallies.get(d['subject'], 0) + 1
            sample_subject = None
            if assigned:
                top_subject, top_count = max(tallies.items(), key=lambda kv: (kv[1], -kv[0]))
                if top_count * 2 > len(assigned):
                    sample_subject = top_subject
            record['subject'] = sample_subject
            sid = str(sample_subject) if sample_subject is not None else None
            single_scores = []
            for d in assigned:
                if sid is None or d['subject'] != sample_subject:
                    continue
                single_scores.append({
                    model: {
                        source: per_source.get(sid, {'mean': None, 'max': None})
                        for source, per_source in per_model.items()
                    }
                    for model, per_model in d['scores'].items()
                })
            if record['status'] == 'evaluated' and sample_subject is None:
                record['status'] = 'ambiguous'
                record['warnings'].append('frames did not agree on one subject; needs review')
            if record['status'] == 'evaluated':
                record['primary'] = median_scores(single_scores)
            video_doc['frame_spread'] = spread_scores(single_scores) if len(single_scores) >= 2 else None
            return record

        single_scores = [d['scores'] for d in frame_docs if d['scores']]
        if record['status'] == 'evaluated':
            record['primary'] = median_scores(single_scores)
        video_doc['frame_spread'] = spread_scores(single_scores) if len(single_scores) >= 2 else None
        return record

    def _face_records(self, faces: List[dict], refsets: Dict[str, Optional[dict]], sources: List[str], closest: bool = True) -> List[dict]:
        """Per-face score records (scores per model per source, closest ref)."""
        out = []
        for face_entry in faces:
            vectors = self._face_vectors(face_entry)
            scored_sources = sources + (['combined'] if refsets.get('combined') else [])
            scores = {
                name: {
                    source: (score_face(refsets[source]['matrices'][name], vec) if refsets.get(source) and name in refsets[source]['matrices'] and vec is not None else {'mean': None, 'max': None})
                    for source in scored_sources
                }
                for name, vec in vectors.items()
            }
            # Phase 2e: name the single nearest reference per model/source
            # (inspection view crops it next to the flagged face)
            closest_ref = {}
            for name, vec in (vectors.items() if closest else ()):
                for source in scored_sources:
                    refset = refsets.get(source)
                    if vec is None or not refset or name not in refset['matrices']:
                        continue
                    sims = refset['matrices'][name] @ vec
                    best = int(np.argmax(sims))
                    members = refset.get('members') or []
                    member = members[best] if best < len(members) else {}
                    closest_ref.setdefault(name, {})[source] = {
                        'key': member.get('key'),
                        'face_index': member.get('face_index'),
                        'sim': round3(float(sims[best])),
                    }
            out.append(
                {
                    'index': face_entry['index'],
                    'bbox': face_entry['bbox'],
                    # landmarks persist per sample face (Phase 2d pose signal);
                    # refs have always carried them, samples previously dropped them
                    'kps': face_entry.get('kps'),
                    'det_score': face_entry['det_score'],
                    'scores': scores,
                    'closest_ref': closest_ref,
                }
            )
        return out

    # ------------------------------------------------------------------ misc

    def _write_progress(self, payload: dict) -> None:
        document = {**payload, 'job': self.job_name, 'updated_at': _now()}
        _atomic_json(self.progress_path, document)
