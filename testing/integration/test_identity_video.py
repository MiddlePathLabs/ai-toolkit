"""Video-sample identity evaluation: frame choice, decode alignment, and
per-video aggregation. Pure logic + a synthetic mp4; no face models."""

import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from toolkit.identity_eval import IdentityEvalRunner
from toolkit.identity_eval import video as video_mod
from toolkit.identity_eval.detector import DetectedFace, DetectionResult
from toolkit.identity_eval.scoring import median_scores, parse_sample_filename, spread_scores

BITS = 8
BLOCK = 16  # each frame carries its index as 8 black/white blocks: survives mp4 compression


def _write_video(path, n_frames):
    size = (BITS * BLOCK, BLOCK)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24, size)
    assert writer.isOpened(), 'mp4v writer unavailable in this OpenCV build'
    for i in range(n_frames):
        frame = np.zeros((BLOCK, BITS * BLOCK, 3), dtype=np.uint8)
        for bit in range(BITS):
            if (i >> bit) & 1:
                frame[:, bit * BLOCK:(bit + 1) * BLOCK] = 255
        writer.write(frame)
    writer.release()


def _frame_index_of(image):
    centre = BLOCK // 2
    return sum(1 << bit for bit in range(BITS) if image[centre, bit * BLOCK + centre].mean() > 128)


# ----------------------------------------------------------------- pure logic

class TestFrameTargets:
    def test_five_even_including_ends(self):
        assert video_mod.frame_targets(73) == [0, 18, 36, 54, 72]

    def test_short_clip_dedupes(self):
        assert video_mod.frame_targets(3) == [0, 1, 2]
        assert video_mod.frame_targets(1) == [0]

    def test_empty(self):
        assert video_mod.frame_targets(0) == []

    def test_k_one_is_first_frame(self):
        assert video_mod.frame_targets(73, 1) == [0]

    def test_deterministic(self):
        assert video_mod.frame_targets(121, 7) == video_mod.frame_targets(121, 7)


def test_is_video_and_filename_parse():
    name = '1795621345419__000000500_02_seed-4244_steps-6.mp4'
    assert video_mod.is_video(name)
    assert not video_mod.is_video('x.png')
    parsed = parse_sample_filename(name)
    assert parsed['step'] == 500 and parsed['prompt_idx'] == 2 and parsed['seed'] == 4244


def test_median_and_spread_keep_models_separate():
    docs = [
        {'arcface': {'training': {'mean': 0.40, 'max': 0.50}}, 'sface': {'training': {'mean': 0.30, 'max': 0.35}}},
        {'arcface': {'training': {'mean': 0.60, 'max': 0.70}}, 'sface': {'training': {'mean': 0.10, 'max': 0.20}}},
        {'arcface': {'training': {'mean': 0.50, 'max': 0.55}}, 'sface': {'training': {'mean': None, 'max': None}}},
    ]
    med = median_scores(docs)
    assert med['arcface']['training'] == {'mean': 0.5, 'max': 0.55}
    assert med['sface']['training'] == {'mean': 0.2, 'max': 0.275}
    spread = spread_scores(docs)
    assert spread['arcface']['training'] == 0.2
    assert spread['sface']['training'] == 0.2
    assert median_scores([]) is None


# ----------------------------------------------------------------- decoding

def test_read_frames_returns_the_requested_frames(tmp_path):
    path = tmp_path / 'clip.mp4'
    _write_video(path, 73)
    total, frames = video_mod.read_frames(str(path), 5)
    assert total == 73
    assert [i for i, _ in frames] == [0, 18, 36, 54, 72]
    for index, image in frames:
        assert image.ndim == 3 and image.shape[2] == 3  # BGR, 3 channels
        assert _frame_index_of(image) == index  # sequential decode, no seek drift


def test_unreadable_video(tmp_path):
    path = tmp_path / 'bad.mp4'
    path.write_bytes(b'not a video')
    assert video_mod.read_frames(str(path)) == (0, [])


# ----------------------------------------------------------------- runner

class _FakeDetector:
    det_sig = 'fake-det'
    backend = 'fake'

    def __init__(self, faces_per_frame):
        self.faces_per_frame = faces_per_frame

    def detect(self, image):
        n = self.faces_per_frame.get(_frame_index_of(image), 1)
        return DetectionResult(
            faces=[
                DetectedFace(index=k, bbox=(10.0 + k, 10.0, 30.0 + k, 30.0), kps=np.zeros((5, 2), np.float32), det_score=0.9)
                for k in range(n)
            ]
        )


class _FakeEmbedder:
    """Embedding angle depends on the frame, so per-frame scores differ."""

    def __init__(self, sig):
        self.model_sig = sig

    def embed(self, image, face):
        theta = _frame_index_of(image) / 72.0  # 0 .. 1 rad over the clip
        return np.array([np.cos(theta), np.sin(theta)])


def _runner(tmp_path, faces_per_frame):
    runner = IdentityEvalRunner(job_name='vid', output_root=str(tmp_path))
    runner.detector = _FakeDetector(faces_per_frame)
    runner.arcface = _FakeEmbedder('arcface:x')
    return runner


REFSETS = {
    'training': {'matrices': {'arcface': np.array([[1.0, 0.0]])}, 'members': [{'key': 'r.png', 'face_index': 0}]},
    'combined': None,
}


def _score(runner, path):
    return runner._score_sample(str(path), REFSETS, ['training'])


def test_single_face_video_is_one_record_with_median(tmp_path):
    clip = tmp_path / '1__000000500_01_seed-7_steps-6.mp4'
    _write_video(clip, 73)
    record = _score(_runner(tmp_path, {}), clip)
    assert record['status'] == 'evaluated'
    assert record['media'] == 'video'
    assert (record['step'], record['prompt_idx'], record['seed']) == (500, 1, 7)
    video = record['video']
    assert video['frames_sampled'] == 5 and video['counts'] == {'single': 5, 'multi': 0, 'none': 0}
    per_frame = [f['scores']['arcface']['training']['mean'] for f in video['frames']]
    # cos(theta) falls over the clip; primary is the median, not frame 0 or a max
    assert per_frame == sorted(per_frame, reverse=True)
    assert record['primary']['arcface']['training']['mean'] == sorted(per_frame)[2]
    assert video['frame0']['arcface']['training']['mean'] == per_frame[0]
    assert video['frame_spread']['arcface']['training'] == round(per_frame[0] - per_frame[-1], 3)
    assert video['representative_frame'] == 36
    assert os.path.isfile(record['still_path'])
    assert record['faces'][0]['closest_ref']['arcface']['training']['key'] == 'r.png'


def test_majority_multi_face_is_ambiguous_with_representative_faces(tmp_path):
    clip = tmp_path / '1__000000250_09_seed-1_steps-6.mp4'
    _write_video(clip, 73)
    record = _score(_runner(tmp_path, {0: 1, 18: 2, 36: 2, 54: 2, 72: 0}), clip)
    assert record['status'] == 'ambiguous'
    assert record['primary'] is None
    assert record['video']['counts'] == {'single': 1, 'multi': 3, 'none': 1}
    assert record['video']['representative_frame'] == 36
    assert record['face_count'] == 2 and len(record['faces']) == 2
    assert all(face['scores']['arcface']['training']['mean'] is not None for face in record['faces'])


def test_no_face_in_any_frame_fails_not_zero(tmp_path):
    clip = tmp_path / '1__000000250_00_seed-1_steps-6.mp4'
    _write_video(clip, 10)
    record = _score(_runner(tmp_path, {i: 0 for i in range(10)}), clip)
    assert record['status'] == 'failed'
    assert record['primary'] is None


def test_frame_cache_reused(tmp_path):
    clip = tmp_path / '1__000000500_01_seed-7_steps-6.mp4'
    _write_video(clip, 73)
    runner = _runner(tmp_path, {})
    first = _score(runner, clip)
    calls = []
    runner.detector.detect = lambda image: calls.append(1) or DetectionResult()
    second = _score(runner, clip)
    assert calls == []  # every frame served from the emb cache
    assert second['primary'] == first['primary']


@pytest.mark.parametrize(
    'faces, status',
    [
        ({0: 1, 18: 0, 36: 0, 54: 0, 72: 0}, 'failed'),      # 1 detectable frame is not a clip score
        ({0: 1, 18: 1, 36: 0, 54: 0, 72: 0}, 'failed'),      # most of the clip has no face
        ({0: 1, 18: 1, 36: 1, 54: 0, 72: 0}, 'evaluated'),   # 3/5 single = majority
        ({0: 1, 18: 1, 36: 2, 54: 0, 72: 0}, 'ambiguous'),   # no majority class
        ({0: 1, 18: 1, 36: 2, 54: 2, 72: 1}, 'evaluated'),
    ],
)
def test_status_needs_majority_of_sampled_frames(tmp_path, faces, status):
    clip = tmp_path / '1__000000500_01_seed-7_steps-6.mp4'
    _write_video(clip, 73)
    record = _score(_runner(tmp_path, faces), clip)
    assert record['status'] == status
    assert (record['primary'] is not None) == (status == 'evaluated')


def test_pose_signal_skips_video_samples():
    from toolkit.identity_eval import drift

    availability = {}
    sample = {'status': 'evaluated', 'media': 'video', 'faces': [{'kps': [[10, 10], [30, 10], [20, 20], [12, 30], [28, 30]]}]}
    drift._signal_pose_weakness({(500, False): {'k': sample}}, {}, ['arcface'], ['training'], [], availability)
    assert availability == {'video': 1}
