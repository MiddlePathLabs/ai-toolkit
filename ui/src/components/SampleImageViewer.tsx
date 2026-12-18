'use client';
import { useState, useEffect, useMemo, useCallback, useRef } from 'react';
import { createPortal } from 'react-dom';
import { Dialog, DialogBackdrop, DialogPanel } from '@headlessui/react';
import { SampleConfig, SampleItem } from '@/types';
import { Cog, SquareDashed } from 'lucide-react';
import classNames from 'classnames';
import { Menu, MenuButton, MenuItem, MenuItems } from '@headlessui/react';
import { openConfirm } from './ConfirmModal';
import { apiClient } from '@/utils/api';
import { isVideo, isAudio, isText, encodeFilePathForUrl } from '@/utils/basic';
import { withReadKey } from '@/utils/readKey';
import AudioPlayer from './AudioPlayer';
import { TransformWrapper, TransformComponent } from 'react-zoom-pan-pinch';
import BoundingBoxOverlay, { parseBoundingBoxes } from './BoundingBoxOverlay';
import { buildSampleMatrix, getAdjacentSamplePath, getSampleItems, getSampleMetadata } from '@/utils/sampleImages';
import SampleMetadataOverlay from './SampleMetadataOverlay';
import type { SampleRow } from '@/utils/sampleImages';
import { groundedEditableBoxes, parseGroundedCaption } from '@/helpers/groundedCaption';
import type { IdentityEvalApi } from '@/hooks/useIdentityEval';
import { pickWording } from './IdentityPanelSections';
import {
  absentMarkEntry,
  absentPickFor,
  classifyFaceLevel,
  facePickEntry,
  subjectFaceOf,
  twinMarked,
  twinPickFor,
  twinToggleEntry,
  type IdentityFace,
  type IdentitySamplePick,
  type IdentitySampleResult,
  type IdentitySource,
} from '@/utils/identityEval';

interface Props {
  imgPath: string | null; // current image path
  numSamples: number; // number of samples per row
  sampleImages: string[]; // all sample images
  sampleConfig: SampleConfig | null;
  onChange: (nextPath: string | null) => void; // parent setter
  refreshSampleImages?: () => void;
  matrixRows?: SampleRow[];
  showMetadata?: boolean;
  // identity evaluation (fork-only): the score/verdict for this sample, so the
  // full-resolution view is not the one place the numbers disappear
  identity?: IdentityEvalApi | null;
  identitySample?: IdentitySampleResult | null;
  identitySource?: IdentitySource | 'combined';
}

// Identity evaluation (fork-only) for the full-resolution view: the scores and
// the two decisions that used to exist only in the side panel. The panel tells
// you to judge duplicates here, so the numbers have to come along.
function IdentityStrip({
  sample: resolvedSample,
  identity,
  source,
}: {
  sample: IdentitySampleResult;
  identity: IdentityEvalApi;
  source: IdentitySource | 'combined';
}) {
  const picks = identity.selection?.sample_picks;
  const subjectScope = identity.subject; // active subject, null outside subjects mode
  const w = pickWording(identity.subjectLabel);
  // The viewer is handed the resolved sample (picks already applied, so its
  // status is no longer 'ambiguous'); the pick helpers read the unresolved one.
  const sample = identity.results?.samples.find(s => s.filename === resolvedSample.filename) ?? resolvedSample;
  const absent = absentPickFor(sample, picks, subjectScope) !== null;
  const subjectFace = subjectFaceOf(sample, picks, subjectScope);
  const subject = absent ? null : subjectFace.index;
  // a face the subject partition resolved is not a pick, so it has no un-pick
  const assignedNotPicked = !absent && subjectFace.source === 'assignment';
  const twinPick = twinPickFor(sample, picks, subjectScope);
  const loo = (model: 'arcface' | 'sface') => identity.results?.refsets?.[source]?.loo?.[model] ?? null;
  const savePick = (entry: IdentitySamplePick) =>
    void identity.saveSelection({ samplePicks: { [sample.filename]: entry } });
  const toggleTwin = (faceIndex: number) => {
    const entry = twinToggleEntry(sample, picks, subjectScope, faceIndex);
    if (entry) savePick(entry);
  };
  const faceBits = (face: IdentityFace) =>
    (['arcface', 'sface'] as const)
      .map(model => {
        const mean = face.scores?.[model]?.[source]?.mean ?? null;
        if (mean == null) return null;
        const level = classifyFaceLevel(mean, loo(model));
        const word = level === 'likely_duplicate' ? 'possible duplicate' : level === 'resembles' ? 'resembles' : '';
        return `${model === 'arcface' ? 'A' : 'S'} ${mean.toFixed(3)}${word ? ` ${word}` : ''}`;
      })
      .filter(Boolean)
      .join(' · ');

  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 bg-gray-950 px-4 py-1.5 text-[11px] text-gray-300">
      <span className="rounded border border-gray-600 px-1.5 py-0.5 text-gray-200">
        identity{identity.subjectLabel ? ` (${identity.subjectLabel})` : ''}:{' '}
        {absent ? `${w.absentChip} (you marked it)` : resolvedSample.status}
      </span>
      {sample.faces.length === 0 && <span className="text-gray-500">no face detected</span>}
      {sample.faces.map(face => {
        const isSubject = subject === face.index;
        const twin = twinMarked(twinPick, face.index);
        return (
          <span key={face.index} className="flex items-center gap-1">
            <button
              type="button"
              disabled={isSubject && assignedNotPicked}
              onClick={() => savePick(facePickEntry(sample, picks, subjectScope, isSubject ? null : face.index))}
              aria-pressed={isSubject}
              aria-label={
                isSubject ? w.subjectFaceAria(face.index, assignedNotPicked) : w.pickFaceAria(face.index, sample.filename)
              }
              title={isSubject ? w.subjectFaceTitle(assignedNotPicked) : undefined}
              className={classNames(
                'rounded border px-1.5 py-0.5',
                isSubject ? 'border-blue-400 bg-blue-500/20 text-blue-200' : 'border-gray-600 hover:bg-gray-800',
              )}
            >
              Face {face.index + 1}
            </button>
            <span className="tabular-nums">{faceBits(face)}</span>
            {isSubject && <span className="text-blue-300">{identity.subjectLabel ?? 'subject'}</span>}
            {!isSubject && subject != null && (
              <button
                type="button"
                onClick={() => toggleTwin(face.index)}
                aria-pressed={twin}
                title="your own mark — the tool never asserts a twin"
                className={classNames(
                  'rounded border px-1.5 py-0.5',
                  twin
                    ? 'border-purple-400/70 bg-purple-500/10 text-purple-200'
                    : 'border-gray-600 text-gray-300 hover:bg-gray-800',
                )}
              >
                {twin ? 'your twin mark' : 'mark twin'}
              </button>
            )}
          </span>
        );
      })}
      <button
        type="button"
        onClick={() => savePick(absentMarkEntry(subjectScope, !absent))}
        title={w.absentToggleTitle(absent)}
        aria-pressed={absent}
        className={classNames(
          'rounded border px-1.5 py-0.5',
          absent ? 'border-sky-400/70 bg-sky-500/10 text-sky-200' : 'border-gray-600 text-gray-300 hover:bg-gray-800',
        )}
      >
        {w.absentToggleLabel(absent)}
      </button>
      <span className="text-gray-500">judge duplicates here, at full resolution — the panel crops are for orientation</span>
    </div>
  );
}

export default function SampleImageViewer({
  imgPath,
  numSamples,
  sampleImages,
  sampleConfig,
  onChange,
  refreshSampleImages,
  matrixRows,
  showMetadata = true,
  identity = null,
  identitySample = null,
  identitySource = 'training',
}: Props) {
  const [mounted, setMounted] = useState(false);
  const [isOpen, setIsOpen] = useState(Boolean(imgPath));
  const [showingControlIdx, setShowingControlIdx] = useState<number | null>(null);
  const [showBoxes, setShowBoxes] = useState<boolean>(false);
  const [playingVideoPath, setPlayingVideoPath] = useState<string | null>(null);

  useEffect(() => setMounted(true), []);

  // open/close based on external value
  useEffect(() => {
    setIsOpen(Boolean(imgPath));
  }, [imgPath]);

  // after close, clear parent state post-transition
  useEffect(() => {
    if (!isOpen && imgPath) {
      const t = setTimeout(() => onChange(null), 300);
      return () => clearTimeout(t);
    }
  }, [isOpen, imgPath, onChange]);

  const onCancel = useCallback(() => {
    setShowingControlIdx(null);
    setIsOpen(false);
  }, []);

  const rows = useMemo(
    () => matrixRows ?? buildSampleMatrix(sampleImages, sampleConfig, numSamples),
    [matrixRows, sampleImages, sampleConfig, numSamples],
  );
  const promptIdx = useMemo(() => {
    if (!imgPath) return -1;
    const row = rows.find(row => row.paths.includes(imgPath));
    return row?.paths.indexOf(imgPath) ?? -1;
  }, [rows, imgPath]);
  const metadata = useMemo(
    () => getSampleMetadata(imgPath ?? '', sampleConfig, promptIdx),
    [imgPath, sampleConfig, promptIdx],
  );
  const navigate = useCallback(
    (direction: 'up' | 'down' | 'left' | 'right') => {
      if (!imgPath) return;
      const nextPath = getAdjacentSamplePath(rows, imgPath, direction);
      if (!nextPath) return;
      setShowingControlIdx(null);
      onChange(nextPath);
    },
    [rows, imgPath, onChange],
  );
  const handleArrowUp = useCallback(() => navigate('up'), [navigate]);
  const handleArrowDown = useCallback(() => navigate('down'), [navigate]);
  const handleArrowLeft = useCallback(() => navigate('left'), [navigate]);
  const handleArrowRight = useCallback(() => navigate('right'), [navigate]);

  const handleDelete = useCallback(() => {
    if (!imgPath) return;
    openConfirm({
      title: 'Delete Sample',
      message: `Are you sure you want to delete this sample? This action cannot be undone.`,
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: () => {
        apiClient
          .post('/api/img/delete', { imgPath: imgPath })
          .then(() => {
            console.log('Image deleted:', imgPath);
            onChange(null);
            if (refreshSampleImages) {
              refreshSampleImages();
            }
          })
          .catch(error => {
            console.error('Error deleting image:', error);
          });
      },
    });
  }, [imgPath, onChange, refreshSampleImages]);

  const sampleItem = useMemo<SampleItem | null>(
    () => (metadata.trainingStep === null ? null : (getSampleItems(sampleConfig)[promptIdx] ?? null)),
    [sampleConfig, promptIdx, metadata.trainingStep],
  );

  const controlImages = useMemo<string[]>(() => {
    if (!imgPath) return [];
    let controlImageArr: string[] = [];
    if (sampleItem?.ctrl_img) {
      // can be a an array of paths, or a single path
      if (Array.isArray(sampleItem.ctrl_img)) {
        controlImageArr = sampleItem.ctrl_img;
      } else {
        controlImageArr = [sampleItem.ctrl_img];
      }
    } else if (sampleItem?.ctrl_img_1) {
      controlImageArr.push(sampleItem.ctrl_img_1);
    }
    if (sampleItem?.ctrl_img_2) {
      controlImageArr.push(sampleItem.ctrl_img_2);
    }
    if (sampleItem?.ctrl_img_3) {
      controlImageArr.push(sampleItem.ctrl_img_3);
    }
    // filter out nulls
    controlImageArr = controlImageArr.filter(ci => ci !== null && ci !== undefined && ci !== '');
    return controlImageArr;
  }, [sampleItem, imgPath]);

  const displayedImgPath = useMemo(() => {
    if (showingControlIdx !== null && controlImages[showingControlIdx]) {
      return controlImages[showingControlIdx];
    }
    return imgPath;
  }, [showingControlIdx, controlImages, imgPath]);

  // text samples (LLM models): the file body is the sample
  const [sampleText, setSampleText] = useState<string | null>(null);
  useEffect(() => {
    if (!displayedImgPath || !isText(displayedImgPath)) {
      setSampleText(null);
      return;
    }
    const controller = new AbortController();
    fetch(`/api/img/${encodeFilePathForUrl(displayedImgPath)}`, { signal: controller.signal })
      .then(r => (r.ok ? r.text() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setSampleText)
      .catch(err => {
        if (err?.name !== 'AbortError') console.error('Sample text fetch failed:', err);
      });
    return () => controller.abort();
  }, [displayedImgPath]);

  // control thumbnails: audio has no image thumb, it gets its waveform art
  const thumbSrc = (p: string) =>
    isAudio(p)
      ? withReadKey(`/api/audio/art/${encodeURIComponent(p)}`)
      : `/api/img/${encodeFilePathForUrl(p, 'thumb=1')}`;

  // The sample's prompt is what generated it; if it's an Ideogram bbox-JSON or a grounded caption we can
  // overlay the boxes on the generated image. Only on the main image (not controls).
  const boundingBoxes = useMemo(
    () => {
      if (!sampleItem?.prompt) return null;
      const ideogram = parseBoundingBoxes(sampleItem.prompt);
      if (ideogram) return ideogram;
      const grounded = groundedEditableBoxes(parseGroundedCaption(sampleItem.prompt));
      return grounded.length > 0 ? grounded : null;
    },
    [sampleItem],
  );
  const canShowBoxes = Boolean(
    boundingBoxes &&
      showingControlIdx === null &&
      displayedImgPath &&
      !isAudio(displayedImgPath) &&
      !isVideo(displayedImgPath),
  );

  // keyboard events while open
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (!isOpen) return;
      switch (event.key) {
        case 'Escape':
          onCancel();
          break;
        case 'ArrowUp':
          handleArrowUp();
          break;
        case 'ArrowDown':
          handleArrowDown();
          break;
        case 'ArrowLeft':
          handleArrowLeft();
          break;
        case 'ArrowRight':
          handleArrowRight();
          break;
        case 'Delete':
        case 'Backspace':
          handleDelete();
          break;
        default:
          break;
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onCancel, handleArrowUp, handleArrowDown, handleArrowLeft, handleArrowRight, handleDelete]);

  // Touch swipe navigation
  const touchStartRef = useRef<{ x: number; y: number } | null>(null);
  const multiTouchRef = useRef(false);
  const zoomedRef = useRef(false);
  const SWIPE_THRESHOLD = 40; // px before a swipe counts

  const onTouchStart = useCallback((e: React.TouchEvent) => {
    if (e.touches.length > 1) {
      multiTouchRef.current = true;
      touchStartRef.current = null;
      return;
    }
    multiTouchRef.current = false;
    const t = e.touches[0];
    if (!t) return;
    touchStartRef.current = { x: t.clientX, y: t.clientY };
  }, []);

  const onTouchEnd = useCallback(
    (e: React.TouchEvent) => {
      const start = touchStartRef.current;
      touchStartRef.current = null;
      // If a pinch happened or we're zoomed in, don't treat as a swipe.
      if (multiTouchRef.current || zoomedRef.current) {
        if (e.touches.length === 0) multiTouchRef.current = false;
        return;
      }
      if (!start) return;
      const t = e.changedTouches[0];
      if (!t) return;
      const dx = t.clientX - start.x;
      const dy = t.clientY - start.y;
      const absX = Math.abs(dx);
      const absY = Math.abs(dy);
      if (absX < SWIPE_THRESHOLD && absY < SWIPE_THRESHOLD) return;
      if (absX > absY) {
        // Horizontal swipe: left = next (ArrowRight), right = prev (ArrowLeft)
        if (dx < 0) handleArrowRight();
        else handleArrowLeft();
      } else {
        // Vertical swipe: up = next step (ArrowDown), down = prev step (ArrowUp)
        if (dy < 0) handleArrowDown();
        else handleArrowUp();
      }
    },
    [handleArrowLeft, handleArrowRight, handleArrowUp, handleArrowDown],
  );

  if (!mounted) return null;

  return createPortal(
    <Dialog open={isOpen} onClose={onCancel} className="relative z-10">
      <DialogBackdrop
        transition
        className="fixed inset-0 bg-gray-900/75 transition-opacity data-closed:opacity-0 data-enter:duration-300 data-enter:ease-out data-leave:duration-200 data-leave:ease-in"
      />
      <div className="fixed inset-0 z-10 w-screen overflow-y-auto">
        <div className="flex min-h-full items-center justify-center p-0 sm:p-4 text-center">
          <DialogPanel
            transition
            onTouchStart={onTouchStart}
            onTouchEnd={onTouchEnd}
            className="relative transform rounded-none sm:rounded-lg bg-gray-800 text-left shadow-xl transition-all data-closed:translate-y-4 data-closed:opacity-0 data-enter:duration-300 data-enter:ease-out data-leave:duration-200 data-leave:ease-in w-full sm:w-auto sm:max-w-[95%] sm:max-h-[95vh] data-closed:sm:translate-y-0 data-closed:sm:scale-95 flex flex-col overflow-hidden touch-pan-y"
          >
            <div className="relative overflow-hidden flex items-center justify-center">
              {displayedImgPath &&
                (isText(displayedImgPath) ? (
                  <div className="w-[640px] max-w-full sm:max-w-[95vw] max-h-[82vh] overflow-y-auto p-6 text-sm text-gray-100 whitespace-pre-wrap break-words text-left">
                    {sampleText ?? 'Loading…'}
                  </div>
                ) : isAudio(displayedImgPath) ? (
                  <div className="w-[500px] h-[500px] max-w-full sm:max-w-[95vw] max-h-[82vh]">
                    <AudioPlayer
                      src={`/api/img/${encodeFilePathForUrl(displayedImgPath)}`}
                      title={displayedImgPath.replace(/^.*[\\/]/, '')}
                      autoPlay
                    />
                  </div>
                ) : isVideo(displayedImgPath) ? (
                  <video
                    key={displayedImgPath}
                    src={`/api/img/${encodeFilePathForUrl(displayedImgPath)}`}
                    className="w-auto h-auto max-w-full sm:max-w-[95vw] max-h-[82vh] object-contain"
                    preload="none"
                    playsInline
                    loop
                    autoPlay
                    controls={true}
                    onPlay={() => setPlayingVideoPath(displayedImgPath)}
                    onPause={() => setPlayingVideoPath(null)}
                    onEnded={() => setPlayingVideoPath(null)}
                  />
                ) : (
                  <TransformWrapper
                    key={displayedImgPath}
                    initialScale={1}
                    minScale={1}
                    maxScale={6}
                    doubleClick={{ mode: 'toggle', step: 2 }}
                    wheel={{ step: 0.2 }}
                    panning={{ disabled: false, allowRightClickPan: false }}
                    onTransform={(_ref, state) => {
                      zoomedRef.current = state.scale > 1.01;
                    }}
                  >
                    <TransformComponent>
                      <div className="relative">
                        <img
                          src={`/api/img/${encodeFilePathForUrl(displayedImgPath)}`}
                          alt="Sample Image"
                          draggable={false}
                          className="w-auto h-auto max-w-full sm:max-w-[95vw] max-h-[82vh] object-contain select-none !pointer-events-auto"
                        />
                        {showBoxes && canShowBoxes && boundingBoxes && <BoundingBoxOverlay boxes={boundingBoxes} />}
                      </div>
                    </TransformComponent>
                  </TransformWrapper>
                ))}
              {showMetadata && imgPath && showingControlIdx === null && playingVideoPath !== displayedImgPath && (
                <SampleMetadataOverlay metadata={metadata} />
              )}
            </div>
            {identity && identitySample && (
              <IdentityStrip sample={identitySample} identity={identity} source={identitySource} />
            )}
            {/* # make full width */}
            <div className="bg-gray-950 text-sm flex justify-between items-center px-4 py-2">
              <div className="flex-1 relative h-10 min-w-0">
                {sampleItem?.prompt && (
                  <div className="absolute inset-0 grid place-items-center overflow-auto mr-4">
                    <div className="w-full">
                      <span className="text-gray-400 mr-1">Prompt:</span>
                      <span className="whitespace-pre-wrap break-words">{sampleItem.prompt}</span>
                    </div>
                  </div>
                )}
              </div>
              {controlImages.length > 0 && (
                <div key={imgPath} className="flex space-x-2 mr-4">
                  {showingControlIdx !== null &&
                    (isText(imgPath!) ? (
                      <div
                        className="h-12 w-12 flex items-center justify-center text-xs bg-black border-2 border-gray-700 hover:border-gray-500 rounded cursor-pointer"
                        onClick={() => setShowingControlIdx(null)}
                        title="Generated text"
                      >
                        Txt
                      </div>
                    ) : (
                      <img
                        src={thumbSrc(imgPath!)}
                        alt="Main"
                        className="max-h-12 max-w-12 object-contain bg-black border-2 border-gray-700 hover:border-gray-500 rounded cursor-pointer"
                        onClick={() => setShowingControlIdx(null)}
                        title="Main image"
                      />
                    ))}
                  {controlImages.map((ci, idx) => (
                    <img
                      key={idx}
                      src={thumbSrc(ci)}
                      alt={`Control ${idx + 1}`}
                      className={`max-h-12 max-w-12 object-contain bg-black border-2 rounded cursor-pointer ${
                        showingControlIdx === idx ? 'border-blue-500' : 'border-gray-700 hover:border-gray-500'
                      }`}
                      onClick={() => setShowingControlIdx(idx)}
                      title={`Control image ${idx + 1}`}
                    />
                  ))}
                </div>
              )}

              <div className="text-xs whitespace-nowrap">
                <span className="text-gray-400">Sample #:</span> {promptIdx >= 0 ? promptIdx + 1 : 'Unknown'}
              </div>
            </div>
            <div className="absolute top-2 right-2 flex items-center gap-2 z-20">
              {canShowBoxes && (
                <button
                  type="button"
                  onClick={() => setShowBoxes(v => !v)}
                  title={showBoxes ? 'Hide bounding boxes' : 'Show bounding boxes'}
                  className={classNames('bg-gray-900 rounded-full p-1 leading-[0px] hover:opacity-100', {
                    'opacity-100 text-blue-400': showBoxes,
                    'opacity-50': !showBoxes,
                  })}
                >
                  <SquareDashed />
                </button>
              )}
              <div className="bg-gray-900 rounded-full p-1 leading-[0px] opacity-50 hover:opacity-100">
                <Menu>
                  <MenuButton>
                    <Cog />
                  </MenuButton>
                  <MenuItems
                    anchor="bottom end"
                    className="bg-gray-900 border border-gray-700 rounded shadow-lg w-48 px-2 py-2 mt-1 z-50"
                  >
                    {imgPath && (isAudio(imgPath) || isText(imgPath)) && (
                      <MenuItem>
                        <a
                          className="cursor-pointer px-4 py-1 hover:bg-gray-800 rounded block"
                          href={`/api/img/${encodeFilePathForUrl(imgPath)}`}
                          download={imgPath.replace(/^.*[\\/]/, '')}
                        >
                          Download
                        </a>
                      </MenuItem>
                    )}
                    <MenuItem>
                      <div className="cursor-pointer px-4 py-1 hover:bg-gray-800 rounded" onClick={handleDelete}>
                        Delete Sample
                      </div>
                    </MenuItem>
                  </MenuItems>
                </Menu>
              </div>
            </div>
          </DialogPanel>
        </div>
      </div>
    </Dialog>,
    document.body,
  );
}
