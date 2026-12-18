//
// Multi-subject confirmation, extracted from IdentityEvalPanel: names + all
// proposed assignments as face-crop grids per subject (a lookalike
// false-accept auto-assigns with high confidence and would slip through a
// review-queue-only view), per-model confidence-margin chips (informative, not
// a filter), a move dropdown on every face and an image-level exclude for
// faces that should not be in any reference set.
//
// Confirmed mode shows the subject selector, an "Edit subjects" flow that
// re-runs discovery so the proposal regenerates with the overrides marked
// confirmed, and the review queue for faces that still need an owner.
import { useMemo, useState } from 'react';
import classNames from 'classnames';
import type { IdentityEvalApi, SubjectProposalFace } from '@/hooks/useIdentityEval';
import { effectiveFaceSubject, normalizeRefPath, subjectName } from '@/utils/identityEval';
import { openConfirm } from './ConfirmModal';
import { controlClass, FaceCropThumb } from './IdentityPanelSections';

const SUBJECT_REASON_LABEL: Record<string, string> = {
  low_confidence: 'low confidence',
  model_disagreement: 'models disagree',
  collision: 'same picture',
  no_anchors: 'no anchors',
};

// Per-model confidence margins over the runner-up subject (anchors carry no
// margin -- they defined the clusters). Shown per model, never merged into
// one number: informative, not a filter.
function faceMarginChips(face: SubjectProposalFace) {
  return Object.entries(face.per_model ?? {}).map(([model, m]) => {
    if (m.margin == null) return null;
    const short = model === 'arcface' ? 'A' : model === 'sface' ? 'S' : model;
    const name = model === 'arcface' ? 'ArcFace' : model === 'sface' ? 'SFace' : model;
    return (
      <span
        key={model}
        className="rounded border border-gray-300 px-1 text-[9px] tabular-nums text-gray-500 dark:border-gray-600 dark:text-gray-400"
        title={`${name} confidence margin over the runner-up subject: ${m.margin.toFixed(3)} — informative, not a filter`}
      >
        {short} {m.margin.toFixed(3)}
      </span>
    );
  });
}

export default function SubjectsSection({ identity }: { identity: IdentityEvalApi }) {
  const proposal = identity.subjectsProposal;
  const selection = identity.selection;
  const [names, setNames] = useState<Record<number, string>>({});
  // confirmed mode shows the selector; "Edit subjects" re-opens the
  // confirmation view and re-runs discovery so the proposal regenerates
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const confirmed = identity.subjectsConfirmed;
  const subjects = useMemo(() => {
    if (confirmed && !editing) return identity.confirmedSubjects;
    const proposed = proposal?.subjects ?? [];
    // a regenerated proposal with fewer than two subjects must not make a
    // confirmed section vanish -- fall back to the confirmed list (and
    // confirmSubjects is handed this list, so saving it cannot shrink the
    // partition behind the user's back)
    if (proposed.length >= 2 || !confirmed) return proposed;
    return identity.confirmedSubjects;
  }, [confirmed, editing, identity.confirmedSubjects, proposal]);

  // face-crop lookup: proposal face (key, face_index) -> image path + bbox.
  // Training keys are the canonical path form, external keys the content
  // name -- the same contract the selection entries use.
  const faceCrop = useMemo(() => {
    const map = new Map<string, { path: string; bbox: number[] }>();
    for (const image of identity.refs?.training?.images ?? []) {
      const key = normalizeRefPath(image.path);
      for (const face of image.faces) map.set(`${key}#${face.index}`, { path: image.path, bbox: face.bbox });
    }
    for (const image of identity.refs?.external?.images ?? []) {
      for (const face of image.faces) map.set(`${image.name}#${face.index}`, { path: image.path, bbox: face.bbox });
    }
    return map;
  }, [identity.refs]);

  // effective assignments: selection face_subjects overrides win over the
  // proposal (client-side merge; the proposal only regenerates on discovery),
  // and faces excluded since the proposal was written are hidden
  const faces = useMemo(
    () =>
      (proposal?.faces ?? [])
        .map(face => ({ face, effective: effectiveFaceSubject(face, selection) }))
        .filter(({ effective }) => !effective.excluded),
    [proposal, selection],
  );
  // In the confirmation view a face whose subject is not among the displayed
  // ones (the confirmed-list fallback) joins the queue: every face must be
  // visible there, and no group would render it.
  const shownIds = new Set(subjects.map(s => s.id));
  const reviewFaces = faces.filter(
    ({ effective }) => effective.subject == null || ((editing || !confirmed) && !shownIds.has(effective.subject)),
  );

  // display names: a typed name wins, then the displayed list, then the
  // confirmed one (the proposal drops names while it regenerates), then the id
  const nameFor = (id: number): string => {
    const typed = names[id];
    if (typed != null && typed.trim() !== '') return typed.trim();
    return subjectName(subjects, id) ?? subjectName(identity.confirmedSubjects, id) ?? `Subject ${id}`;
  };
  const nameValue = (s: { id: number; name?: string | null }): string =>
    names[s.id] ?? subjectName(subjects, s.id) ?? subjectName(identity.confirmedSubjects, s.id) ?? '';

  const sourceOf = (face: SubjectProposalFace): 'training' | 'external' => (face.source === 'external' ? 'external' : 'training');
  const moveFace = (face: SubjectProposalFace, subjectId: number) => {
    void identity.assignFaceSubject(face.key, face.face_index, subjectId, sourceOf(face));
  };
  // back to the proposal's own assignment (drops the override). A 'confirmed'
  // face had its override baked into the proposal by the last discovery, so
  // the proposal must regenerate before there is an assignment to go back to.
  const resetFace = async (face: SubjectProposalFace) => {
    await identity.clearFaceSubject(face.key, face.face_index, sourceOf(face));
    if (face.status === 'confirmed') await identity.loadRefs(true);
  };
  // image-level exclusion (the selection schema has no per-face exclude);
  // reversible via the References section checkbox. saveRefEntry keeps this
  // image's face_subjects overrides, so re-including it restores them.
  const excludeFace = (face: SubjectProposalFace) => {
    void identity.saveRefEntry(sourceOf(face), face.key, { excluded: true });
  };

  // Confirm the list this view is showing (never the proposal behind it) and
  // keep the editor open when the save fails or is declined.
  const save = async () => {
    setSaving(true);
    const ok = await identity.confirmSubjects(names, subjects);
    setSaving(false);
    if (ok) {
      setEditing(false);
      setNames({});
    }
  };
  const handleConfirm = () => {
    // compare ids, not counts: a re-discovery can swap one subject for another
    const dropped = identity.confirmedSubjects.filter(c => !shownIds.has(c.id));
    if (dropped.length > 0) {
      openConfirm({
        title: 'Replace the confirmed subjects?',
        message:
          `Discovery no longer proposes ${dropped.map(c => nameFor(c.id)).join(', ')}. ` +
          `Saving replaces the confirmed partition, and the next run scores ${subjects.length} subjects.`,
        type: 'warning',
        confirmText: 'Replace',
        onConfirm: () => void save(),
      });
      return;
    }
    void save();
  };

  // One subject is the normal case: subjects mode would only drop the
  // unassigned faces from the reference set, so offer nothing.
  if (subjects.length < 2) return null;

  const faceCard = ({ face, effective }: { face: SubjectProposalFace; effective: { subject: number | null; overridden: boolean } }) => {
    const crop = faceCrop.get(`${face.key}#${face.face_index}`);
    const label = `${face.key.split(/[\\/]/).pop()} #${face.face_index}`;
    return (
      <div key={`${face.key}#${face.face_index}`} className="flex w-20 flex-col items-center gap-0.5">
        {crop ? (
          <FaceCropThumb src={crop.path} bbox={crop.bbox} size={64} />
        ) : (
          <div className="flex h-16 w-16 items-center justify-center rounded border border-dashed border-gray-300 text-[9px] text-gray-400 dark:border-gray-600">
            no crop
          </div>
        )}
        <span className="max-w-full truncate text-[9px] text-gray-500 dark:text-gray-400" title={face.key}>
          {label}
        </span>
        {faceMarginChips(face)}
        <select
          aria-label={`Move ${label} to another subject`}
          title="Move this face to another subject — saves immediately"
          className={classNames(controlClass, 'w-full px-0.5 py-0 text-[9px]')}
          value={effective.subject ?? ''}
          onChange={e => {
            const value = e.target.value;
            if (value === '') return;
            if (value === 'proposal') {
              void resetFace(face);
              return;
            }
            moveFace(face, Number(value));
          }}
        >
          {effective.subject == null && <option value="">assign…</option>}
          {(effective.overridden || face.status === 'confirmed') && <option value="proposal">reset to proposal</option>}
          {subjects.map(s => (
            <option key={s.id} value={s.id}>
              {nameFor(s.id)}
            </option>
          ))}
        </select>
      </div>
    );
  };

  const subjectGroup = (s: { id: number; name?: string | null; anchor_count?: number }, groupFaces: typeof faces) => (
    <div key={s.id} className="space-y-1">
      <label className="flex items-center gap-2 text-xs">
        <span className="w-28 shrink-0 truncate text-gray-600 dark:text-gray-300" title={nameFor(s.id)}>
          {nameFor(s.id)}{' '}
          <span className="text-[10px] text-gray-400">
            ({groupFaces.length} face{groupFaces.length === 1 ? '' : 's'}
            {s.anchor_count != null ? ` · ${s.anchor_count} anchors` : ''})
          </span>
        </span>
        <input
          value={nameValue(s)}
          onChange={e => setNames(prev => ({ ...prev, [s.id]: e.target.value }))}
          placeholder="name (optional)"
          aria-label={`Name for subject ${s.id}`}
          className={classNames(controlClass, 'min-w-0 flex-1')}
        />
      </label>
      {groupFaces.length > 0 ? (
        <div className="flex flex-wrap gap-1">{groupFaces.map(faceCard)}</div>
      ) : (
        <p className="text-[10px] text-gray-400 dark:text-gray-500">no faces assigned</p>
      )}
    </div>
  );

  const queue =
    reviewFaces.length > 0 ? (
      <div className="space-y-1 text-[11px]">
        <div className="text-gray-500 dark:text-gray-400">
          Review queue: {reviewFaces.length} face{reviewFaces.length === 1 ? '' : 's'} need an owner (unassigned faces stay out of the reference sets):
        </div>
        <ul className="max-h-40 space-y-0.5 overflow-y-auto">
          {reviewFaces.map(({ face }) => {
            const crop = faceCrop.get(`${face.key}#${face.face_index}`);
            const label = `${face.key.split(/[\\/]/).pop()} #${face.face_index}`;
            return (
              <li key={`${face.key}#${face.face_index}`} className="flex items-center gap-1.5">
                {crop && <FaceCropThumb src={crop.path} bbox={crop.bbox} size={28} />}
                <span className="min-w-0 flex-1 truncate" title={face.key}>
                  {label}
                </span>
                <span className="shrink-0 text-[10px] text-amber-600 dark:text-amber-400">
                  {face.reasons.map(reason => SUBJECT_REASON_LABEL[reason] ?? reason).join(', ')}
                </span>
                <select
                  aria-label={`Assign ${label}`}
                  className={classNames(controlClass, 'shrink-0 px-1 py-0.5 text-[10px]')}
                  value=""
                  onChange={e => {
                    const value = e.target.value;
                    if (value === '') return;
                    moveFace(face, Number(value));
                  }}
                >
                  <option value="">assign…</option>
                  {subjects.map(s => (
                    <option key={s.id} value={s.id}>
                      {nameFor(s.id)}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  aria-label={`Exclude ${face.key.split(/[\\/]/).pop()} (all its faces) from the reference sets`}
                  title="Exclude this image (all its faces) from the reference sets — reversible via the References section checkbox"
                  className={classNames(controlClass, 'shrink-0 px-1 py-0.5 text-[10px]')}
                  onClick={() => excludeFace(face)}
                >
                  exclude
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    ) : null;

  const notes =
    proposal && proposal.notes.length > 0 ? (
      proposal.notes.length <= 4 ? (
        <ul className="list-disc space-y-0.5 pl-4 text-[10px] text-gray-500 dark:text-gray-400">
          {proposal.notes.map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      ) : (
        <details className="text-[10px] text-gray-500 dark:text-gray-400">
          <summary className="cursor-pointer select-none">{proposal.notes.length} proposal notes</summary>
          <ul className="mt-0.5 list-disc space-y-0.5 pl-4">
            {proposal.notes.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
        </details>
      )
    ) : null;

  if (confirmed && !editing) {
    return (
      <div className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold">Subject</span>
          <div className="flex overflow-hidden rounded border border-gray-300 text-xs dark:border-gray-600">
            {subjects.map(s => (
              <button
                key={s.id}
                type="button"
                onClick={() => identity.setSubject(s.id)}
                aria-pressed={identity.subject === s.id}
                className={classNames(
                  'px-2 py-1',
                  identity.subject === s.id
                    ? 'bg-blue-500 text-white'
                    : 'bg-white text-gray-700 hover:bg-gray-100 dark:bg-gray-900 dark:text-gray-300 dark:hover:bg-gray-800',
                )}
              >
                {nameFor(s.id)}
              </button>
            ))}
          </div>
          <button
            type="button"
            className={classNames(controlClass, 'ml-auto shrink-0 px-1.5 py-0.5 text-[10px]')}
            title="Re-open the confirmation view to move faces or rename subjects (re-runs discovery)"
            disabled={identity.loading}
            onClick={() => {
              setEditing(true);
              void identity.loadRefs(true);
            }}
          >
            Edit subjects
          </button>
        </div>
        <div className="text-[10px] text-gray-500 dark:text-gray-400">scores, checkpoints and leakage are per subject</div>
        {queue}
      </div>
    );
  }

  if (!proposal) return null;

  const assignedCount = faces.length - reviewFaces.length;
  return (
    <div className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
      <div className="flex items-center gap-2">
        <span className="text-xs font-semibold">Subjects</span>
        <span className="text-[10px] text-gray-500 dark:text-gray-400">
          {subjects.length} proposed · {proposal.counts.anchors ?? 0} anchored · {assignedCount} assigned · {reviewFaces.length} need review
        </span>
      </div>
      {subjects.map(s => subjectGroup(s, faces.filter(({ effective }) => effective.subject === s.id)))}
      {queue}
      {notes}
      <div className="flex items-center gap-2">
        <button
          type="button"
          className={classNames(controlClass, 'px-2 py-1 text-xs')}
          disabled={identity.loading || saving}
          onClick={handleConfirm}
        >
          {confirmed ? 'Save & finish editing' : `Confirm ${subjects.length} subjects`}
        </button>
        {confirmed && (
          <button
            type="button"
            className={classNames(controlClass, 'px-2 py-1 text-xs')}
            onClick={() => {
              setEditing(false);
              setNames({});
            }}
          >
            Cancel
          </button>
        )}
      </div>
      <div className="text-[10px] text-gray-500 dark:text-gray-400">
        {confirmed
          ? 'Face moves save immediately; names save with “Save & finish”. Re-run Evaluate afterwards to score the corrected partition.'
          : 'Confirmation activates per-subject scoring; re-run Evaluate afterwards. Unassigned faces stay out of the reference sets.'}
      </div>
    </div>
  );
}
