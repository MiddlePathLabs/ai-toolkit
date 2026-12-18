"""Identity-eval worker CLI (fork-only feature).

A thin CLI over ``toolkit.identity_eval``. The UI routes spawn this script
(never a shell) and read two streams:

- stdout: JSON-lines progress ``{"type": "progress"|"warning"|"done"|"error", ...}``
- final stdout line: JSON result payload

All state lives under ``output/<job>/identity_eval/``; partial results stay
valid if the process is killed (cancel = kill, no graceful shutdown needed).

Usage:
  python ui_scripts/identity_eval.py --command refs   --job-name NAME --output-root DIR [...]
  python ui_scripts/identity_eval.py --command run    --job-name NAME --output-root DIR \
      --sources training,external --args-file run_args.json
  python ui_scripts/identity_eval.py --command compare --job-name NAME --output-root DIR [--db PATH]

``compare`` (Phase 2b) is pure post-processing over results.json: no face
models load, so it is safe at any time (also during training). It writes
``checkpoint_report.json`` next to results.json and prints a result summary.
"""

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault('HF_HUB_OFFLINE', '1')


def emit(payload: dict) -> None:
    print(json.dumps(payload), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Identity evaluation worker')
    parser.add_argument('--command', choices=['refs', 'run', 'compare'], required=True)
    parser.add_argument('--job-name', required=True)
    parser.add_argument('--output-root', required=True, help='training/output root')
    parser.add_argument('--models-dir', default=os.path.join(REPO_ROOT, 'models', 'face'))
    parser.add_argument('--device-mode', choices=['auto', 'gpu', 'cpu'], default='auto')
    parser.add_argument('--db', default=os.path.join(REPO_ROOT, 'aitk_db.db'), help='toolkit SQLite DB path')
    parser.add_argument('--sources', default='training', help='comma-separated: training,external')
    parser.add_argument('--args-file', default=None, help='JSON file: {"samples": [paths]} for run')
    parser.add_argument('--video-frames', type=int, default=5, help='evenly spaced frames scored per video sample')
    parser.add_argument('--subject', type=int, default=None, help='subjects mode: build the report for one subject id')
    return parser


def main() -> int:
    args = build_parser().parse_args()
    from toolkit.identity_eval import IdentityEvalRunner

    runner = IdentityEvalRunner(
        job_name=args.job_name,
        output_root=args.output_root,
        models_dir=args.models_dir,
        device_mode=args.device_mode,
        db_path=args.db,
        emit=emit,
        video_frames=args.video_frames,
    )
    try:
        if args.command == 'refs':
            document = runner.discover_refs()
            emit({'type': 'result', 'command': 'refs', 'refs': _summarize_refs(document)})
            return 0
        if args.command == 'compare':
            from toolkit.identity_eval import checkpoint_compare
            from toolkit.identity_eval import refs as refs_mod
            from toolkit.identity_eval import subjects as subjects_mod

            results = checkpoint_compare_json(args.output_root, args.job_name)
            if results is None:
                emit({'type': 'error', 'command': 'compare', 'message': 'no results.json found; run an evaluation first'})
                return 1
            picks = refs_mod.load_selection(refs_mod.selection_path(runner.identity_dir)).get('sample_picks', {})
            report_results = results
            subject_id = args.subject
            if subject_id is not None:
                if not results.get('subjects_mode'):
                    emit({'type': 'error', 'command': 'compare', 'message': 'results are not subjects-mode; re-run the evaluation after confirming subjects'})
                    return 1
                report_results = subjects_mod.subject_view(results, subject_id, picks)
            elif results.get('subjects_mode'):
                # a v5 document has no pooled numbers to report: posting it
                # through the single-subject builder would read per-subject
                # scores as {mean, max} and write a report full of nulls
                emit({'type': 'error', 'command': 'compare', 'message': 'results are subjects-mode; pass --subject N to build a per-subject report'})
                return 1
            prompt_texts = checkpoint_compare.extract_prompt_texts(runner.load_job_config())
            report = checkpoint_compare.build_checkpoint_report(
                report_results,
                checkpoint_compare.load_categories(runner.identity_dir),
                prompt_texts,
                checkpoint_compare.convergence_summary(runner.job_dir),
                picks=picks,
                subject_id=subject_id,
            )
            report_name = 'checkpoint_report.json' if subject_id is None else f'checkpoint_report.subject{subject_id}.json'
            report_path = os.path.join(runner.identity_dir, report_name)
            with open(report_path + '.tmp', 'w', encoding='utf-8') as handle:
                json.dump(report, handle)
            os.replace(report_path + '.tmp', report_path)
            emit(
                {
                    'type': 'result',
                    'command': 'compare',
                    'report_path': report_path,
                    'subject': subject_id,
                    'steps': len(report['steps']),
                    'pairs': len(report['pairs']),
                    'models': report['models'],
                    'sources': report['sources'],
                }
            )
            return 0
        samples = []
        if args.args_file:
            with open(args.args_file, 'r', encoding='utf-8') as handle:
                payload = json.load(handle)
            samples = [str(p) for p in payload.get('samples', []) if isinstance(p, str)]
        sources = [s.strip() for s in args.sources.split(',') if s.strip() in ('training', 'external')]
        results = runner.run(samples, sources)
        emit(
            {
                'type': 'result',
                'command': 'run',
                'completed': results['completed'],
                'samples': len(results['samples']),
                'refsets': results['refsets'],
            }
        )
        return 0
    except Exception as e:  # noqa: BLE001 -- worker reports errors as JSON, not tracebacks
        emit({'type': 'error', 'command': args.command, 'message': str(e)})
        # also land the error in progress.json so /status (and the panel)
        # can show WHY the worker died instead of silently going idle
        try:
            runner._write_progress(
                {'phase': 'samples', 'done': 0, 'total': 0, 'running': False, 'error': str(e)[:500]}
            )
        except Exception:  # noqa: BLE001 -- best-effort surfacing only
            pass
        return 1


def _summarize_refs(document: dict) -> dict:
    counts = {}
    for source in ('training', 'external'):
        images = document.get(source, {}).get('images', [])
        counts[source] = {
            'total': len(images),
            'ok': sum(1 for i in images if i['status'] == 'ok'),
            'needs_review': sum(1 for i in images if i['status'] == 'needs_review'),
            'no_face': sum(1 for i in images if i['status'] == 'no_face'),
            'error': sum(1 for i in images if i['status'] == 'error'),
        }
    return {'counts': counts, 'models': document.get('models')}


def checkpoint_compare_json(output_root: str, job_name: str):
    """results.json for a job, or None when no evaluation has run yet."""
    path = os.path.join(output_root, job_name, 'identity_eval', 'results.json')
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


if __name__ == '__main__':
    sys.exit(main())
