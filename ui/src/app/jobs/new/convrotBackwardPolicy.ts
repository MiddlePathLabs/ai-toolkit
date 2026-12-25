import type { ModelConfig } from '@/types';

type BackwardModel = Pick<
  ModelConfig,
  'arch' | 'quantize' | 'qtype' | 'convrot8_backend' | 'convrot8_backward' | 'compile'
>;

export const isKrea2 = (arch: string | null | undefined): boolean => (arch ?? '').split(':')[0] === 'krea2';

// Why the fast int8 backward can't be used, or null when it can. Mirrors the
// checks in ModelConfig (toolkit/config_modules.py), which refuse the job.
export function getInt8BackwardBlockReason(model: BackwardModel): string | null {
  if (!isKrea2(model.arch)) return 'Only Krea 2 supports the int8 backward.';
  if (!model.quantize || model.qtype !== 'convrot8') {
    return 'Set Transformer to "8bit convrot" to use the fast int8 backward.';
  }
  if ((model.convrot8_backend ?? 'native') !== 'native') {
    return 'The fast int8 backward needs convrot8_backend: native.';
  }
  return null;
}

// The value to keep after the model or its quantization changed: a mode the
// new settings can't run would only make the job fail at startup.
export function keepSupportedBackward(model: BackwardModel): ModelConfig['convrot8_backward'] {
  return getInt8BackwardBlockReason(model) === null ? model.convrot8_backward : undefined;
}

export function getBackwardOptions(current: ModelConfig['convrot8_backward']) {
  const options = [
    { value: 'native', label: 'Native (default)' },
    { value: 'w8a8_cuda', label: 'Fast int8 (beta)' },
  ];
  // the older mode is not offered, only shown for configs that already use it
  if (current === 'w8a8') options.push({ value: 'w8a8', label: 'Old int8 (avoid)' });
  return options;
}

export function getBackwardWarning(model: BackwardModel): string | null {
  if (model.convrot8_backward !== 'w8a8') return null;
  return model.compile
    ? 'The old w8a8 mode does not work with Compile Model. Switch to Fast int8.'
    : 'The old w8a8 mode has large gradient errors on real data. Switch to Fast int8.';
}
