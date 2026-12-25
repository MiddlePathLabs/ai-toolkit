import React from 'react';
import { ConfigDoc } from '@/types';
import { IoFlaskSharp } from 'react-icons/io5';

const docs: { [key: string]: ConfigDoc } = {
  'config.name': {
    title: 'Training Name',
    description: (
      <>
        The name of the training job. This name will be used to identify the job in the system and will the the filename
        of the final model. It must be unique and can only contain alphanumeric characters, underscores, and dashes. No
        spaces or special characters are allowed.
      </>
    ),
  },
  gpuids: {
    title: 'GPU ID',
    description: (
      <>
        This is the GPU that will be used for training. Only one GPU can be used per job at a time via the UI currently.
        However, you can start multiple jobs in parallel, each using a different GPU.
      </>
    ),
  },
  'config.process[0].companion.gpu': {
    title: 'Second GPU',
    description: (
      <>
        Give this job a second GPU. The job starts an extra process on that GPU and stops it when the job ends. While
        the job runs, the queue treats the second GPU as busy, so no other job starts on it.
      </>
    ),
  },
  'config.process[0].companion.mode': {
    title: 'Use second GPU for',
    description: (
      <>
        <b>Training helper</b>: the second GPU trains part of every round and the two halves are merged (training
        share), so the run finishes sooner. Requires batch size 1, no gradient accumulation, EMA off and no
        regularization datasets. Results are close to a single-GPU run but not identical.
        <br />
        <br />
        <b>Previews</b>: the second GPU renders every sample round, so training never pauses to sample. It needs a
        LoRA/LoKr and enough memory to hold the model for inference.
        <br />
        <br />
        <b>Helper + previews</b>: the helper trains its share and also renders the sample rounds between its own
        steps. In the round where it renders it trains fewer items, so the main GPU keeps working. This saves less
        sampling time than Previews mode, but the job also gets the helper's training speed-up.
      </>
    ),
  },
  'config.process[0].companion.preview_qtype': {
    title: 'Preview quantization',
    description: (
      <>
        The transformer quantization the second GPU uses to render previews. Pick a smaller type when the model fits the
        training GPU but not the second one, for example <code>8bit convrot</code> while training unquantized. Training
        and saved checkpoints are not affected; previews can look slightly different from a full-precision render. The
        text encoder keeps its training setting.
      </>
    ),
  },
  'config.process[0].companion.frac': {
    title: 'Helper share',
    description: (
      <>
        The starting fraction of each round the helper trains. From round two the split adapts to the measured speed of
        both GPUs, so the slower card gets less. Steps still counts the main GPU's steps: with a 50% share, each step
        trains about two images in total, so roughly halve Steps to train the same amount as a single-GPU run.
      </>
    ),
  },
  'config.process[0].trigger_word': {
    title: 'Trigger Word',
    description: (
      <>
        Optional: This will be the word or token used to trigger your concept or character.
        <br />
        <br />
        When using a trigger word, If your captions do not contain the trigger word, it will be added automatically the
        beginning of the caption. If you do not have captions, the caption will become just the trigger word. If you
        want to have variable trigger words in your captions to put it in different spots, you can use the{' '}
        <code>{'[trigger]'}</code> or <code>{'<trigger>'}</code> placeholder (any letter case) in your captions. This will be automatically replaced with your trigger
        word.
        <br />
        <br />
        Trigger words will not automatically be added to your test prompts, so you will need to either add your trigger
        word manually or use the
        <code>{'[trigger]'}</code> or <code>{'<trigger>'}</code> placeholder in your test prompts as well.
      </>
    ),
  },
  'config.process[0].model.name_or_path': {
    title: 'Name or Path',
    description: (
      <>
        The name of a diffusers repo on Huggingface or the local path to the base model you want to train from. The
        folder needs to be in diffusers format for most models. For some models, such as SDXL and SD1, you can put the
        path to an all in one safetensors checkpoint here.
      </>
    ),
  },
  'config.process[0].model.arch': {
    title: 'Model Architecture',
    summary: 'Selects a presentation recipe; the Python admission result remains authoritative.',
    description: (
      <>
        Model cards provide defaults and help text only. A model suffix such as <code>krea2:turbo</code> or
        <code>krea2:o_edit</code> identifies a recipe role, not a filename guess. Existing values from a previous
        model stay visible in the conflict summary until you explicitly remove them.
      </>
    ),
  },
  'datasets.control_path': {
    title: 'Control Dataset',
    description: (
      <>
        The control dataset needs to have files that match the filenames of your training dataset. They should be
        matching file pairs. These images are fed as control/input images during training. The control images will be
        resized to match the training images.
      </>
    ),
  },
  'datasets.multi_control_paths': {
    title: 'Multi Control Dataset',
    description: (
      <>
        The control dataset needs to have files that match the filenames of your training dataset. They should be
        matching file pairs. These images are fed as control/input images during training.
        <br />
        <br />
        For multi control datasets, the controls will all be applied in the order they are listed. If the model does not
        require the images to be the same aspect ratios, such as with Qwen/Qwen-Image-Edit-2509, then the control images
        do not need to match the aspect size or aspect ratio of the target image and they will be automatically resized
        to the ideal resolutions for the model / target images.
      </>
    ),
  },
  'datasets.num_frames': {
    title: 'Number of Frames',
    description: (
      <>
        This sets the number of frames to shrink videos to for a video dataset. If this dataset is images, set this to 1
        for one frame. If your dataset is only videos, frames will be extracted evenly spaced from the videos in the
        dataset.
        <br />
        <br />
        It is best to trim your videos to the proper length before training. Wan is 16 frames a second. Doing 81 frames
        will result in a 5 second video. So you would want all of your videos trimmed to around 5 seconds for best
        results.
        <br />
        <br />
        Example: Setting this to 81 and having 2 videos in your dataset, one is 2 seconds and one is 90 seconds long,
        will result in 81 evenly spaced frames for each video making the 2 second video appear slow and the 90second
        video appear very fast.
      </>
    ),
  },
  'datasets.do_i2v': {
    title: 'Do I2V',
    description: (
      <>
        For video models that can handle both I2V (Image to Video) and T2V (Text to Video), this option sets this
        dataset to be trained as an I2V dataset. This means that the first frame will be extracted from the video and
        used as the start image for the video. If this option is not set, the dataset will be treated as a T2V dataset.
      </>
    ),
  },
  'datasets.do_audio': {
    title: 'Do Audio',
    description: (
      <>
        For audio-capable video models this loads soundtrack data and aligns it to the target sequence. For MiniMax-H3,
        <code>audio_present</code> is a data fact separate from this supervision policy: absent rows use encoded silence
        as context and remain in the joint batch denominator, but contribute no audio loss. Keep H3 targets at 24 fps,
        32 kHz stereo, and the admitted 17n+5 frame/hop grid; out-of-grid or unsupported voice inputs are rejected.
      </>
    ),
  },
  'datasets.audio_normalize': {
    title: 'Audio Normalize',
    description: (
      <>
        When loading audio, this will normalize the audio volume to the max peaks. Useful if your dataset has varying
        audio volumes. Warning, do not use if you have clips with full silence you want to keep, as it will raise the
        volume of those clips.
      </>
    ),
  },
  'datasets.audio_preserve_pitch': {
    title: 'Audio Preserve Pitch',
    description: (
      <>
        When loading audio to match the number of frames requested, this option will preserve the pitch of the audio if
        the length does not match training target. It is recommended to have a dataset that matches your target length,
        as this option can add sound distortions.
      </>
    ),
  },
  'datasets.flip': {
    title: 'Flip X and Flip Y',
    description: (
      <>
        You can augment your dataset on the fly by flipping the x (horizontal) and/or y (vertical) axis. Flipping a
        single axis will effectively double your dataset. It will result it training on normal images, and the flipped
        versions of the images. This can be very helpful, but keep in mind it can also be destructive. There is no
        reason to train people upside down, and flipping a face can confuse the model as a person's right side does not
        look identical to their left side. For text, obviously flipping text is not a good idea.
        <br />
        <br />
        Control images for a dataset will also be flipped to match the images, so they will always match on the pixel
        level.
      </>
    ),
  },
  'train.per_image_adaptive_lr': {
    title: 'Per-Image Adaptive LR',
    description: (
      <>
        Tracks each dataset image's loss trend across successful update windows. In the default <code>loss</code> mode,
        the effective sample weight reaches the joint visual/audio objective once:
        <code>(1/B) * sum(w_i * (visual_i + audio_multiplier * audio_present_i * audio_i))</code>.
        Standalone voice has no visual term and absent soundtrack rows remain in the overall batch denominator.
        The experimental <code>lr</code> mode leaves loss terms unchanged and scales the whole optimizer update instead.
        Tune <code>audio_loss_multiplier</code> after this joint/voice semantics cutover; <code>num_repeats</code> changes
        sampling frequency and is not a loss multiplier. Needs a few evaluation windows of history before acting. The
        window auto-sizes to unique image count; on short runs lower the warmup if needed. Turning off both adaptive
        LR modes also removes the auto-recaption configuration.
      </>
    ),
  },
  'train.per_image_adaptive_lr_warmup_windows': {
    title: 'Adaptive LR Warmup',
    description: (
      <>
        How many evaluation windows of loss history to collect before throttling/boosting starts.
        Each window is auto-sized to roughly one pass over your unique images (resolution copies
        and repeats don't inflate it). Lower this (e.g. to 1) if the run is short enough that the
        default warmup would eat most of your step budget.
      </>
    ),
  },
  'train.per_image_adaptive_lr_stats_only': {
    title: 'Adaptive LR Stats Only',
    description: (
      <>
        Runs the per-image loss watcher in observation-only mode. The stuck / suspect / exhausted
        / healthy verdicts and per-resolution average loss lines still print each window, but no adaptive loss
        multiplier or optimizer-update scaling is applied. Useful for inspecting what the classifier would do on
        your dataset before committing to it. If auto-recaption is enabled, suggested captions are written as
        proposals by default and don&apos;t change the captions used for training. Untick Proposals Only to apply them
        live; that run is then no longer identical to training without the watcher. Stats Only wins if both modes are
        on.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption': {
    title: 'Auto-Recaption Stuck Images',
    description: (
      <>
        When adaptive LR confirms an image is stuck (high loss that isn't improving), it gets a new caption while
        training keeps running. The caption is written with <code>[trigger]</code>, which is replaced by your trigger
        word. After a new caption is applied, the image is judged from scratch. By default it gets up to two attempts,
        then keeps whichever caption fit best and is left alone. Original captions, including captions from JSON
        datasets, are recorded in <code>recaption_state.json</code> in the output folder. Existing sidecar caption
        files are also backed up as <code>&lt;caption file&gt;.orig</code>; JSON sources get a{' '}
        <code>&lt;source file&gt;.orig</code> snapshot of the entire JSON file, not a separate caption per image.
        To restore the original captions recorded in the state file, run{' '}
        <code>python -m toolkit.recaption revert &lt;output folder&gt;/recaption_state.json</code>. Cache Text Embeddings
        (including dataset-level caching) forces proposals only: the text encoder is unloaded and cannot encode new
        captions mid-run. Adaptive LR Stats Only defaults to proposals only, but you can untick it to apply captions
        live. By default, no recaptions start in the last 25% of the run.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption.prefer': {
    title: 'Recaption With',
    description: (
      <>
        <b>API endpoint first</b>: whenever an API Base URL is set, captions go through it, even if a spare GPU is
        available. Without one, a spare GPU is used. <b>Spare GPU first</b>: uses a GPU this job isn't training on
        (with enough free VRAM and no heavy load), and falls back to the endpoint. The spare-GPU captioner runs as its
        own process, loads when it's first needed, and shuts down after a few idle minutes. With neither available,
        stuck images are only logged.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption.api': {
    title: 'Recaption API Endpoint',
    description: (
      <>
        Any OpenAI-compatible chat completions server with vision (llama.cpp, vLLM, LM Studio, Ollama, or a hosted API).
        Same settings as the API captioner on the Captioning page. If the server needs a key, set the{' '}
        <code>AITK_CAPTION_API_KEY</code> environment variable before starting the UI. The key isn't stored in the job,
        because the job config is saved in the output folder and printed to the log.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption.gpu': {
    title: 'Spare-GPU Captioner Model',
    description: (
      <>
        The model the Qwen 3VL captioner loads on the spare GPU. Leave it blank to never use a spare GPU. Needs about
        20 GB of free VRAM on that card by default.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption.caption_prompt': {
    title: 'Recaption Prompt',
    description: (
      <>
        The base instruction sent to the captioner for a stuck image. Leave it blank to use the image preset the Auto
        Caption dialog offers for the model you are training: the MiniMax Image preset for MiniMax-H3 models, the
        General (image) prompt for everything else. Anything you type here replaces that preset. Text is always added
        after it: if the dataset has a
        trigger word, an instruction to call the subject <code>[trigger]</code>; with Differential Output Preservation
        on, an instruction not to also call it by the preservation class (DOP would turn &quot;[trigger], an adult
        woman&quot; into &quot;woman, an adult woman&quot;), and leftovers of that kind are removed from the result; from the second attempt on, the
        captions that already failed (your original included) with a request not to reuse their wording; and
        &quot;Output only the caption.&quot; The first attempt deliberately leaves your caption out: shown it, models
        copied it back nearly word for word. Those parts drive the retry loop and can&apos;t be turned off.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption.api.analyze_first': {
    title: 'Analyze Before Recaptioning',
    description: (
      <>
        Each recaption makes two requests to the API endpoint: one that examines the image attribute by attribute
        (camera height, which way the subject faces, light direction and quality, actual colors, small details), and
        one that writes the caption with those findings as facts it must agree with. In testing this fixed a turned
        head and side light that every plain caption described as &quot;frontal, soft even light&quot;. It takes about
        30–40 s per image instead of a few seconds, which suits recaption: it runs in the background on stuck images
        only. Same option as Analyze Before Captioning on the Captioning page. Applies to the API endpoint, not the
        spare-GPU captioner.
      </>
    ),
  },
  'train.per_image_adaptive_lr_recaption.proposals_only': {
    title: 'Proposals Only',
    description: (
      <>
        Writes each suggested caption next to the image as <code>.recaption_proposal.txt</code> and logs the old and new
        text, but doesn't change your captions or training. Cache Text Embeddings (including dataset-level caching)
        forces this behavior even when <code>proposals_only</code> is false in the job configuration. Under Adaptive LR
        Stats Only it is on by default; only an explicit <code>proposals_only: false</code> applies captions live, and
        such a run can only be resumed with the same setting.
      </>
    ),
  },
  'train.unload_text_encoder': {
    title: 'Unload Text Encoder',
    description: (
      <>
        Unloading text encoder will cache the trigger word and the sample prompts and unload the text encoder from the
        GPU. Captions in for the dataset will be ignored
      </>
    ),
  },
  'train.cache_text_embeddings': {
    title: 'Cache Text Embeddings',
    description: (
      <>
        <small>(experimental)</small>
        <br />
        Caching text embeddings will process and cache all the text embeddings from the text encoder to the disk. The
        text encoder will be unloaded from the GPU. This does not work with things that dynamically change the prompt
        such as trigger words, caption dropout, etc. Auto-recaption is forced to write proposals only while text
        embeddings are cached, including when caching is enabled on an individual dataset.
      </>
    ),
  },
  'model.multistage': {
    title: 'Stages to Train',
    description: (
      <>
        Some models have multi stage networks that are trained and used separately in the denoising process. Most
        common, is to have 2 stages. One for high noise and one for low noise. You can choose to train both stages at
        once or train them separately. If trained at the same time, The trainer will alternate between training each
        model every so many steps and will output 2 different LoRAs. If you choose to train only one stage, the trainer
        will only train that stage and output a single LoRA.
      </>
    ),
  },
  'train.switch_boundary_every': {
    title: 'Switch Boundary Every',
    description: (
      <>
        When training a model with multiple stages, this setting controls how often the trainer will switch between
        training each stage.
        <br />
        <br />
        For low vram settings, the model not being trained will be unloaded from the gpu to save memory. This takes some
        time to do, so it is recommended to alternate less often when using low vram. A setting like 10 or 20 is
        recommended for low vram settings.
        <br />
        <br />
        The swap happens at the batch level, meaning it will swap between a gradient accumulation steps. To train both
        stages in a single step, set them to switch every 1 step and set gradient accumulation to 2.
      </>
    ),
  },
  'train.force_first_sample': {
    title: 'Force First Sample',
    description: (
      <>
        This option will force the trainer to generate samples when it starts. The trainer will normally only generate a
        first sample when nothing has been trained yet, but will not do a first sample when resuming from an existing
        checkpoint. This option forces a first sample every time the trainer is started. This can be useful if you have
        changed sample prompts and want to see the new prompts right away.
      </>
    ),
  },
  'model.layer_offloading': {
    title: (
      <>
        Layer Offloading{' '}
        <span className="text-yellow-500">
          ( <IoFlaskSharp className="inline text-yellow-500" name="Experimental" /> Experimental)
        </span>
      </>
    ),
    description: (
      <>
        This is an experimental feature based on{' '}
        <a className="text-blue-500" href="https://github.com/lodestone-rock/RamTorch" target="_blank">
          RamTorch
        </a>
        . This feature is early and will have many updates and changes, so be aware it may not work consistently from
        one update to the next. It will also only work with certain models.
        <br />
        <br />
        Layer Offloading uses the CPU RAM instead of the GPU ram to hold most of the model weights. This allows training
        a much larger model on a smaller GPU, assuming you have enough CPU RAM. This is slower than training on pure GPU
        RAM, but CPU RAM is cheaper and upgradeable. You will still need GPU RAM to hold the optimizer states and LoRA
        weights, so a larger card is usually still needed.
        <br />
        <br />
        You can also select the percentage of the layers to offload. It is generally best to offload as few as possible
        (close to 0%) for best performance, but you can offload more if you need the memory.
      </>
    ),
  },
  'model.qie.match_target_res': {
    title: 'Match Target Res',
    description: (
      <>
        This setting will make the control images match the resolution of the target image. The official inference
        example for Qwen-Image-Edit-2509 feeds the control image is at 1MP resolution, no matter what size you are
        generating. Doing this makes training at lower res difficult because 1MP control images are fed in despite how
        large your target image is. Match Target Res will match the resolution of your target to feed in the control
        images allowing you to use less VRAM when training with smaller resolutions. You can still use different aspect
        ratios, the image will just be resizes to match the amount of pixels in the target image.
      </>
    ),
  },
  'train.diff_output_preservation': {
    title: 'Differential Output Preservation',
    description: (
      <>
        Differential Output Preservation (DOP) is a technique to help preserve class of the trained concept during
        training. For this, you must have a trigger word set to differentiate your concept from its class. For instance,
        You may be training a woman named Alice. Your trigger word may be "Alice". The class is "woman", since Alice is
        a woman. We want to teach the model to remember what it knows about the class "woman" while teaching it what is
        different about Alice. During training, the trainer will make a prediction with your LoRA bypassed and your
        trigger word in the prompt replaced with the class word. Making "photo of Alice" become "photo of woman". This
        prediction is called the prior prediction. Each step, we will do the normal training step, but also do another
        step with this prior prediction and the class prompt in order to teach our LoRA to preserve the knowledge of the
        class. This should not only improve the performance of your trained concept, but also allow you to do things
        like "Alice standing next to a woman" and not make both of the people look like Alice.
      </>
    ),
  },
  'train.blank_prompt_preservation': {
    title: 'Blank Prompt Preservation',
    description: (
      <>
        Blank Prompt Preservation (BPP) is a technique to help preserve the current models knowledge when unprompted.
        This will not only help the model become more flexible, but will also help the quality of your concept during
        inference, especially when a model uses CFG (Classifier Free Guidance) on inference. At each step during
        training, a prior prediction is made with a blank prompt and with the LoRA disabled. This prediction is then
        used as a target on an additional training step with a blank prompt, to preserve the model's knowledge when no
        prompt is given. This helps the model to not overfit to the prompt and retain its generalization capabilities.
      </>
    ),
  },
  'train.pool_datasets': {
    title: 'Pool Datasets',
    description: (
      <>
        Off by default. Only useful when you have numerous datasets.
        <br />
        <br />
        Normally every dataset is loaded as its own unit with its own buckets, so each batch is built from a single
        dataset and each dataset keeps its own loader threads. With many datasets this means batches never mix images
        from different folders and the number of loader threads grows with the dataset count.
        <br />
        <br />
        Pooling merges all of your datasets into one shared set of buckets. Images from different folders that land in
        the same bucket are mixed together in the same batch, and only one set of loader threads is used for the whole
        pool. Regularization datasets are pooled separately from your training datasets, never together.
        <br />
        <br />
        Each dataset keeps its own settings (captions, control images, repeats, flips, scale, resolution). Datasets whose
        settings would not collate into one batch (for example a different number of control images, video vs image,
        or different caching) are automatically kept in separate buckets within the pool. Datasets with different
        batch sizes are pooled separately, one pool per batch size.
      </>
    ),
  },
  'train.do_differential_guidance': {
    title: 'Differential Guidance',
    description: (
      <>
        Differential Guidance will amplify the difference of the model prediction and the target during training to make
        a new target. Differential Guidance Scale will be the multiplier for the difference. This is still experimental,
        but in my tests, it makes the model train faster, and learns details better in every scenario I have tried with
        it.
        <br />
        <br />
        The idea is that normal training inches closer to the target but never actually gets there, because it is
        limited by the learning rate. With differential guidance, we amplify the difference for a new target beyond the
        actual target, this would make the model learn to hit or overshoot the target instead of falling short.
        <br />
        <br />
        <img src="/imgs/diff_guidance.png" alt="Differential Guidance Diagram" className="max-w-full mx-auto" />
      </>
    ),
  },
  'train.do_signal_correction_noise': {
    title: 'Signal Correction Noise',
    description: (
      <>
        Signal Correction Noise mixes a scaled, inverted copy of the target latent into the training noise before
        adding it to the image. The goal is to force the model to produce a stronger, more decisive signal in its
        predictions.
        <br />
        <br />
        During normal training, the noisy input already contains part of the clean image, which lets the model lean on
        that existing signal rather than pushing hard toward the target. By subtracting a portion of the latent from
        the noise, the model has to work harder to recover the image and counter the inverted signal, resulting in
        stronger signal output at inference.
        <br />
        <br />
        The strength is automatically tapered by timestep so that it drops to zero at pure noise and never inverts the
        noisy input itself. Signal Correction Noise Scale controls how strong the effect is (default 0.1). Higher
        values push the model harder, but setting it too high can cause oversaturation or instability.
      </>
    ),
  },
  'train.gradient_checkpointing': {
    title: 'Gradient Checkpointing',
    description: (
      <>
        Enabled by default. Gradient Checkpointing dramatically reduces VRAM usage during training by discarding
        intermediate activations during the forward pass and recomputing them during the backward pass instead of
        keeping them all in GPU memory.
        <br />
        <br />
        The tradeoff is extra compute on every step, which makes training slower. If you have plenty of spare VRAM,
        turning this off can noticeably speed up training with identical results. If you run out of memory (OOM), leave
        it enabled.
      </>
    ),
  },
  'dataset.num_repeats': {
    title: 'Num Repeats',
    description: (
      <>
        Number of Repeats will allow you to repeate the items in a dataset multiple times. This is useful when you are
        using multiple datasets and want to balance the number of samples from each dataset. For instance, if you have a
        small dataset of 10 images and a large dataset of 100 images, you can set the small dataset to have 10 repeats
        to effectively make it 100 images, making the two datasets occour equally during training.
      </>
    ),
  },
  'train.audio_loss_multiplier': {
    title: 'Audio Loss Multiplier',
    description: (
      <>
        In a joint H3 batch, this multiplies each present item's audio term inside the explicit
        <code>(1/B)</code> sample-weighted objective. Missing soundtrack rows remain in the denominator but contribute no
        audio term; standalone voice has no video term. Dataset/sample weights and this multiplier interact, so retune
        audio after the visual-only-to-joint semantics cutover. A zero multiplier keeps real audio as context while
        disabling direct audio supervision; because H3 shares parameters, it does not freeze or preserve audio quality.
        Setting this too high can overfit and damage the model.
        <br />
        <br />
        MiniMax-H3 video-only training: keep <code>Do Audio</code> on and set this to 0. The model still sees each clip's
        real soundtrack as context. Turning <code>Do Audio</code> off instead uses encoded silence. H3 is single-stream:
        a video-only LoRA still changes weights used by audio, so check its audio.
      </>
    ),
  },
  'datasets.auto_recaption': {
    title: 'Auto Recaption',
    description: (
      <>
        Whether training-time auto recaption may rewrite this dataset&apos;s captions. It only shows while Auto
        Recaption is on in the training settings, and it is on for every dataset by default. Turn it off to keep a
        dataset&apos;s captions exactly as written (for example hand-written captions, or a regularization set):
        its images are still tracked by adaptive LR, but stuck ones are never sent to the captioner. You can turn it
        back on for a resumed run and those images become eligible again. Only photo datasets are recaptioned: a
        dataset with Do Audio on, or with more than 1 frame, is always left alone and the box is greyed out.
      </>
    ),
  },
  'datasets.auto_frame_count': {
    title: 'Auto Frame Count',
    description: (
      <>
        This will automatically determine the number of frames to use for each video in your dataset instead of relying
        on a fixed num_frames. This allows you to include videos of different lengths in the dataset, and each video
        will be processed without speeding up or slowing down. Be careful about adding long videos into your dataset, as
        they use up more VRAM. This currently will not work with a batch size greater than 1.
      </>
    ),
  },
  'model.model_kwargs.instruction': {
    title: 'LLM Prompt',
    description: (
      <>
        The instruction the model is asked for every training item, as the user turn of the chat. The item's caption
        file is the answer it learns to give. Use the same wording when running the trained LoRA, and it is also what
        samples use when their own prompt is left blank.
      </>
    ),
  },
  'model.model_kwargs.kv_cache': {
    title: 'KV Cache',
    description: (
      <>
        This will enable KV Cache for control images in a model that supports it. LoRAs trained with this on need to
        also be inferenced with it, and vice versa. This does not speed up or slow down training, but on inference, the
        control images only need to be processed once for the entire generation, vs being processed for every step.
        Which leads to a significant speedup on inference.
      </>
    ),
  },

  'train.weight_noise.enabled': {
    title: 'Weight Noising',
    description: (
      <>
        Adds Gaussian perturbations to LoRA parameter values after each optimizer step. This is disabled by default and
        affects LoRA adapter parameters only.
      </>
    ),
  },
  'train.weight_noise.mode': {
    title: 'Weight Noise Mode',
    description: (
      <>
        Relative mode scales sigma by each parameter's RMS, so zero-initialized LoRA-up weights receive effectively no
        noise until they learn something. Absolute mode applies the same sigma to every parameter.
      </>
    ),
  },
  'train.weight_noise.sigma': {
    title: 'Weight Noise Sigma',
    description: (
      <>
        The noise scale. The conservative starting value is 0.0125 (validated range 0.01–0.017); tune it only after
        comparing the logged noise norm with the clipped gradient norm on your model.
      </>
    ),
  },
  'train.weight_noise.bound_norm': {
    title: 'Bound Weight Norm',
    description: (
      <>
        Rescales each tensor back to its pre-noise norm after perturbation. This removes the radial norm growth from a
        long random walk while preserving the tangential change.
      </>
    ),
  },
  'train.weight_noise.log_every': {
    title: 'Weight Noise Metric Cadence',
    description: <>Set to 0 to disable weight-noise metrics, or log them every N optimizer steps.</>,
  },
  'train.gradient_noise.enabled': {
    title: 'Gradient Noising',
    description: (
      <>
        Adds Gaussian perturbations to clipped LoRA gradients immediately before the optimizer step. This is disabled
        by default and leaves untagged parameters unchanged.
      </>
    ),
  },
  'train.gradient_noise.mode': {
    title: 'Gradient Noise Mode',
    description: (
      <>
        Absolute mode uses a fixed sigma. Relative mode scales sigma by each gradient's RMS. Neelakantan mode starts at
        eta and anneals it with gamma as training progresses.
      </>
    ),
  },
  'train.gradient_noise.sigma': {
    title: 'Gradient Noise Sigma',
    description: <>The fixed or relative gradient-noise scale used by the selected mode.</>,
  },
  'train.gradient_noise.eta': {
    title: 'Gradient Noise Eta',
    description: <>The initial noise scale for Neelakantan annealing.</>,
  },
  'train.gradient_noise.gamma': {
    title: 'Gradient Noise Gamma',
    description: <>The decay exponent for Neelakantan gradient noise; larger values anneal more quickly.</>,
  },
  'train.gradient_noise.log_every': {
    title: 'Gradient Noise Metric Cadence',
    description: <>Set to 0 to disable gradient-noise metrics, or log them every N optimizer steps.</>,
  },
  'depth_consistency.loss_weight': {
    title: 'Depth Consistency',
    description: (
      <>
        Enables a Depth Anything V2 perceptor as a perceptual anchor. The anchor decodes the predicted clean latent
        through the VAE, runs DA2 to produce a depth map, and adds an SSI + multi-scale gradient loss against the cached
        ground-truth depth of the training image. Enable sets this weight to 0.001 (a starting value, not a performance
        claim); disable sets it to 0. There is no separate on/off flag. Depth keeps or moves the VAE back onto the GPU,
        so it removes the VAE-offload benefit of latent caching (caching still avoids repeated encodes).
      </>
    ),
  },
  'depth_consistency.model_id': {
    title: 'Depth Model',
    description: (
      <>
        The Depth Anything V2 perceptor used for the anchor. Loading is lazy: selecting the model here does not download
        it; enabling depth does. The Depth Anything V2 Hugging Face weights are published under
        CC-BY-NC-4.0 (see the{' '}
        <a
          className="text-blue-500"
          href="https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf"
          target="_blank"
        >
          DA2-Small model card
        </a>
        ). This is disclosure, not a substitute for the project license review.
      </>
    ),
  },
  'depth_consistency.input_size': {
    title: 'Input Size',
    description: (
      <>
        The square resolution DA2 receives. 518 is the shipped baseline. 1024 is an experimental preset for large-VRAM
        setups and is only promoted to a default with measured memory, throughput, and quality evidence.
      </>
    ),
  },
  'depth_consistency.loss_min_t': {
    title: 'Minimum Timestep',
    description: (
      <>
        The anchor loss only applies to training steps whose flow-matching timestep ratio is at least this value (0 to
        1). Raise it to skip the anchor at low-noise steps.
      </>
    ),
  },
  'depth_consistency.loss_max_t': {
    title: 'Maximum Timestep',
    description: (
      <>
        The anchor loss only applies to training steps whose flow-matching timestep ratio is at most this value (0 to
        1). Lower it to skip the anchor at high-noise steps. Must be greater than or equal to the minimum.
      </>
    ),
  },
  'depth_consistency.preview_every': {
    title: 'Preview Every',
    description: <>Write four-panel Krea depth preview tiles every N optimizer steps. Set to 0 to disable previews.</>,
  },
  'depth_consistency.ssi_weight': {
    title: 'SSI Weight',
    description: <>Weight of the scale-and-shift-invariant depth term in the anchor loss.</>,
  },
  'depth_consistency.grad_weight': {
    title: 'Gradient Weight',
    description: <>Weight of the multi-scale image-gradient depth term in the anchor loss.</>,
  },
  'depth_consistency.grad_scales': {
    title: 'Gradient Scales',
    description: <>Number of dyadic scales used by the multi-scale gradient depth term.</>,
  },
  'depth_consistency.pixel_blur_sigma': {
    title: 'Pixel Blur Sigma',
    description: (
      <>
        Optional Gaussian blur applied to the decoded pixels before DA2 runs. 0 disables it. Useful for reducing
        high-frequency decode artifacts before depth estimation.
      </>
    ),
  },
  'depth_consistency.grad_checkpoint': {
    title: 'Gradient Checkpointing',
    description: <>Runs DA2 with gradient checkpointing to lower activation memory at the cost of recomputation.</>,
  },
  'depth_consistency.preview_only': {
    title: 'Preview Only',
    description: (
      <>
        Loads the perceptor and writes previews, but never adds the anchor loss or suppresses diffusion. Useful for
        inspection. Preview evaluation runs without autograd and only at the configured Preview Every cadence within
        the timestep window.
        <br />
        <br />
        This disables depth training for every sample, even when Loss Weight or a dataset depth weight is above 0.
        This differs from the perceptual fork, where preview_only only added previews for zero-weight samples and
        weighted samples still trained. The config checker warns when Preview Only is combined with a positive
        depth weight.
      </>
    ),
  },
  'depth_consistency.preview_max_keep': {
    title: 'Preview Max Keep',
    description: <>Maximum number of preview tile sets to retain on disk; older sets are pruned.</>,
  },
  'train.loss_split': {
    title: 'Loss Split',
    description: (
      <>
        Controls whether the diffusion loss and the depth anchor loss are summed every step or applied on alternating
        steps. The three serialized states are distinct: Auto leaves the key absent; Sum (off) stores an explicit null;
        Alternate stores 'diffusion_depth'. The resolver precedence (sec. 4.1 Step 2) is, in order:
        <br />
        <br />
        1a. dataset value == 'sum' --&gt; None (per-dataset force off)
        <br />
        1b. dataset value set (not 'sum') --&gt; that value
        <br />
        2. global explicitly set --&gt; global value
        <br />
        3. autodetect (nothing set) --&gt; 'diffusion_depth' if depth weight &gt; 0 else None
        <br />
        <br />
        A per-dataset override always wins over the global setting. With Auto selected and depth disabled, the anchor
        contributes nothing. Batch size alone never changes which step parity is selected.
      </>
    ),
  },
  'datasets.depth_loss_weight': {
    title: 'Per-Dataset Depth Loss Weight',
    description: (
      <>
        Overrides the global depth loss weight for this dataset only. Leave empty to inherit the global value. A value
        greater than 0 activates the depth anchor for this dataset even when the global object is otherwise disabled.
      </>
    ),
  },
  'datasets.depth_loss_min_t': {
    title: 'Per-Dataset Min Timestep',
    description: <>Overrides the global minimum anchor timestep for this dataset only. Leave empty to inherit.</>,
  },
  'datasets.depth_loss_max_t': {
    title: 'Per-Dataset Max Timestep',
    description: <>Overrides the global maximum anchor timestep for this dataset only. Leave empty to inherit.</>,
  },
  'datasets.loss_split': {
    title: 'Per-Dataset Loss Split',
    description: (
      <>
        Overrides the global loss split for this dataset only. Auto inherits the global / autodetect result; Sum forces
        the anchor off for this dataset (the resolver maps 'sum' to None); Alternate forces diffusion/depth alternation.
      </>
    ),
  },
  'normal_id.loss_weight': {
    title: 'Surface-Normal Anchor',
    description: (
      <>
        Enables a frozen Sapiens 0.3B surface-normal perceptor as a perceptual anchor. The anchor decodes the predicted
        clean latent through the VAE, runs Sapiens to produce a per-pixel unit normal map, and adds a cosine + L1 loss
        against the cached ground-truth normals of the training image. Enable sets this weight to 0.01 (a starting value,
        not a performance claim); disable sets it to 0. There is no separate on/off flag. The Sapiens weights download
        lazily the first time normal loss is enabled. Unlike depth, the normal anchor does not participate in the
        diffusion/depth loss-split alternation -- it fires every step within its timestep window. Like depth it decodes
        x0 under gradient, so Low VRAM is disabled while normal is active.
      </>
    ),
  },
  'normal_id.loss_min_t': {
    title: 'Minimum Timestep',
    description: (
      <>
        The normal anchor only applies to training steps whose flow-matching timestep ratio is at least this value
        (0 to 1). Defaults to 0.4 so the anchor skips the low-noise steps where surface detail is already determined.
      </>
    ),
  },
  'normal_id.loss_max_t': {
    title: 'Maximum Timestep',
    description: (
      <>
        The normal anchor only applies to training steps whose flow-matching timestep ratio is at most this value
        (0 to 1). Defaults to 0.8. Must be greater than or equal to the minimum.
      </>
    ),
  },
  'normal_id.preview_every': {
    title: 'Preview Every',
    description: (
      <>
        Every N normal-active steps, write a four-panel preview tile (GT RGB | GT normal | predicted RGB | predicted
        normal) to the normal_previews folder. Set to 0 to disable. Previews are taken from the training-merged base
        (Krea 2 Turbo merges its training adapter at +1.0 for training), so they may differ from final samples.
      </>
    ),
  },
  'datasets.normal_loss_weight': {
    title: 'Per-Dataset Normal Loss Weight',
    description: (
      <>
        Overrides the global normal-anchor loss weight for this dataset only. Leave empty to inherit the global setting;
        set to 0 to disable the normal anchor for this dataset.
      </>
    ),
  },
  'datasets.normal_loss_min_t': {
    title: 'Per-Dataset Minimum Timestep',
    description: <>Overrides the global normal-anchor minimum timestep for this dataset only. Leave empty to inherit.</>,
  },
  'datasets.normal_loss_max_t': {
    title: 'Per-Dataset Maximum Timestep',
    description: <>Overrides the global normal-anchor maximum timestep for this dataset only. Leave empty to inherit.</>,
  },
  'body_proportion.loss_weight': {
    title: 'Body-Proportion Anchor',
    description: (
      <>
        predicted clean latent through the VAE, runs ViTPose to get 17 COCO keypoints, derives 8 pose-invariant
        bone-length ratios (10 with head), and adds a visibility-weighted L1 loss plus a differentiable confidence
        shortfall against cached GT ratios. The hard missing fraction is a detached diagnostic, while the attached
        confidence shortfall provides the corrective gradient into generated pixels. This CPU graph evidence does not
        certify useful gradients from a licensed ViTPose checkpoint; keep the feature behind its runtime dependency and
        checkpoint gate. Enable sets this weight to 0.01 (a starting value, not a performance claim); disable sets it
        to 0. ViTPose weights are not silently replaced. Body-proportion does not participate in diffusion/depth loss-split
        alternation. Like the other anchors it decodes x0 under gradient, so Low VRAM is disabled while active.
      </>
    ),
  },
  'body_proportion.loss_min_t': {
    title: 'Minimum Timestep',
    description: <>The body-proportion anchor only applies on steps whose timestep ratio is at least this (0 to 1).</>,
  },
  'body_proportion.loss_max_t': {
    title: 'Maximum Timestep',
    description: <>The body-proportion anchor only applies on steps whose timestep ratio is at most this (0 to 1).</>,
  },
  'body_proportion.include_head': {
    title: 'Include Head Ratios',
    description: (
      <>
        Add two head ratios (nose-to-shoulder height and ear-to-ear width) to the 8 body ratios. Useful for
        character likenesses where head proportions matter. Changing this invalidates the GT cache.
      </>
    ),
  },
  'datasets.body_proportion_loss_weight': {
    title: 'Per-Dataset Body-Proportion Weight',
    description: <>Overrides the global body-proportion loss weight for this dataset only. Leave empty to inherit; 0 disables.</>,
  },
  'datasets.body_proportion_loss_min_t': {
    title: 'Per-Dataset Minimum Timestep',
    description: <>Overrides the global body-proportion minimum timestep for this dataset only. Leave empty to inherit.</>,
  },
  'datasets.body_proportion_loss_max_t': {
    title: 'Per-Dataset Maximum Timestep',
    description: <>Overrides the global body-proportion maximum timestep for this dataset only. Leave empty to inherit.</>,
  },
  'face_id.identity_loss_weight': {
    title: 'Face-Identity Anchor',
    description: (
      <>
        Enables a frozen ArcFace (w600k_r50, InsightFace buffalo_l) as a face-identity anchor. The anchor
        decodes the predicted clean latent through the VAE, crops the face (using the cached face bbox),
        runs ArcFace, and adds a bias-corrected cosine-similarity loss against the cached GT identity
        embedding. A SCRFD quality gate skips generated regions where no face is detected. Enable sets this
        weight to 0.05 (a starting value, not a performance claim); disable sets it to 0. Requires the
        manual dep install (insightface + onnx2torch + onnxruntime-gpu with the CPU-shadowing fix). The
        ArcFace model downloads lazily on first enable. Does not participate in diffusion/depth loss-split.
        Like the other anchors it decodes x0 under gradient, so Low VRAM is disabled while it is active.
      </>
    ),
  },
  'face_id.identity_loss_min_t': {
    title: 'Minimum Timestep',
    description: <>The identity anchor only applies on steps whose timestep ratio is at least this (0 to 1).</>,
  },
  'face_id.identity_loss_max_t': {
    title: 'Maximum Timestep',
    description: <>The identity anchor only applies on steps whose timestep ratio is at most this (0 to 1).</>,
  },
  'face_id.identity_loss_min_cos': {
    title: 'Min Cosine Similarity',
    description: (
      <>
        Floor (bias-corrected cosine) below which the loss does not push. Prevents pushing on generated
        regions that score weakly against the reference identity (hallucinated or low-quality faces).
      </>
    ),
  },
  'face_id.identity_loss_use_average': {
    title: 'Identity Reference',
    description: (
      <>
        <b>Per image</b> (default): each sample is matched against its own cached face embedding.
        <br />
        <br />
        <b>Dataset average</b>: each sample is matched against the average face embedding of its dataset, and the
        loss is the shortfall relative to that image&apos;s own similarity to the average (a profile shot that
        only scores 0.7 against the average is not pushed past 0.7). More robust on varied training sets. This
        was the default in the perceptual fork; here it must be selected explicitly, and the config checker warns
        when identity loss is on but the reference mode is not set.
      </>
    ),
  },
  'face_id.identity_loss_average_blend': {
    title: 'Average Blend',
    description: (
      <>
        Per-image mode only. Blends each image&apos;s embedding toward the dataset average (0 = pure per-image, 1 =
        pure average direction) before matching, without the clean-target normalization of Dataset average mode.
      </>
    ),
  },
  'face_id.identity_loss_use_random': {
    title: 'Random Reference',
    description: (
      <>
        Replace each sample&apos;s reference with a random face embedding from the same dataset every step. Has no
        effect in Dataset average mode (every pool entry is the average).
      </>
    ),
  },
  'face_id.identity_loss_crop_decode': {
    title: 'Decode Face Only',
    description: (
      <>
        Decodes just the area around each face instead of the whole image, which makes identity loss steps faster and
        lowers their peak VRAM. Likeness scores change very little (about 0.001 on Krea 2). Other models are not
        measured yet.
      </>
    ),
  },
  'face_id.identity_loss_num_refs': {
    title: 'Best-of References',
    description: (
      <>
        When above 0, compares against the reference plus N-1 random embeddings from the same dataset and keeps
        the best match, so the generation only has to resemble one of the dataset&apos;s faces. 0 disables. No
        effect in Dataset average mode.
      </>
    ),
  },
  'datasets.identity_loss_weight': {
    title: 'Per-Dataset Identity Loss Weight',
    description: <>Overrides the global face-identity loss weight for this dataset only. Leave empty to inherit; 0 disables.</>,
  },
  'datasets.identity_loss_min_t': {
    title: 'Per-Dataset Minimum Timestep',
    description: <>Overrides the global identity-anchor minimum timestep for this dataset only. Leave empty to inherit.</>,
  },
  'datasets.identity_loss_max_t': {
    title: 'Per-Dataset Maximum Timestep',
    description: <>Overrides the global identity-anchor maximum timestep for this dataset only. Leave empty to inherit.</>,
  },
  'depth_consistency.mask_source': {
    title: 'Depth Mask Source',
    description: (
      <>
        Restricts the depth-anchor loss to a cached region. None applies the full-image loss; Subject uses
        the person mask (body + clothing); Body uses only skin/hair/limbs. Subject/Body require
        Auto-Masking to be enabled, or the trainer will refuse to start. The depth loss gracefully
        degrades to full-image for any sample whose mask is missing.
      </>
    ),
  },
  'subject_mask.enabled': {
    title: 'Auto-Masking',
    description: (
      <>
        Extracts per-image person/body/clothing masks via YOLO (person detection) + SAM 2 (silhouette) +
        SegFormer-clothes (semantic source of truth). Masks are cached at preflight time (non-
        differentiable) and used to region-weight the diffusion loss and restrict the perceptual anchors.
        SegFormer is the semantic source of truth; YOLO detects people; SAM 2 provides a reference
        silhouette. Models download lazily on first enable. Requires ultralytics + transformers + opencv.
      </>
    ),
  },
  'subject_mask.background_loss_weight': {
    title: 'Background Loss Weight',
    description: <>Multiplies the diffusion loss OUTSIDE the person region by this factor. Lower (eg. 0) de-emphasizes the background; null/1.0 inherits (no change).</>,
  },
  'subject_mask.body_loss_weight': {
    title: 'Body Loss Weight',
    description: <>Multiplies the diffusion loss INSIDE the body region (skin/hair/limbs) by this factor. Higher (eg. 2) emphasizes identity-relevant regions.</>,
  },
  'subject_mask.clothing_loss_weight': {
    title: 'Clothing Loss Weight',
    description: <>Multiplies the diffusion loss INSIDE the clothing region by this factor.</>,
  },
  'subject_mask.subject_identity_dataset': {
    title: 'Subject Identity Dataset',
    description: (
      <>
        Path of the solo-subject dataset folder. Its faces are averaged into an ArcFace reference
        embedding, and every training image's faces are matched against it: the matched person is
        cached as the subject_person mask and everyone else as others_person. Required for the
        Subject/Others Person loss weights. A face accepts the match when its cosine similarity is
        at or above the threshold and beats the runner-up by the margin; unmatched images leave both
        weights inert.
      </>
    ),
  },
  'subject_mask.subject_person_loss_weight': {
    title: 'Subject Person Loss Weight',
    description: <>Multiplies the diffusion loss INSIDE the identity-matched subject's person region by this factor. Set it below 1 (e.g. 0.1) on the multi-person dataset entry to stop those images from reinforcing the subject. Requires the Subject Identity Dataset.</>,
  },
  'subject_mask.others_person_loss_weight': {
    title: 'Others Person Loss Weight',
    description: <>Multiplies the diffusion loss INSIDE the non-subject persons' region by this factor. Requires the Subject Identity Dataset.</>,
  },
  'subject_mask.match_threshold': {
    title: 'Identity Match Threshold',
    description: <>Minimum ArcFace cosine similarity for a face to be accepted as the subject (default 0.4).</>,
  },
  'subject_mask.match_margin': {
    title: 'Identity Match Margin',
    description: <>Required cosine gap between the best and second-best face in multi-person images (default 0.1). Prevents ambiguous matches; the image then falls back to no identity weighting.</>,
  },
  'subject_mask.perceptual_restrict_to_body': {
    title: 'Restrict Perceptual Anchors to Body',
    description: <>When on, the surface-normal anchor loss is computed only inside the body region (per-sample normalized so unrestricted items keep their magnitude).</>,
  },
  'subject_mask.sam_size': {
    title: 'SAM 2 Size',
    description: <>The SAM 2 checkpoint size used for the reference silhouette. Small is the default; larger is slower but sharper.</>,
  },
  'body_shape.loss_weight': {
    title: 'Body-Shape Anchor',
    description: (
      <>
        Enables a frozen HybrIK ResNet-34 to regress 10-dim SMPL body-shape betas from the decoded x0 and
        match them against cached GT via L1 (cosine-gated). Requires the HybrIK checkpoint
        (Google-Drive-only; install gdown for auto-download, or place hybrik_resnet34.pth in
        ~/.cache/hybrik/). Distinct from body-proportion (ViTPose ratios). Enable sets this weight to 0.05.
        Like the other anchors it decodes x0 under gradient, so Low VRAM is disabled while it is active.
      </>
    ),
  },
  'body_shape.loss_min_t': {
    title: 'Minimum Timestep',
    description: <>The body-shape anchor only applies on steps whose timestep ratio is at least this (0 to 1). Defaults to 0.4.</>,
  },
  'body_shape.loss_max_t': {
    title: 'Maximum Timestep',
    description: <>The body-shape anchor only applies on steps whose timestep ratio is at most this (0 to 1). Defaults to 0.8.</>,
  },
  'body_shape.loss_min_cos': {
    title: 'Min Cosine Similarity',
    description: <>Floor (beta cosine) below which the loss does not push, preventing pushing on poorly-matched body shapes.</>,
  },
  'datasets.body_shape_loss_weight': {
    title: 'Per-Dataset Body-Shape Weight',
    description: <>Overrides the global body-shape loss weight for this dataset only. Leave empty to inherit; 0 disables.</>,
  },
  'vae_anchor.loss_weight': {
    title: 'VAE Anchor',
    description: (
      <>
        Cross-VAE perceptual anchor: decodes predicted x0 through the training model's VAE, encodes those pixels with the
        separate frozen Flux 2 VAE encoder, and matches multi-scale features against cached GT via cosine similarity
        (5 levels, higher-resolution weighted more). The backend requires a licensed local Flux 2 <code>ae.safetensors</code>
        checkpoint in the matching BFL layout via <code>vae_model_path</code>; it never downloads or substitutes another
        VAE. If that checkpoint is unavailable, validation rejects the option before caching/training. The strict source
        layout is CPU-checked, but actual checkpoint keys/features and useful generated-input gradients remain
        uncertified until a matching local checkpoint is exercised. Low VRAM is disabled while active.
      </>
    ),
  },
  'vae_anchor.loss_min_t': {
    title: 'Minimum Timestep',
    description: <>The VAE anchor only applies on steps whose timestep ratio is at least this (0 to 1).</>,
  },
  'vae_anchor.loss_max_t': {
    title: 'Maximum Timestep',
    description: <>The VAE anchor only applies on steps whose timestep ratio is at most this (0 to 1). Defaults to 0.5 (low-noise region where structure is set).</>,
  },
  'vae_anchor.vae_model_path': {
    title: 'Flux 2 VAE Checkpoint Path',
    description: (
      <>
        Local path to a licensed Flux 2 <code>ae.safetensors</code> checkpoint in the matching BFL
        layout. The frozen anchor encoder is loaded from it and nothing is downloaded — no path, no
        anchor (validation rejects the job before caching). On Qwen-Image 2.1 the anchor additionally
        requires <code>low_vram</code> off, RGBA off, and anchor datasets at 1024 resolution or
        lower (untiled differentiable decode).
      </>
    ),
  },
  'train.optimizer.rose': {
    title: 'Rose Optimizer',
    description: (
      <>
        Rose (Range-Of-Slice Equilibration) is a <strong>stateless</strong> optimizer: it keeps no
        per-parameter momentum or variance buffers, so optimizer-state memory is zero. It rescales
        each gradient slice by its <code>|max| - min</code> range.
        <br />
        <br />
        Its learning rate is <strong>not comparable to Adam's</strong> — range-based normalization
        produces very different effective step sizes, so tune <code>lr</code> independently rather
        than reusing Adam defaults.
        <br />
        <br />
        The default <code>compute_dtype: fp64</code> promotes parameters and gradients to FP64 for
        the update. This trades speed and working memory for update precision and is recommended
        because the intermediate range/division arithmetic benefits from it.
        <br />
        <br />
        In this release Rose is selectable here with documented backend parameters. Advanced
        parameters (<code>weight_decay</code>, <code>wd_schedule</code>, <code>centralize</code>,{' '}
        <code>stabilize</code>, <code>bf16_sr</code>, <code>compute_dtype</code>) are YAML/config
        only and are not exposed as GUI controls.
      </>
    ),
  },

  'train.guidance_loss_target': {
    title: 'Guidance Loss Target',
    description: <>For contrastive guidance loss, this is the target CGF to amplify predictions to.</>,
  },
  'train.guidance_loss_sigma_min': {
    title: 'Guidance Loss Sigma Min',
    description: (
      <>
        Skip the contrastive guidance-loss correction (and its extra unconditional forward) on
        steps whose pre-shift base sigma (1 is pure noise) is below this threshold. Default 0
        always applies. MiniMax-H3 undoes its shift-12 first, so 0.15 means video sigma ~0.68 and
        skips the cleanest ~15% of the draw, where per-sample label noise dominates the guidance
        gap — cheaper steps, and the audio stream benefits most. Other models compare against{' '}
        <code>timesteps / 1000</code>. This is <em>not</em> a high-noise skip.
      </>
    ),
  },

  'datasets.caption_dropout_rate': {
    title: 'Caption Dropout Rate',
    description: (
      <>
        Caption dropout rate is the probability that the caption for an image will be dropped (replaced with a blank
        caption) for any given training step. For example, a value of 0.05 will drop the caption around 5% of the time.
        Dropping captions helps the model learn the concept being trained without relying entirely on the caption, and
        helps preserve the model&apos;s ability to generate without a prompt. If a trigger word is set, the trigger word
        is still used when the caption is dropped, so the model still associates the dropped samples with your trigger
        word. Regularization images, or images without a trigger word, drop to a fully blank caption.
        <br />
        <br />
        Caption dropout also works when caching text embeddings. An additional embedding for the dropout caption (blank,
        or the trigger word alone) is cached to disk alongside the normal one, and it is randomly swapped in at train
        time at this rate.
      </>
    ),
  },
  'train.resume_mode': {
    title: 'Resume Mode',
    summary: 'Continue matched raw state, request exact replay, or start fresh from weights.',
    description: (
      <>
        <code>auto</code> (default) starts fresh outputs normally and restores only a complete matching raw
        <code> training_state.pt</code> for existing outputs. It selects exact replay in the supported deterministic
        scope; otherwise it uses single-process <code>continue</code>. Continuation restores raw weights, optimizer,
        scheduler, EMA/count, counters and global RNG, but restarts loader traversal, worker RNG, prefetch and
        augmentation ordering; it does not promise identical future results.
        <br />
        <code>exact</code> also restores data order and requires CPU, <code>num_workers: 0</code>, no buckets,
        accumulation 1 and compile off. <code>auto</code>, <code>continue</code>, and <code>exact</code> reject merged-network
        saves. Rank count is checked from the accelerator at runtime, not from visible GPU count.
        <code> weights_only</code> loads weights but resets optimizer/scheduler/EMA, counters, RNG and data order;
        inference metadata never restores its clocks. It must use a new output folder when the current folder contains
        raw training state. Recipe mismatches fail closed rather than pairing raw
        optimizer state with an inference/EMA export.
      </>
    ),
  },
  'network.pretrained_lora_path': {
    title: 'Pretrained LoRA / Weights-Only Warm Start',
    summary: 'Load LoRA weights as a new training start; this is not an exact resume.',
    description: 'Loads only the selected weights. It does not restore optimizer, scheduler, EMA/count, RNG, or data-order state. Exact resume requires a matched raw completed-update checkpoint and controlled deterministic input order.',
  },
  'network.dropout': {
    title: 'Network Dropout',
    summary: 'Randomly drop LoRA weights during training to reduce overfitting.',
    description: 'Leave empty for no dropout. Typical values are 0.05–0.1.',
  },
  'network.transformer_only': {
    title: 'Transformer Only',
    summary: 'Train LoRA only on transformer blocks, not every linear layer.',
    description: 'On by default for diffusion transformers. Turn off only if you know you need extra modules.',
  },
  'network.only_if_contains': {
    title: 'Train Only Layers',
    summary: 'Only create LoRA on layers whose names contain these substrings.',
    description: (
      <>
        Comma-separated name fragments. Example: <code>single_transformer_blocks.7.proj_out</code>. Empty means all
        layers (minus Ignore). Ignore wins when both match.
      </>
    ),
  },
  'network.ignore_if_contains': {
    title: 'Ignore Layers',
    summary: 'Skip LoRA on layers whose names contain these substrings.',
    description: (
      <>
        Comma-separated name fragments. Some architectures pre-fill this (experts, gates). Ignore takes priority over
        Train Only.
      </>
    ),
  },
  'datasets.mask_path': {
    title: 'Mask Dataset',
    summary: 'Folder of masks matching your images so loss focuses on the subject.',
    description: 'Same filenames as the target dataset. White/high values are trained more; black is down-weighted.',
  },
  'datasets.mask_min_value': {
    title: 'Mask Min Value',
    summary: 'Floor for masked-out pixels so they still get a little loss.',
    description: '0 ignores the background completely. 0.1 is a safe default so the rest of the image does not collapse.',
  },
  'datasets.invert_mask': {
    title: 'Invert Mask',
    summary: 'Swap subject and background if your masks are the wrong way around.',
    description: 'Use when white is background instead of the subject.',
  },
  'datasets.shuffle_tokens': {
    title: 'Shuffle Tokens',
    summary: 'Shuffle caption tokens each step so the model cannot memorize order.',
    description: 'Keep Tokens (below) stays at the front when shuffling.',
  },
  'datasets.keep_tokens': {
    title: 'Keep Tokens',
    summary: 'How many leading caption tokens stay fixed when shuffling.',
    description: 'Use 1 to keep a trigger word first. 0 shuffles everything.',
  },
  'datasets.token_dropout_rate': {
    title: 'Token Dropout',
    summary: 'Drop individual caption tokens at random.',
    description: 'Unlike caption dropout (whole caption), this removes pieces of the prompt.',
  },
  'datasets.replacements': {
    title: 'Caption Replacements',
    summary: 'Rewrite caption text before training. One rule per line: old|new.',
    description: 'Example: person|woman. Applied to every caption in this dataset.',
  },
  'datasets.cache_latents': {
    title: 'Cache Latents in RAM',
    summary: 'Keep VAE latents in memory instead of (or as well as) disk.',
    description: 'Faster than disk cache, uses a lot of RAM. H3 cached target posterior samples are intentionally fixed; condition-keyframe sampling uses its separate seed-42 recipe. Cache identities include source/model/transform provenance, so old mismatched entries are not accepted solely because shapes match.',
  },
  'datasets.num_workers': {
    title: 'Data Workers',
    summary: 'Background processes that load images.',
    description: 'Default is 2. Raise on fast disks if the GPU waits on data.',
  },
  'datasets.pin_memory': {
    title: 'Pin Memory',
    summary: 'Faster CPU→GPU copies. Uses extra host RAM.',
    description: 'Usually leave off unless you know the dataloader is the bottleneck.',
  },
  'datasets.buckets': {
    title: 'Buckets',
    summary: 'Group images by aspect ratio instead of forcing one size.',
    description: 'On by default. Turn off only for debugging.',
  },
  'datasets.bucket_tolerance': {
    title: 'Bucket Tolerance',
    summary: 'Pixel step used when grouping aspect ratios.',
    description: '64 is the usual value. Smaller means more buckets and more VRAM fragmentation.',
  },
  'datasets.random_crop': {
    title: 'Random Crop',
    summary: 'Crop a random window instead of a center crop.',
    description: 'Helps when images are larger than the training resolution.',
  },
  'datasets.square_crop': {
    title: 'Square Crop',
    summary: 'Force a square crop before bucketing.',
    description: 'Use for models that dislike wide/tall buckets.',
  },
  'datasets.random_scale': {
    title: 'Random Scale',
    summary: 'Jitter scale slightly before cropping.',
    description: 'Mild augmentation. Off by default.',
  },
  'save.save_format': {
    title: 'Save Format',
    summary: 'How checkpoints are written: Diffusers folder or a single safetensors file.',
    description: 'Diffusers is required for some full models. LoRAs usually use safetensors.',
  },
  'save.push_to_hub': {
    title: 'Push to Hub',
    summary: 'Upload each save to Hugging Face.',
    description: 'Needs a token on the Settings page. Set a repo id below.',
  },
  'save.hf_repo_id': {
    title: 'Hub Repo ID',
    summary: 'username/model-name on Hugging Face.',
    description: 'Created if it does not exist. Private repos need a write token with repo access.',
  },
  'save.hf_private': {
    title: 'Private Repo',
    summary: 'Make the Hugging Face repo private.',
    description: 'Only applies when Push to Hub is on.',
  },
  'train.lr_scheduler': {
    title: 'LR Scheduler',
    summary: 'How learning rate changes over the run. Constant is the safe default.',
    description: 'Cosine/linear decay can help long runs. Constant is what most LoRAs should use.',
  },
  'train.unet_lr': {
    title: 'Unet / Transformer LR',
    summary: 'Override LR for the transformer. Empty uses the main learning rate.',
    description: 'Leave empty unless you are training multiple parts at different rates.',
  },
  'train.text_encoder_lr': {
    title: 'Text Encoder LR',
    summary: 'Override LR for the text encoder. Empty uses the main learning rate.',
    description: 'Only matters if Train Text Encoder is on.',
  },
  'train.train_text_encoder': {
    title: 'Train Text Encoder',
    summary: 'Also train the text encoder, not just the LoRA on the transformer.',
    description: 'Usually off for Flux/Qwen/HiDream. Can overfit captions quickly.',
  },
  'train.min_snr_gamma': {
    title: 'Min-SNR Gamma',
    summary: 'Down-weight very noisy timesteps so they do not dominate loss.',
    description: '5 is a common value. Empty disables it. Do not combine with SNR Gamma.',
  },
  'train.snr_gamma': {
    title: 'SNR Gamma',
    summary: 'Fixed SNR weighting. Empty disables it.',
    description: 'Prefer Min-SNR Gamma unless you have a reason. Do not set both.',
  },
  'train.noise_offset': {
    title: 'Noise Offset',
    summary: 'Adds a little extra noise so dark/bright scenes train better.',
    description: '0.05–0.1 is the usual range. 0 is off.',
  },
  'train.min_denoising_steps': {
    title: 'Min Denoising Step',
    summary: 'Do not train on timesteps below this.',
    description: 'Leave at 0 unless you are excluding near-clean latents.',
  },
  'train.max_denoising_steps': {
    title: 'Max Denoising Step',
    summary: 'Do not train on timesteps above this.',
    description: 'Leave at 999 unless you are excluding near-pure-noise latents.',
  },
  'model.convrot8_backward': {
    title: 'ConvRot8 Backward',
    summary: 'Runs the backward pass of the quantized layers in int8. About 13% faster training steps on Krea 2.',
    description: (
      <>
        <b>Native</b> converts the weights back to bf16 for the backward pass.
        <br />
        <br />
        <b>Fast int8</b> (<code>w8a8_cuda</code>) uses CUDA int8 kernels. Forward + backward measured 14% faster with
        Compile Model on and 13% faster with it off (RTX 5090, 1024px, rank 16), with the same VRAM. LoRA gradients
        stay within 2–6% of native. Experimental: it has not been compared with native over a full training run.
        <br />
        <br />
        Needs Krea 2, Transformer set to 8bit convrot, and an NVIDIA GPU from the RTX 30 series or newer. On other GPUs
        the job falls back to native and says so in the log.
        <br />
        <br />
        The older <code>w8a8</code> mode is only listed if a config already uses it. Its LoRA gradients were 12–57% off
        native on real data, and it does not work with Compile Model.
      </>
    ),
  },
  'model.compile': {
    title: 'Compile Model',
    summary: 'Runs the transformer through torch.compile. The first steps are slow, the rest are faster.',
    description: (
      <>
        Worth it for runs longer than a few hundred steps. On Krea 2 each block is compiled on its own, which also works
        with gradient checkpointing and with the Fast int8 backward.
        <br />
        <br />
        ZenTrainer&apos;s fused QK-norm + RoPE kernel is deliberately not included: on Krea 2 it was 2% faster with
        compile off but 6% slower with compile on, probably because compile already optimizes those operations itself.
      </>
    ),
  },
  'model.compile_mode': {
    title: 'Compile Mode',
    summary: 'Experimental torch.compile strategy; runtime evidence is required per model path.',
    description: 'Compilation can change graph breaks, checkpoint replay, and global compiler state. Leave off for the supported baseline unless the selected Krea/H3 path has a matching compile smoke and tolerance result.',
  },
  'model.compile_fullgraph': {
    title: 'Compile Fullgraph',
    summary: 'Experimental single-graph requirement.',
    description: 'Fails when the model breaks the graph. No compile-on exact-resume or quality claim is made by CPU baseline tests; compare against compile-off first.',
  },
  'model.compile_dynamic': {
    title: 'Compile Dynamic',
    summary: 'Experimental support for varying shapes in compiled graphs.',
    description: 'Dynamic shapes can trigger recompiles and state contamination. Use only with a scoped model smoke; sequential trainer/global-state behavior remains an acceptance gate. In YAML, "seq" keeps every size static except the sequence length, which each compiled block marks dynamic before its call (fewer recompiles across buckets and caption lengths; block compile only). Krea 2 skips its 256-token padding and attention mask when no caption in the batch is padded (always at batch size 1), which is a few percent faster at 1024px. With this off and compile on, it keeps the padding, so shapes stay fixed.',
  },
  'model.cache_size_limit': {
    title: 'Compile Cache Limit',
    summary: 'How many compiled graphs to keep. Empty uses PyTorch’s default.',
    description: 'Raise if you train many resolutions and see constant recompiles.',
  },
  'model.quantize_exclude': {
    title: 'Quantize Exclude',
    summary: 'Layer-name substrings to leave in full precision.',
    description: 'Comma-separated. Protected linears and FP32-sensitive islands must be forwarded to the actual post-load path. Backend-specific quantized-base gradients and quality tolerances remain experimental unless measured for this exact mode.',
  },
  'model.vae_path': {
    title: 'VAE Path',
    summary: 'Optional replacement VAE. Empty uses the model’s default.',
    description: 'Huggingface id or local path.',
  },
  'model.te_name_or_path': {
    title: 'Text Encoder Path',
    summary: 'Optional replacement text encoder. Empty uses the model’s default.',
    description: 'Huggingface id or local path.',
  },
  'model.extras_name_or_path': {
    title: 'Extras Path',
    summary: 'Optional extra weights (tokenizer, scheduler, etc.). Empty uses the model path.',
    description: 'Only needed when those files live somewhere other than the base model.',
  },
  'sample.neg': {
    title: 'Negative Prompt',
    summary: 'Applied to every sample unless a prompt overrides it.',
    description: 'Often unused on flow-matching models with guidance 1.',
  },
  'sample.format': {
    title: 'Sample Format',
    summary: 'File format for preview images.',
    description: 'jpg is smaller. png is lossless. webp is a middle ground.',
  },
  'datasets.prefetch_factor': {
    title: 'Prefetch Factor',
    summary: 'Batches each worker prepares ahead of the GPU.',
    description: 'Default is 2. Only matters when Data Workers is above 0.',
  },
  'config.process[0].caption.api_base_url': {
    title: 'API Base URL',
    summary: 'OpenAI-compatible server that does the captioning.',
    description: (
      <>
        Any server that speaks the OpenAI chat completions API with image input: llama.cpp (llama-server), vLLM,
        SGLang, LM Studio, Ollama, TabbyAPI, or a remote machine running one of them. Use the base URL, e.g.{' '}
        <code>http://localhost:8080/v1</code> (Ollama: <code>http://localhost:11434/v1</code>, LM Studio:{' '}
        <code>http://localhost:1234/v1</code>). A bare <code>http://host:port</code> gets <code>/v1</code> added, and a
        full <code>.../chat/completions</code> URL is used as is.
        <br />
        <br />
        Images are sent as base64 JPEGs resized to Max Resolution. Videos are sent as evenly spaced frames. Audio files
        are not supported. The API key is stored in the job config; leave it blank to use the{' '}
        <code>AITK_CAPTION_API_KEY</code> environment variable instead.
      </>
    ),
  },
  'config.process[0].caption.reasoning_effort': {
    title: 'Thinking Effort',
    summary: 'How much a reasoning model thinks before writing each caption.',
    description: (
      <>
        <b>Server default</b> sends nothing, so the server's own setting applies. <b>Off</b> sends{' '}
        <code>reasoning_effort: "none"</code>, which disables thinking on llama.cpp, Ollama and models with an on/off
        switch such as Qwen3; captions come back much faster. <b>Minimal</b> to <b>High</b> send that{' '}
        <code>reasoning_effort</code> plus a thinking token budget (<code>thinking_budget_tokens</code>, which
        llama.cpp enforces). Models with only on/off thinking treat all of them as on, so the budget is what makes them
        differ.
        <br />
        <br />
        The budget is added on top of Max New Tokens, so thinking cannot use up the caption&apos;s tokens. Values in{' '}
        <code>extra_body</code> override these.
      </>
    ),
  },
  'config.process[0].caption.analyze_first': {
    title: 'Analyze Before Captioning',
    summary: 'Look at the image first, then write the caption from what was found.',
    description: (
      <>
        Asked straight for a polished caption, vision models tend to fall back on stock phrasing such as &quot;eye-level
        frontal portrait, soft even light&quot;, even when the image shows a turned head or side light. Asked to examine
        each attribute with evidence, the same model usually gets them right.
        <br />
        <br />
        With this on, each file takes two requests. The first asks the model to examine the image attribute by
        attribute: camera height, which way the subject faces, pose, light direction, quality and color, the actual
        colors of hair and clothing, and small details such as marks, jewelry and text. The second writes the caption
        with the caption prompt as usual, plus those findings as facts it must agree with. The first request uses{' '}
        <b>Analysis Thinking Effort</b>; the second uses Thinking Effort.
        <br />
        <br />
        Expect roughly 5–10× the time per file (about 30–40 s with Low analysis thinking on a local model). If the
        analysis fails or runs out of tokens, that file is captioned the ordinary way and the log says so. Training-time
        recaption has the same option.
      </>
    ),
  },
  'config.process[0].caption.analysis_reasoning_effort': {
    title: 'Analysis Thinking Effort',
    summary: 'Thinking for the analysis step only.',
    description:
      'Low (default) is what got camera height and hair color right in testing where Off missed them. Higher levels are slower and were not tested. The caption-writing step keeps using Thinking Effort; Off is fine there.',
  },
  'config.process[0].caption.thinking_budget': {
    title: 'Thinking Budget',
    summary: 'Maximum thinking tokens per caption.',
    description:
      'Leave blank for the effort default (Minimal 256, Low 1024, Medium 4096, High 16384). Enforced by llama.cpp; other servers may ignore it and use only the effort level.',
  },
  'config.process[0].caption.api_model': {
    title: 'Model Name',
    summary: 'The model id sent in each request.',
    description:
      'Must match a model the server serves. Use "List models from endpoint" to fetch them. Servers that only host one model (llama-server) usually accept any name.',
  },
  'config.process[0].caption.trigger_word': {
    title: 'Trigger Word',
    description: (
      <>
        When set, the captioner is told to call the main subject by this word instead of describing or naming who it
        is, and a plain one-line caption that still lacks it gets it added at the front. JSON and multi-line captions
        are left as written. When you open Auto Caption, this is filled in from the most recent training job that
        uses this dataset (the dataset&apos;s own trigger word, otherwise the job&apos;s). Training adds the trigger
        word to any caption that lacks it anyway, so the gain here is the subject being named inside the sentence.
        Type <code>[trigger]</code> instead of the word to keep captions correct if you rename the trigger later.
      </>
    ),
  },
  'config.process[0].caption.dop_class': {
    title: 'DOP Class',
    description: (
      <>
        For datasets trained with Differential Output Preservation. DOP swaps the trigger word for this class, so a
        caption like &quot;ohwx, an adult woman&quot; would become &quot;woman, an adult woman&quot;. With the class
        set, the captioner is told not to call the subject by it, and a leftover such as &quot;, an adult woman&quot;
        right after the trigger is removed. JSON captions are not edited. This is filled in when the most recent
        training job using this dataset has DOP on. Leave it blank if you don&apos;t train with DOP.
      </>
    ),
  },
  'config.process[0].caption.caption_prompt': {
    title: 'Caption Prompt',
    description: (
      <>
        The instruction sent to the captioning model for every file. It can contain special tokens that are replaced
        per file before the prompt is sent:
        <br />
        <br />
        <code>&lt;caption.ext&gt;</code> — inserts the text of the file next to the media file that has the same name
        and the given extension. For <code>/data/subfolder/img01.webp</code>, <code>&lt;caption.json&gt;</code> inserts
        the contents of <code>/data/subfolder/img01.json</code> and <code>&lt;caption.txt&gt;</code> inserts{' '}
        <code>img01.txt</code>. The file is inserted as plain text exactly as it is on disk (json included). If the file
        does not exist, the token is replaced with nothing.
        <br />
        <br />
        Example: <code>Rewrite this caption as a single sentence: &lt;caption.txt&gt;</code>
      </>
    ),
  },
  'config.process[0].caption.caption_grounding': {
    title: 'Caption Grounding',
    description: (
      <>
        Also records where the things named in the caption are in the image. After the caption is written, the model
        is asked a second time about the same image, with the caption&apos;s words numbered, and answers with a word
        range and a bounding box for each object or person the caption names.
        <br />
        <br />
        The caption file stays the plain caption. The boxes go in a second file next to it, named after the caption
        file: <code>img01.txt</code> gets <code>img01.boxes.txt</code>, <code>img01.caption</code> gets{' '}
        <code>img01.boxes.caption</code>. It has one line per located part of the caption:
        <br />
        <br />
        <code>[1, 2], [410, 80, 620, 260]</code>
        <br />
        <code>[5, 6], [50, 600, 480, 980], [520, 610, 940, 990]</code>
        <br />
        <br />
        Each line starts with a word range <code>[first, last]</code>: positions of the caption&apos;s words, split on
        spaces, counted from 0, both included (<code>[1, 2]</code> is &quot;blue bird&quot;). The lists after it are
        boxes <code>[x1, y1, x2, y2]</code> on a 0 to 1000 scale from the top left of the image. A range that names
        several things, like &quot;two people&quot;, has one box per thing. Scenery and anything that cannot be
        located is left out. A list of six or more numbers is a polygon{' '}
        <code>[x1, y1, x2, y2, x3, y3, ...]</code>: the captioner writes boxes only, polygons are drawn by hand in the
        dataset viewer.
        <br />
        <br />
        Images only: a video gets no boxes file. The second pass roughly doubles the time per image. Caption LoRAs and Thinking stay active during it; the system prompt is not used for it.
      </>
    ),
  },
  'config.process[0].caption.use_existing_caption': {
    title: 'Use Existing Caption',
    description: (
      <>
        Grounds the caption a file already has instead of writing a new one. For <code>/data/img01.webp</code> and
        Caption Extension <code>txt</code>, the text of <code>/data/img01.txt</code> is used as the caption, the
        caption prompt is skipped, and only the grounding pass runs. The caption file is left as it is and the boxes
        are saved next to it as <code>/data/img01.boxes.txt</code>.
        <br />
        <br />
        Without Recaption, an image that already has a boxes file is skipped, so a run only grounds the ones that are
        not grounded yet. With Recaption, every image is grounded again from its existing caption. A file with no
        caption, or an empty one, gets a new caption written and grounded as usual.
      </>
    ),
  },
  'config.process[0].caption.ground_again': {
    title: 'Ground Again',
    description: (
      <>
        Off: an image that already has a boxes file is skipped, so a run only grounds the ones that are not grounded
        yet. On: every image with a caption is grounded again and its boxes file is replaced.
        <br />
        <br />
        This captioner never writes captions. For <code>/data/img01.webp</code> and Caption Extension{' '}
        <code>txt</code> it reads the caption in <code>/data/img01.txt</code> and writes{' '}
        <code>/data/img01.boxes.txt</code> next to it. An image with no caption, or an empty one, is left out.
        <br />
        <br />
        The model is Ostris Caption Grounding 2B, downloaded to the models folder on first use. It is shown the image
        at up to 1024 x 1024 pixels and the caption with each word&apos;s position written before it (
        <code>0:A 1:blue 2:bird</code>), and answers in numbers only. A custom path can be another Qwen3.5 or
        Qwen3.8 27B model trained the same way; a stock model will not answer in the format this reads.
      </>
    ),
  },
};

export const getDoc = (key: string | null | undefined): ConfigDoc | null => {
  if (key && key in docs) {
    return docs[key];
  }
  return null;
};

export default docs;
