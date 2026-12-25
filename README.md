# AI Toolkit (MiddlePathLabs fork)

Train LoRAs and full fine-tunes for image, video and audio diffusion models, from a web UI or the command line.

This is a fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) by Ostris, who wrote most of what is here. It merges upstream regularly and adds tools for likeness training, faster Krea 2 steps and second-GPU support. If you don't need those, use the original.

[Install](#installation) · [What this fork adds](#what-this-fork-adds) · [Supported models](#supported-models) · [Train](#training) · [Credits](#credits-and-license)

## What this fork adds

Most of these are off until you turn them on. In the UI, the option guide on the job page explains each setting, when to use it, and what evidence there is for it.

**Likeness and identity**
- **Identity isolation** aims to keep several people apart in one Krea 2 or MOSS-Image LoRA. Experimental: better separation has not been proven yet. [Guide](docs/identity_isolation.md)
- **Perceptual anchors** add losses for depth, face identity, body proportion, surface normals and body shape, plus automatic subject masks. For Krea 2 and Qwen-Image 2.1. [Details](docs/perceptual_training.md)
- **Identity evaluation** scores the faces in your samples against reference photos and compares checkpoints. [Guide](docs/identity_eval.md)
- **Class per trigger** (`train.dop_trigger_map`) lets preservation training (DOP) keep a separate class for each trigger word.

**Speed and hardware**
- **Faster Krea 2 steps** from per-block compile (on by default with Compile Model), a CUDA int8 backward pass, and skipped padding. [Measurements](docs/krea2_speed.md)
- **Second GPU** can train part of each round, render the previews, or both. [Guide](docs/second_gpu_companion.md)
- **Training share** also works between two processes you start yourself. [Guide](docs/training_share.md)

**Training control**
- **Optimizers**: Rose, Muon and CAME, plus per-image adaptive learning rate. [Details](docs/optimizers.md)
- **Turbo preview LoRAs** render samples in a few steps without touching the LoRA you train. [Details](docs/adapters.md)
- **Captioning** through any OpenAI-compatible endpoint, and automatic recaptioning of images the model isn't learning. [Details](docs/captioning.md)
- **Config checks and full resume**: jobs are checked before anything loads, and an interrupted run continues with its optimizer state. [Details](docs/admission_and_resume.md)
- **MiniMax-H3**: voice-only datasets, and corrected sigma thresholds, silence and VAE precision (the corrections are on by default). [Details](docs/minimax_h3.md)

More: [all other additions and fixes](docs/fork_features.md) · [experimental options](docs/experimental_options.md)

Speed numbers in the docs come from one or two machines, mostly an RTX 5090. Features marked experimental have not been shown to improve results.

## Installation

You need **git** and, for training, an NVIDIA GPU with enough memory for your model. The pinned PyTorch build (2.15, CUDA 13.4) needs NVIDIA **driver 580 or newer**. Apple Silicon is experimental.

### With the AI Toolkit Manager (recommended, experimental)

The manager sets up Python, PyTorch, Node.js and FFmpeg inside the `ai-toolkit` folder and installs nothing system-wide. Each launch checks this fork for updates, applies them, and starts the UI at `http://localhost:8675`. If you have changed files yourself, it skips the update and warns you.

```bash
git clone https://github.com/MiddlePathLabs/ai-toolkit.git
cd ai-toolkit
```

Then start it:

- **Linux** (x86_64 and ARM64, including DGX Spark): `./run_linux.sh`
- **macOS** (Apple Silicon, experimental): `./run_mac.zsh`
- **Windows**: double-click `run_windows.bat`

If Linux or macOS refuses to run the script, make it executable first with `chmod +x`.

On a headless server you can call the manager directly:

```bash
python3 -m manager install   # first-time setup
python3 -m manager update    # pull updates + sync dependencies
python3 -m manager launch    # start the UI
python3 -m manager doctor    # diagnose problems
```

### Manual installation

Needs Python 3.10 or newer (3.12 recommended), and Node.js newer than 20 for the UI.

Linux, including ARM64 and DGX Spark:
```bash
git clone https://github.com/MiddlePathLabs/ai-toolkit.git
cd ai-toolkit
python3 -m venv venv
source venv/bin/activate
# install torch first
pip3 install --no-cache-dir torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu134
pip3 install -r requirements.txt
```

Windows:
```bash
git clone https://github.com/MiddlePathLabs/ai-toolkit.git
cd ai-toolkit
python -m venv venv
.\venv\Scripts\activate
pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt
```

The perceptual and identity features need extra packages and model files. `requirements_perceptual.txt` lists the packages, and the linked guides cover the models. Some of those models, such as InsightFace's `buffalo_l`, are for non-commercial use only.

### Docker and cloud images

The files in `docker/` and `docker-compose.yml` still build and run **upstream's** version, as do Ostris's RunPod template and Ostris Cloud. None of them include this fork's additions. [Modal](docs/modal.md) uses your local copy.

## Running the UI

The manager starts the UI for you. After a manual install:

```bash
cd ui
npm run build_and_start
```

Open `http://localhost:8675`, or `http://<your-ip>:8675` on a server. Jobs keep running if you close the UI; you only need it to start, stop and watch them.

### Securing the UI

On a cloud machine or any network you don't trust, set a password in `AI_TOOLKIT_AUTH`. The UI then asks for it.

```bash
# Linux
AI_TOOLKIT_AUTH=super_secure_password npm run build_and_start

# Windows
set AI_TOOLKIT_AUTH=super_secure_password && npm run build_and_start

# Windows Powershell
$env:AI_TOOLKIT_AUTH="super_secure_password"; npm run build_and_start
```

## Dataset Preparation

Datasets generally need to be a folder containing images and associated text files. Supported
formats are jpg, jpeg, png and webp. The text files should be named the same as the images
but with a `.txt` extension. For example `image2.jpg` and `image2.txt`. The text file should contain only the caption.
You can add the word `[trigger]` (or `<trigger>`) in the caption file and if you have `trigger_word` in your config, it will be automatically
replaced.

Images are never upscaled but they are downscaled and placed in buckets for batching. **You do not need to crop/resize your images**.
The loader will automatically resize them and can handle varying aspect ratios.

## Training

In the UI, create a new job, pick a model and dataset, and start it. From the command line:

1. Copy the example config file located at `config/examples/train_lora_flux_24gb.yaml` (`config/examples/train_lora_flux_schnell_24gb.yaml` for schnell) to the `config` folder and rename it to `whatever_you_want.yml`
2. Edit the file following the comments in the file
3. Run the file like so `python run.py config/whatever_you_want.yml`

A folder with the name and the training folder from the config file will be created when you start. It will have all
checkpoints and images in it. You can stop the training at any time using ctrl+c and when you resume, it will pick back up
from the last checkpoint.

IMPORTANT. If you press crtl+c while it is saving, it will likely corrupt that checkpoint. So wait until it is done saving

### Training suddenly several times slower on Windows?

If iterations per second drop severalfold after a driver or Windows update, the NVIDIA driver is probably spilling GPU allocations into shared system memory instead of failing — watch **Shared GPU memory** in Task Manager's GPU tab while training. Fix: NVIDIA Control Panel → Manage 3D Settings → **Global Settings** → *CUDA − Sysmem Fallback Policy* → **Prefer No Sysmem Fallback**, then restart training. Use Global Settings, not a Program Settings profile: a venv's `python.exe` is a launcher that spawns the base interpreter, so a profile pinned to the venv path never reaches the process actually holding the GPU. With fallback off, an oversized job fails with a hard out-of-memory error instead of silently training ~6× slower — stop-after-save and resume handle the hard error. (After Fizgig v9.6.3's install guide.)

### Training Specific Layers

To train specific layers with LoRA, you can use the `only_if_contains` network kwargs. For instance, if you want to train only the 2 layers
used by The Last Ben, [mentioned in this post](https://x.com/__TheBen/status/1829554120270987740), you can adjust your
network kwargs like so:

```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          only_if_contains:
            - "transformer.single_transformer_blocks.7.proj_out"
            - "transformer.single_transformer_blocks.20.proj_out"
```

The naming conventions of the layers are in diffusers format, so checking the state dict of a model will reveal
the suffix of the name of the layers you want to train. You can also use this method to only train specific groups of weights.
For instance to only train the `single_transformer` for FLUX.1, you can use the following:

```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          only_if_contains:
            - "transformer.single_transformer_blocks."
```

You can also exclude layers by their names by using `ignore_if_contains` network kwarg. So to exclude all the single transformer blocks,


```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          ignore_if_contains:
            - "transformer.single_transformer_blocks."
```

`ignore_if_contains` takes priority over `only_if_contains`. So if a weight is covered by both,
if will be ignored.

### LoKr Training

To learn more about LoKr, read more about it at [KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS). To train a LoKr model, you can adjust the network type in the config file like so:

```yaml
      network:
        type: "lokr"
        lokr_full_rank: true
        lokr_factor: 8
```

Everything else should work the same including layer targeting.

## Supported Models

### Image
- [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (FLUX.1)
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) (FLUX.2)
- [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (FLUX.2-klein-base-4B)
- [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) (FLUX.2-klein-base-9B)
- [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) (FLUX.3 Image Klein)
- [ostris/Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha) (Flex.1)
- [ostris/Flex.2-preview](https://huggingface.co/ostris/Flex.2-preview) (Flex.2)
- [lodestones/Chroma1-Base](https://huggingface.co/lodestones/Chroma1-Base) (Chroma)
- [Alpha-VLLM/Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) (Lumina2)
- [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) (Qwen-Image)
- [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) (Qwen-Image-2512)
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Qwen-Image-2.1)
- [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (Qwen-Image-2.1 Turbo)
- [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) (HiDream I1)
- [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) (OmniGen2)
- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Z-Image Turbo)
- [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (Z-Image)
- [ostris/Z-Image-De-Turbo](https://huggingface.co/ostris/Z-Image-De-Turbo) (Z-Image De-Turbo)
- [zhen-nan/L2P](https://huggingface.co/zhen-nan/L2P) (Z-Image L2P)
- [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (SDXL)
- [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (SD 1.5)
- [baidu/ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image) (ERNIE-Image)
- [NucleusAI/Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image) (Nucleus-Image)
- [Boogu/Boogu-Image-0.1-Base](https://huggingface.co/Boogu/Boogu-Image-0.1-Base) (Boogu Image 0.1)
- [HiDream-ai/HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image) (HiDream O1)
- [ideogram-ai/ideogram-4-fp8](https://huggingface.co/ideogram-ai/ideogram-4-fp8) (Ideogram 4 FP8)
- [Photoroom/prxpixel-t2i](https://huggingface.co/Photoroom/prxpixel-t2i) (PRXPixel)
- [speridlabs/iris-3b](https://huggingface.co/speridlabs/iris-3b) (Iris-3B)
- [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers) (Anima)
- [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) (Krea 2)
- [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (Krea 2 Turbo)
- [inclusionAI/Ming-Image-0.1-Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) (Ming-Image 0.1 Design)
- microsoft/Mage-Flow-Base (Mage-Flow)
- [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) (MOSS-Image SFT)
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) (MOSS-Image Base)
- [briaai/Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev) (Fibo 2.0 Dev)
- [Comfy-Org/SenseNova-U1](https://huggingface.co/Comfy-Org/SenseNova-U1) (SenseNova-U1.6-8B-MoT)
- [ostris/ostris_mgit_preview](https://huggingface.co/ostris/ostris_mgit_preview) (Ostris MGIT, preview)

### Instruction / Edit
- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (FLUX.1-Kontext-dev)
- [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) (Qwen-Image-Edit)
- [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) (Qwen-Image-Edit-2509)
- [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Qwen-Image-Edit-2511)
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Qwen-Image-2.1) - one model for both; it edits when your dataset has control images
- [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (Qwen-Image-2.1 Turbo) - same, with the 8-step turbo weights
- [HiDream-ai/HiDream-E1-1](https://huggingface.co/HiDream-ai/HiDream-E1-1) (HiDream E1)
- [Boogu/Boogu-Image-0.1-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) (Boogu Image Edit)
- [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) (Krea 2 Edit Training)
- [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (Krea 2 Turbo Edit Training)
- microsoft/Mage-Flow-Edit-Base (Mage-Flow Edit)
- [PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) (P-H3-Image) - text-to-image and editing with up to 8 reference images; it edits when your dataset has control images
- [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (MiniMax-H3-Image) - text-to-image and editing with reference images; it edits when your dataset has control images

#### Edit and Omni training notes

- FastH3 Omni (`model.arch: minimax_h3_omni`) accepts its training adapter through `assistant_lora_path` and supports Ref2VA D-OPSD training through `model.model_kwargs.dopsd`.
- Fibo 2.0 edit training supports multiple samples with `train.do_cfg`: each sample's encoded reference latents condition both CFG branches. Preview negative prompts remain text-only, with or without `train.cache_text_embeddings`; reference latents still condition both branches.

### Video
- [Wan-AI/Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) (Wan 2.1 1.3B)
- [Wan-AI/Wan2.1-I2V-14B-480P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) (Wan 2.1 I2V 14B-480P)
- [Wan-AI/Wan2.1-I2V-14B-720P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers) (Wan 2.1 I2V 14B-720P)
- [Wan-AI/Wan2.1-T2V-14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) (Wan 2.1 14B)
- [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) (Wan 2.2 14B)
- [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) (Wan 2.2 I2V 14B)
- [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) (Wan 2.2 TI2V 5B)
- [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) (LTX-2)
- [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) (LTX-2.3)
- [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (LTX-2.5)
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMaxAI/MiniMax-H3)
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMax-H3 Ref2V) - reference image to video

### Audio
- [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) (Ace Step 1.5)
- [ACE-Step/acestep-v15-xl-base](https://huggingface.co/ACE-Step/acestep-v15-xl-base) (Ace Step 1.5 XL)
- [m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) (YuE2) - the official audio-to-token encoder is unreleased; training uses the community tokenizer by Kytra ([@sin_ceriously](https://x.com/sin_ceriously)), [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4).

### LLM
- [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) (Qwen2.5-Omni)
- Qwen3.5
- Qwen3.8 27B

### Experimental
- [lodestones/Zeta-Chroma](https://huggingface.co/lodestones/Zeta-Chroma) (Zeta Chroma)
- [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) (Ideogram 4.6)

## Getting help

Found a bug in this fork? [Open an issue here](https://github.com/MiddlePathLabs/ai-toolkit/issues). Please don't report it upstream or in the Ostris Discord, since this fork's additions are not Ostris's to fix.

For questions about the original toolkit, there is [Ostris's Discord](https://discord.gg/VXmU2f5WEU).

## Credits and license

MIT licensed, like upstream. See [LICENSE](LICENSE).

- [Ostris](https://github.com/ostris/ai-toolkit) created AI Toolkit. If it is useful to you, consider [sponsoring Ostris](https://ostris.com/support) or using [Ostris Cloud](https://cloud.ostris.com). That money goes to Ostris, not to this fork.
- [Fizgig](https://github.com/shootthesound/Fizgig), a LoRA trainer by Peter Neill: identity isolation and many training recipes. Only its Apache-2.0 parts were used. [Notice](docs/licenses/Fizgig-NOTICE.txt)
- [ai-toolkit-perceptual](https://github.com/BuffaloBuffaloBuffaloBuffalo/ai-toolkit-perceptual) (MIT): perceptual anchors, noising, the Rose optimizer and auto-masking.
- [ZenTrainer](https://github.com/Nynxz/ZenTrainer) (MIT): the CUDA int8 kernels. [License](docs/licenses/ZenTrainer-MIT.txt)
- [musubi-tuner](https://github.com/kohya-ss/musubi-tuner): MiniMax-H3 findings.

### Upstream's sponsors

These people and organizations support Ostris's work on AI Toolkit:

<a href="https://ostris.com/support"><img src="https://ostris.com/sponsors.svg" alt="Ostris sponsors" style="width:100%;height:auto;"></a>
