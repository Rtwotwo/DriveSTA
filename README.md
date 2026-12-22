<p align="center">
  <img src="docs/assets/images/drivesta-logo.svg" width="560" alt="DriveSTA">
</p>

<h1 align="center">Beyond a Single Human Demonstration:<br>Learning from Scored Trajectory Alternatives for End-to-End Driving</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.27515"><img src="docs/assets/badges/arxiv.svg" alt="arXiv: 2611.27515" height="20"></a>
  <a href="https://rtwotwo.github.io/DriveSTA/"><img src="docs/assets/badges/project-page.svg" alt="Project Page" height="20"></a>
  <a href="https://rtwotwo.github.io/DriveSTA/#film"><img src="docs/assets/badges/video.svg" alt="Video demos" height="20"></a>
  <a href="https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Checkpoints"><img src="docs/assets/badges/hugging-face.svg" alt="Hugging Face Models" height="20"></a>
  <a href="https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Trajectories"><img src="docs/assets/badges/dataset.svg" alt="Hugging Face Dataset" height="20"></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="License: Apache 2.0" height="20"></a>
</p>

<p align="center">
  Xinyao Rao<sup>1</sup> &nbsp; Zecheng Tang<sup>2</sup> &nbsp; Liuxuan Sun<sup>1</sup> &nbsp; Zheyuan Lai<sup>3</sup> &nbsp; Minjun Yu<sup>3</sup> &nbsp; Xun Cao<sup>1</sup> &nbsp; Wei Li<sup>1,3,*</sup>
</p>
<p align="center">
  <sup>1</sup>Nanjing University &nbsp; <sup>2</sup>Peking University &nbsp; <sup>3</sup>EABOT.AI<br>
  <sub><sup>*</sup>Corresponding author &nbsp; · &nbsp; Contact: <a href="mailto:yoloredal@gmail.com">yoloredal@gmail.com</a></sub>
</p>

**DriveSTA** learns to generate, refine and score driving trajectories from scored alternatives to a single human demonstration. It combines proposal learning with JEPA-conditioned temporal refinement. **Base and Scale use one `DriveSTAAgent` and one `DriveSTAModel`; configuration selects the data mixture and refinement capability.**

[中文快速开始](docs/QUICKSTART_zh.md)

## News

- **2026.12.22** - [DriveSTA Ultra weights](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Checkpoints) are available. [Ultra S2 for NAVTEST](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/ultra_s2_navtest.ckpt?download=true) reaches **95.95 PDMS** across 12,146 scenes. On 345 HUGSIM scenarios, [Ultra S1](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/ultra_s1.ckpt?download=true) scores **55.02 RC / 46.34 HD-Score** and [Ultra S2 for HUGSIM](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/ultra_s2_hugsim.ckpt?download=true) scores **57.71 RC / 48.45 HD-Score**. See [checkpoint selection and 436-scenario results](#ultra-checkpoints).
- **2026.11.29** - With further data scaling to **308k**, our Stage 1 and Stage 2 models achieve **95.51** and **95.85 PDMS**, respectively, on NAVTEST across 12,146 scenarios. On HUGSIM across 345 scenarios, Stage 1 achieves **55.02 RC** and **46.34 HD-Score**, while Stage 2 achieves **57.71 RC** and **48.45 HD-Score**.
- **2026.11.27** - We evaluated **DriveSTA** on **1,485 nuPlan scenarios** in AlpaSim, achieving a **scene score of 95.20/100**.
- **2026.11.24** - All 51 [HUGSIM demonstrations](https://rtwotwo.github.io/DriveSTA/#hugsim) and the overview video now visualize the recorded 8-waypoint predictions, following the paper's orange trajectory style.
- **2026.11.23** - Our [paper](https://arxiv.org/abs/2611.27515) is available on arXiv. Explore the method, results and driving demonstrations on the [project page](https://rtwotwo.github.io/DriveSTA/), and find the BibTeX entry in [Citation](#citation).
- **2026.11.18** - The complete DriveSTA code release is available, including model implementations, parameter configurations, [training](docs/TRAINING.md), [inference and evaluation](docs/INFERENCE.md), and installation and data-preparation tutorials.
- **2026.11.16** - The project is now **DriveSTA**. The README and project page feature the updated paper teaser and overview, refreshed demonstrations, and synchronized resource links.
- **2026.11.15** - The initial inference and evaluation release added distributed prediction, PDMS scoring, and EPDMS replay evaluation.
- **2026.11.15** - [Trajectory libraries](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Trajectories), [four model checkpoints](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Checkpoints), and [scene-to-shard integrity manifests](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/manifests) are available on Hugging Face.

## DriveSTA at a Glance

![DriveSTA at a glance](docs/assets/images/drivesta-teaser.png)

Human driving logs record one executed trajectory per scene, while an end-to-end planner must generate and compare multiple feasible choices. **DriveSTA** turns a single demonstration into scored trajectory alternatives: we construct candidate paths, evaluate their execution, and retain diverse, high-quality targets to supervise planning. A shared Joint-Embedding Predictive Architecture (JEPA) encoder provides efficient temporal context from observed video. DriveSTA reaches **95.1 PDMS on NAVTEST** with NAVSIM-only training; DriveSTA-Scale, trained with real and synthetic data, achieves **95.6 PDMS**, along with **56.1 route completion** and **46.7 HD-Score** on HUGSIM.

## Method

![DriveSTA method overview](docs/assets/images/overview.png)

## Start here

1. [Install the environment](docs/INSTALL.md).
2. [Prepare weights, driving data and caches](docs/DATA_PREPARATION.md).
3. [Run a single-scene prediction or benchmark evaluation](docs/INFERENCE.md).
4. [Train Base or Scale and resume training](docs/TRAINING.md).

For implementation details, see [code structure](docs/CODE_STRUCTURE.md) and [configuration reference](docs/MODEL_CONFIGS.md). Trajectory construction and recovery are documented in [MINING.md](docs/MINING.md), with [download verification and selective repair](docs/DOWNLOAD_VERIFY.md).

## Quick inference

After installation, run from the repository root:

```bash
python scripts/download_assets.py --profiles base
export OPENSCENE_DATA_ROOT=/path/to/openscene
source scripts/environment.sh
python -m navsim.planning.script.run_inference \
  --profile base --token SCENE_TOKEN --split test --device cuda \
  --output outputs/prediction.json
```

Replace `SCENE_TOKEN` with a token from your test logs. The command writes eight ego-frame `(x, y, heading)` poses at 0.5-second intervals, covering four seconds. Complete released checkpoints include their model backbones, so inference requires no separate pretrained-backbone initialization. Official PDMS additionally requires maps and metric caches; see the inference guide.

## Released profiles

| Profile | Model capability | Training scenes | Checkpoint |
| --- | --- | ---: | --- |
| `base_proposal` | Proposal generation and scoring | 103,263 real | `weights/Checkpoints/base_proposal.ckpt` · [Download](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/base_s1.ckpt?download=true) |
| `base` | Proposals plus temporal refinement | 103,263 real | `weights/Checkpoints/base.ckpt` · [Download](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/base_s2.ckpt?download=true) |
| `scale_proposal` | Proposal generation and scoring | 232,672 mixed | `weights/Checkpoints/scale_proposal.ckpt` · [Download](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/scale_s1.ckpt?download=true) |
| `scale` | Proposals plus temporal refinement | 232,672 mixed | `weights/Checkpoints/scale.ckpt` · [Download](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/scale_s2.ckpt?download=true) |

The complete trajectory release contains **308,119 scenes**: 103,288 Navtrainval scenes and 204,831 SimScale scenes. The fixed Scale recipe uses 103,263 eligible real scenes plus 129,409 synthetic scenes; it does not train on the whole archive. Original data identities, scene ordering and checkpoint tensor bytes are preserved.

Reported results include **95.55 NAVTEST PDMS** for DriveSTA-Scale, **91.32 NAVTEST EPDMS / 56.13 NAVHARD EPDMS** for its proposal planner, and **56.09 route completion / 46.69 HD-Score** for the refined planner on 345 HUGSIM scenarios. These are existing experimental results, not new benchmark runs for this packaging update.

### Ultra checkpoints

| Ultra checkpoint | Epoch | NAVTEST PDMS ↑ | HUGSIM 345 RC / HD-Score ↑ | HUGSIM 436 RC / HD-Score ↑ |
| :--- | ---: | ---: | ---: | ---: |
| [S1 · Shared proposal](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/ultra_s1.ckpt?download=true) | 23 | 95.51 | 55.02 / 46.34 | 51.65 / 43.37 |
| [S2 · NAVTEST](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/ultra_s2_navtest.ckpt?download=true) | 16 | **95.95** | — | — |
| [S2 · HUGSIM](https://huggingface.co/Rtwotwo/DriveSTA/resolve/main/weights/Checkpoints/ultra_s2_hugsim.ckpt?download=true) | 11 | 95.85 | **57.71 / 48.45** | **53.55 / 44.91** |

NAVTEST covers 12,146 NAVSIM v1 scenes. The two HUGSIM columns refer to separate closed-loop evaluations. Each pair gives route completion (RC) followed by HD-Score, both on a 0–100 scale. A dash means we report the other S2 checkpoint for that benchmark.

Both S2 checkpoints started from the same S1 model. Each file is self-contained for inference. The 308k collection supplied 299,580 eligible training scenes (103,263 Navtrainval and 196,317 SimScale).

Use the downloader to fetch the checkpoint you need. The following example runs the NAVTEST model after [setup](docs/INSTALL.md).

```bash
python scripts/download_assets.py --profiles ultra_s2_navtest
source scripts/environment.sh
python -m navsim.planning.script.run_inference \
  --profile scale --checkpoint weights/Checkpoints/ultra_s2_navtest.ckpt \
  --token SCENE_TOKEN --split test --device cuda
```

For the HUGSIM weights, replace `ultra_s2_navtest` with `ultra_s2_hugsim` in both commands. For S1, use `ultra_s1` and switch the inference profile to `scale_proposal`. The profile selects the architecture and `--checkpoint` selects the trained weights.

## Dataset downloads

The released trajectory banks are hosted alongside the models on [Hugging Face](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Trajectories). Use the direct collection links below to browse the shards and metadata.

| Collection | Contents |
| --- | --- |
| [Navtrainval trajectories](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Trajectories/Navtrainval) | 103,288 scenes · 16 shards |
| [SimScale trajectories](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/weights/Trajectories/SimScale) | 204,831 scenes · 32 shards |
| [Shared metadata and indexes](https://huggingface.co/Rtwotwo/DriveSTA/blob/main/weights/Trajectories/Metadata/drivetraj_metadata.tar.gz) | 1 archive |
| [Scene and shard inventories](https://huggingface.co/Rtwotwo/DriveSTA/tree/main/manifests) | Scene lookup and per-file checksums |

The full release contains **308,119 scenes**. These banks provide trajectory supervision; obtain sensor images, driving logs, maps and evaluation caches separately. The fixed training recipes use 103,263 real scenes for Base and 232,672 real and synthetic scenes for Scale. Follow [data preparation](docs/DATA_PREPARATION.md) and [download verification](docs/DOWNLOAD_VERIFY.md) to select, verify and extract the required archives.

## Training and evaluation entry points

```bash
# Inspect a fully composed recipe without launching training.
bash scripts/training/train_drivesta.sh base_proposal --cfg job --resolve
# Learn proposals, then refine them using the matching proposal checkpoint.
bash scripts/training/train_drivesta.sh base_proposal
bash scripts/training/train_drivesta.sh base \
  agent.checkpoint_path=/path/to/proposal_checkpoint.ckpt
# Evaluate a released full model on NAVTEST.
GPUS_PER_NODE=1 bash scripts/evaluation/run_drivesta_pdm_score_evaluation.sh base
```

## Repository layout

```text
navsim/agents/drivesta/               # Agent/model, builders, encoders, decoders, losses
navsim/planning/training/drivesta/    # Data readers, Lightning modules and training runners
navsim/planning/script/              # Training, single-scene inference and PDMS entry points
navsim/planning/script/config/       # Agent, training, evaluation and checkpoint configurations
navsim/evaluate/drivesta/            # Online labels and validation helpers
scripts/training/                   # Public training launcher
scripts/evaluation/                 # Public benchmark launcher
feedback/                           # Trajectory mining and recovery (drivesta_feedback package)
tests/                              # Model, resume, launcher and release IO regression tests
docs/                               # Tutorials, project page and release manifests
weights/                            # Checkpoints, initialization backbones and trajectory archives
```

The organization follows the NAVSIM conventions used by [ChainFlow-VLA](https://github.com/AFARI-Research/ChainFlow-VLA), while DriveSTA's public model and configuration names describe its own capabilities. Historical serialized identifiers are handled only at compatibility boundaries. Third-party library names and license notices retain their original attribution.

## Citation

If you find DriveSTA useful, please cite our [paper](https://arxiv.org/abs/2611.27515):

```bibtex
@misc{rao2026drivesta,
  title={Beyond a Single Human Demonstration: Learning from Scored Trajectory Alternatives for End-to-End Driving},
  author={Xinyao Rao and Zecheng Tang and Liuxuan Sun and Zheyuan Lai and Minjun Yu and Xun Cao and Wei Li},
  year={2026},
  eprint={2611.27515},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2611.27515}
}
```

## Acknowledgements

Our code builds on [ChainFlow-VLA](https://github.com/AFARI-Research/ChainFlow-VLA), [FPD-Drive](https://github.com/CountNemoChan/FPD-Drive), [DrivoR](https://github.com/valeoai/DrivoR), and [NAVSIM](https://github.com/autonomousvision/navsim).

## License and validation

Original code is licensed under [Apache 2.0](LICENSE). See [third-party notices](third_party/README.md) for vendored code; external data and pretrained assets retain their own terms.

Current release checks and their limits are recorded in [VALIDATION.md](docs/VALIDATION.md). Full training and full benchmark reproduction are separate from release validation.
