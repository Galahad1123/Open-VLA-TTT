<div align="center">
  <img src="media/logo.png" width="150" alt="Open-VLA-TTT logo">
  <h1>Open-VLA-TTT</h1>
  <p><strong>Test-time memory for vision-language-action models</strong></p>
  <p><a href="README.md">中文</a> · English</p>
  <p><a href="README.md#ttt-机制原理">TTT principles (中文)</a> · <a href="#method-overview">Method overview</a> · <a href="#memory-variants">Memory variants</a> · <a href="#documentation">Documentation</a> · <a href="docs/portable-training.md">Quick start</a></p>
</div>

## Overview

How can a robot use past observations across successive decisions? Open-VLA-TTT explores differentiable fast-weight memory on Evo-1 and Evo1-GR00T-style VLA backbones, studying where memory connects, how it is read and written, and how its updates interact with action generation.

An independent LeRobot policy plugin organizes the baselines and memory variants, with sequence sampling, TBPTT, episode-state management and training/evaluation entry points. Individual guides document implementation semantics and limitations. The figures illustrate designs, not task-performance results.

## Method overview

### Evo1-GR00T-style backbone

Vision-language context and robot state condition an action expert that generates action chunks through flow matching. This memory-free backbone provides a common starting point for memory integration and comparisons.

[![Evo1-GR00T-style backbone](media/evo1-groot.svg)](media/evo1-groot.svg)

<p align="center"><a href="docs/evo1-groot-baseline.md">Backbone design, initialization and training</a></p>

### MAC · MAG · MAL: memory inside the VLM

Context augmentation, parallel gating and pre-attention transformation provide three ways to connect fast-weight memory to the vision-language model. Shared memory components support distinct connection and read/write structures.

[![MAC, MAG and MAL mechanisms](media/mac-mal-mag.svg)](media/mac-mal-mag.svg)

<p align="center"><a href="docs/titans.md">Connections and update rules</a> · <a href="configs/ttt/README.md">Configuration and ablations</a></p>

### AQMem · T²Mem-style: observation memory and action generation

An observation branch writes memory, while different queries and interfaces expose its contents to action generation. Observation updates are separated from action denoising; action tokens, proprioception and flow time do not enter this branch's memory write path.

[![AQMem and T²Mem-style observation memory](media/aqmem-t2mem.svg)](media/aqmem-t2mem.svg)

<p align="center"><a href="docs/observation-memory.md">Observation clocks, read/write protocols and interfaces</a></p>

## Memory variants

| Variant | Connection | Mechanism | Guide |
| --- | --- | --- | --- |
| RoboTTT | Action expert, between attention and FFN | Update-then-read with sequence state and cumulative denoising updates | [RoboTTT](docs/robottt.md) |
| MAC | VLM attention context | Retrieve old memory as K/V prefixes; write attention outputs, then read and gate | [Titans-style connections](docs/titans.md) |
| MAG | Parallel to VLM attention | Attention and memory process the same input, followed by gated fusion | [Guide](docs/titans.md) |
| MAL | Before VLM attention | Memory readouts become attention inputs | [Guide](docs/titans.md) |
| AQMem | After action attention, before FFN | Action-attention outputs query observation memory | [Observation memory](docs/observation-memory.md) |
| T²Mem-style | Observation interfaces and subsequent action attention | VL summaries query memory; retrieved features enter interfaces consumed by the next attention layer | [Guide](docs/observation-memory.md) |

These names refer to adaptations in this project. Differences from the original methods are documented in the respective guides.

## Documentation

**Start here:** [Portable training](docs/portable-training.md) → [Machine configuration template](configs/machine.example.toml) → [Baseline training and evaluation](docs/baselines.md).

Most detailed guides are maintained in Chinese; this English overview links to the same authoritative documents.

| Topic | Entry points | Coverage |
| --- | --- | --- |
| TTT principles | [Derivation and intuition (Chinese)](README.md#ttt-机制原理) | k/v writes, gradients, query retrieval, inner/outer loops and numerical examples |
| Complete usage guide | [Usage guide](docs/usage-guide.md) | Full original README: installation, training/resume, checkpoint conversion, rollout, tests and processor compatibility |
| Deployment | [Portable setup](docs/portable-training.md) · [Machine profile](configs/machine.example.toml) | Model, data, cache and output paths |
| Backbones | [Evo1-GR00T](docs/evo1-groot-baseline.md) · [Evo-1 snapshot](docs/evo1-snapshot.md) | Independent policies, initialization and local source organization |
| Memory mechanisms | [RoboTTT](docs/robottt.md) · [MAC/MAG/MAL](docs/titans.md) · [AQMem/T²Mem](docs/observation-memory.md) | Connections, state lifecycle and read/write semantics |
| Configuration | [TTT configuration](configs/ttt/README.md) | Memory inputs, update rules and ablations |
| Sequence and episode training | [Training guide](docs/episode-parallel-training.md) | Full episodes, alternating optimization and single-/multi-GPU entry points |
| Evaluation | [Baseline guide](docs/baselines.md) · [RoboMME memory evaluation](docs/robomme-memory-evaluation.md) | Isolated environments, server-client evaluation and protocols |
| Validation records | [Experiment documents](docs/experiments) · [GPU resource and resume record](docs/experiments/2026-10-12-bptt-resource-validation.md) | Existing validation evidence and its scope |
| Provenance | [UPSTREAM](UPSTREAM.md) · [LICENSE](LICENSE) | Pinned versions, import adaptations and licensing |

Version constraints, legacy single-environment evaluation, download conventions and processor restoration details remain in the [complete usage guide](docs/usage-guide.md). Run documented commands from the repository root unless stated otherwise.

## Acknowledgements and license

Built on LeRobot, Evo-1 and related memory research. This project is not affiliated with Hugging Face, the Evo-1 authors or their associated institutions. Imported Evo-1 code retains its original license and copyright notices. Model weights and datasets are not bundled.

Licensed under [Apache-2.0](LICENSE). See [UPSTREAM.md](UPSTREAM.md) for exact upstream versions and adaptation details, and the mechanism guides for method references.
