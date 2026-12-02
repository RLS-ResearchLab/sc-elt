# Architecture

This document describes how the code is organised and why. Diagrams use UML notation
rendered with Mermaid (GitHub shows them natively).

**Design rules**

1. **One concept, one place.** Anything that varies by configuration (model family, objective,
   sampler, dataset, schedule) is selected **once**, through a registry, and is then used through
   a common interface. There are no `if name == "..."` chains spread over the code base.
2. **Polymorphism where behaviour varies, plain functions where it does not.** Classes with an
   abstract interface are used for things that carry state or several related operations
   (`Stage`, `Objective`, `Sampler`, `Evaluator`). Stateless choices (beta schedule, LR schedule,
   distillation loss) are plain functions in a `Registry`.
3. **Modules by responsibility, not by size.** A folder groups several closely related files;
   a single concept stays a single file.
4. **Checkpoint compatibility.** Parameter names of all `nn.Module`s are part of the public
   contract: checkpoints trained before the refactor must keep loading (enforced by a test).

---

## 1. Package diagram

```mermaid
flowchart TB
    subgraph scripts["scripts/ (command line entry points)"]
        train["train.py"]
        cache["build_latent_cache.py"]
        gen["generate.py"]
        sweep["eval_loop_counts.py"]
    end

    subgraph sc_elt["src/sc_elt (library)"]
        training["training/<br/>stages · objectives · trainer · optim · checkpoint"]
        evaluation["evaluation.py"]
        inference["inference.py"]
        diffusion["diffusion/<br/>gaussian · samplers"]
        models["models/<br/>layers · vae · dit"]
        losses["losses.py"]
        data["data/<br/>datasets · loaders · latent_cache"]
        core["config.py · registry.py · utils.py"]
    end

    train --> training
    cache --> data
    gen --> inference
    sweep --> inference
    sweep --> data

    training --> evaluation
    training --> inference
    training --> losses
    training --> data
    evaluation --> inference
    inference --> diffusion
    inference --> models
    diffusion --> models
    training --> core
    models --> core
    data --> core
```

Dependencies point downwards only: `models` know nothing about training, `diffusion` knows
nothing about datasets, and `scripts/` contain argument parsing only.

| Package / module | Responsibility |
|---|---|
| `config.py` | Load a base YAML file and deep-merge a stage YAML file into it |
| `registry.py` | `Registry`: name → class/function, used by every configurable choice |
| `utils.py` | Seeding, EMA, image (de)normalisation, label sampling, latent scaling factor |
| `data/` | Datasets (image folders, Parquet shards, cached latents), data loaders, latent-cache builder |
| `models/` | Transformer layers, ViT-VAE, DiT and Looped-DiT |
| `diffusion/` | Gaussian forward process and noise schedules; DDPM/DDIM samplers and classifier-free guidance |
| `losses.py` | VAE loss, diffusion regression loss, distillation losses |
| `inference.py` | Generate images (sample latents + decode); load a trained checkpoint for inference |
| `evaluation.py` | Evaluators: reconstruction MSE, reconstruction FID, generation FID |
| `training/` | Stages, training objectives, the single `Trainer`, optimisers/schedulers, checkpoints |

---

## 2. Class diagrams

### 2.1 Models

```mermaid
classDiagram
    direction LR
    class MultiHeadAttention {
        +qkv: Linear
        +out_proj: Linear
        +forward(x) Tensor
        #rotate(q, k) (Tensor, Tensor)
    }
    class RoPEAttention {
        #rotate(q, k) (Tensor, Tensor)
    }
    MultiHeadAttention <|-- RoPEAttention

    class VAE {
        +encoder: VAEEncoder
        +decoder: VAEDecoder
        +forward(x) dict
    }
    class DiT {
        +x_embedder
        +t_embedder
        +y_embedder
        +backbone: DiTBackbone
        +final_layer: FinalLayer
        +forward(z, t, y) DiTOutput
        #run_backbone(x, c, loops, readout) (Tensor, dict)
    }
    class LoopedDiT {
        +loop_steps: int
        #run_backbone(x, c, loops, readout) (Tensor, dict)
    }
    class DiTOutput {
        <<dataclass>>
        +eps: Tensor
        +var: Tensor | None
        +intermediate: dict~int, Tensor~
    }
    DiT <|-- LoopedDiT
    DiT ..> DiTOutput : returns
    VAE *-- TransformerBackbone
    DiT *-- DiTBackbone
    TransformerBackbone o-- MultiHeadAttention
    DiTBackbone o-- MultiHeadAttention
```

`RoPEAttention` overrides only how queries and keys are rotated. `LoopedDiT` overrides only how
the backbone is applied (several passes over shared weights, optionally reading out
intermediate loops). Every model returns a `DiTOutput`, so callers never inspect tuple shapes.

### 2.2 Training: stages and objectives

```mermaid
classDiagram
    direction TB
    class Trainer {
        +stage: Stage
        +objective: Objective
        +fit()
        -optimizer_step(loss)
        -evaluate(step)
    }
    class Stage {
        <<abstract>>
        +best_metric: str
        +build_model()* Module
        +build_train_loader()* DataLoader
        +build_objective()* Objective
        +build_evaluators()* dict
        +sample_images(model) Tensor | None
        +checkpoint_extras() dict
    }
    class VAEStage
    class DiTStage {
        +vae: VAE
        +diffusion: GaussianDiffusion
        +scaling_factor: float
    }
    class LoopedDiTStage {
        +build_objective() Objective
    }
    Stage <|-- VAEStage
    Stage <|-- DiTStage
    DiTStage <|-- LoopedDiTStage

    class Objective {
        <<abstract>>
        +__call__(model, batch, step)* dict
    }
    class VAEObjective
    class DiffusionObjective
    class ILSDObjective {
        +loop_strategy
        +weight_schedule
        +distill_loss
    }
    Objective <|-- VAEObjective
    Objective <|-- DiffusionObjective
    DiffusionObjective <|-- ILSDObjective

    Trainer o-- Stage
    Trainer o-- Objective
    Stage ..> Objective : creates
```

A `Stage` knows everything that is specific to one model family: how to build the model,
what data it trains on, which objective and evaluators it uses, and which metric selects the
best checkpoint. The `Trainer` is a single class that only knows the generic loop. Adding a
new model family means adding one `Stage` subclass and registering it.

The `Objective` computes the loss dictionary of one batch. `ILSDObjective` extends the
diffusion objective with inter-loop self-distillation; whether it is used is decided once,
in `LoopedDiTStage.build_objective`, from `elt.enabled`.

### 2.3 Diffusion sampling and evaluation

```mermaid
classDiagram
    direction LR
    class Sampler {
        <<abstract>>
        +diffusion: GaussianDiffusion
        +sample(model, shape, y, num_steps) Tensor
        +timesteps(num_steps)* Tensor
        +step(x, t, t_prev, out)* Tensor
    }
    class DDPMSampler
    class DDIMSampler {
        +eta: float
    }
    Sampler <|-- DDPMSampler
    Sampler <|-- DDIMSampler

    class ClassifierFreeGuidance {
        +model
        +scale: float
        +forward(z, t, y) DiTOutput
    }
    class FixedLoops {
        +model: LoopedDiT
        +loops: int
        +forward(z, t, y) DiTOutput
    }

    class ImageGenerator {
        +model
        +vae
        +sampler: Sampler
        +scaling_factor: float
        +generate(n, labels, guidance, loops) Tensor
    }
    ImageGenerator o-- Sampler
    ImageGenerator ..> ClassifierFreeGuidance : wraps model
    ImageGenerator ..> FixedLoops : wraps model

    class Evaluator {
        <<abstract>>
        +evaluate(model)* EvalResult
    }
    class ReconstructionEvaluator
    class ReconstructionFIDEvaluator
    class GenerationFIDEvaluator
    Evaluator <|-- ReconstructionEvaluator
    Evaluator <|-- ReconstructionFIDEvaluator
    Evaluator <|-- GenerationFIDEvaluator
    GenerationFIDEvaluator o-- ImageGenerator
```

`ClassifierFreeGuidance` and `FixedLoops` are decorators: they wrap a model and expose the same
`forward(z, t, y)` interface, so samplers stay unaware of guidance and loop counts.
`ImageGenerator` is the single place where latents are sampled and decoded to images; it is
used by training-time sampling, FID evaluation and both scripts.

---

## 3. Sequence diagrams

### 3.1 One training step (ELT)

```mermaid
sequenceDiagram
    participant T as Trainer
    participant O as ILSDObjective
    participant D as GaussianDiffusion
    participant M as LoopedDiT
    participant A as Accelerator

    T->>O: objective(model, batch, step)
    O->>D: add_noise(latents)
    D-->>O: x_t, t, noise
    O->>O: readout = loop_strategy(loop_steps)
    O->>M: model(x_t, t, y, readout)
    M-->>O: DiTOutput(eps, intermediate)
    O->>O: loss = MSE(eps, noise) + λ(step)·Σ distill(intermediate_k, sg(eps))
    O-->>T: {loss, diffusion, elt}
    T->>A: backward(loss)
    T->>A: clip, optimizer.step, scheduler.step, zero_grad
    T->>T: ema.update(model)
```

### 3.2 Generating images

```mermaid
sequenceDiagram
    participant S as Script / Evaluator
    participant G as ImageGenerator
    participant Smp as DDIMSampler
    participant M as Model (wrapped)
    participant V as VAE decoder

    S->>G: generate(n, labels, guidance, loops)
    G->>G: wrap model: FixedLoops, ClassifierFreeGuidance
    G->>Smp: sample(model, shape, y, num_steps)
    loop each timestep
        Smp->>M: forward(x, t, y)
        M-->>Smp: DiTOutput
        Smp->>Smp: x = step(x, t, t_prev, out)
    end
    Smp-->>G: latents
    G->>V: decoder(latents / scaling_factor)
    V-->>G: images in [-1, 1]
    G-->>S: images in [0, 1]
```

---

## 4. Activity diagram: the full pipeline

```mermaid
flowchart TD
    A([Start]) --> B[Train ViT-VAE<br/>scripts/train.py + configs/vae.yaml]
    B --> C[Encode dataset to latent cache<br/>scripts/build_latent_cache.py]
    C --> D{Which variant?}
    D -->|baseline| E[DiT-B<br/>configs/dit.yaml]
    D -->|looped, no ILSD| F[Looped-DiT-B<br/>configs/looped_dit.yaml]
    D -->|looped + ILSD| G[ELT<br/>configs/elt.yaml]
    E --> H[Generate / evaluate<br/>scripts/generate.py]
    F --> H
    G --> H
    G --> I[Loop-count sweep<br/>scripts/eval_loop_counts.py]
    H --> Z([End])
    I --> Z
```

---

## 5. Extending the code

| To add… | Do this |
|---|---|
| A model family | Subclass `Stage`, decorate it with `@STAGES.register("name")`, register the model builder in `MODELS` |
| A training objective | Subclass `Objective` (or `DiffusionObjective`) and return it from the stage's `build_objective` |
| A sampler | Subclass `Sampler`, implement `timesteps` and `step`, register it in `SAMPLERS` |
| A dataset | Write a builder function and register it in `DATASETS` |
| A noise / LR / ILSD-weight schedule | Write a function and register it in the corresponding registry |
| An evaluator | Subclass `Evaluator` and return it from the stage's `build_evaluators` |
