# tlt12-ldm

This repo studies which information frozen predictive (JEPA-style) representations keep. We train latent
diffusion models on the TLT12 video dataset and condition them on representations from a recurrent predictive
learning (RPL) model. A linear probe shows what is linearly decodable from a representation. A conditional
generator shows what is decodable in general. If the model can draw the right object from the representation
alone, the information is there, even when a linear probe misses it.

Semester project in the [Zenke Lab](https://zenkelab.org/) at the Friedrich Miescher Institute, Basel.

## Setup

TLT12 contains 32-frame clips at 128×128 of 12 object classes, with 10 objects per class. Each frame comes with
known scene factors such as object rotation and position, floor colour, and spotlight direction and colour.

Frames are encoded with the frozen Stable Diffusion VAE (`sd-vae-ft-mse`) into 4×16×16 latents. The diffusion
model is a 66M-parameter UNet trained with v-prediction and a cosine schedule. We sample with 50 DDIM steps and
classifier-free guidance (w = 2). During training the condition is dropped 15% of the time, and we keep EMA
weights.

The representation comes from a frozen RPL checkpoint (`RPL_VIC`). Its encoder maps each frame to `z`, and an
LSTM integrates past frames into a context `c`. We condition the diffusion model on `c`.

## Models

| Model | Condition per frame | Purpose |
|---|---|---|
| GT | class + ground-truth scene factors and their velocities | reproduction and reference for factors |
| GT+obj | GT + object id | baseline that also knows object identity |
| RPL | RPL context `c` (256-d) | test what `c` contains |

All models generate a video frame by frame. Each frame is sampled independently from its own condition, so any
consistency across frames has to come from the condition and not from the generator. We run every model twice,
once with independent noise per frame and once with one noise shared across the clip. All models use the same
noise.

## Results

The frame model reaches an FID of 16.88, matching the reference. The table shows frame-by-frame generation on
300 validation clips after 80k training steps, scored by a CNN probe trained on real latents.

| Setting | class acc | object acc | consistency | switches | jerk | track err |
|---|---|---|---|---|---|---|
| real data | 0.995 | 0.991 | 0.991 | 0.000 | 0.125 | 0.162 |
| RPL, independent noise | 0.991 | 0.966 | 0.966 | 0.017 | 0.199 | 0.195 |
| RPL, shared noise | 0.990 | 0.965 | 0.965 | 0.017 | 0.139 | 0.196 |
| GT, independent noise | 0.995 | 0.097 | 0.259 | 0.737 | 0.253 | 0.161 |
| GT, shared noise | 0.996 | 0.098 | 0.416 | 0.747 | 0.141 | 0.161 |

Generating from `c` alone gives the right object in 97% of frames, while the GT model, which never sees object
identity, stays at chance (0.10). Generated frames also reach 0.99 class accuracy, compared with 0.92 for a linear
probe on `c`, so `c` holds more than a linear readout shows. Object rotation is not linearly decodable from `c`.

## Repository layout

```
src/tlt12ldm/   library code (data loading, VAE latents, UNet, diffusion, conditioning, RPL wrapper, metrics)
scripts/        entry points for encoding, training, evaluation and GIFs
configs/        training configs (*_smoke.yaml are short test runs)
slurm/          SLURM job scripts
tests/          pytest unit tests
```

## Acknowledgements

Supervised by Fabian and Michael in Friedemann Zenke's group. The RPL model and TLT12 dataset come from the
lab's RPL work, and the VAE is from Stable Diffusion.