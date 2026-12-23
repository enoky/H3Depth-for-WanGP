# Training data

The D10 depth LoRA and its depth heads were trained only on synthetic video with rendered depth. Thank you to everyone
who made and shared these datasets. Clips were cut, resized and combined (cuts, grids, overlays, on-screen text,
flares) for training; no dataset files are included in this package.

| Dataset | Licence | Clips |
|---|---|---|
| NVIDIA SDG-SynHuman | OpenMDW-1.1 | 10,653 |
| NVIDIA Physical Interaction (PhyXSim) | OpenMDW-1.1 | 4,007 |
| Microsoft SynthHuman (DAViD, ICCV 2025) | CDLA-Permissive-2.0 | 1,552 |
| TartanAir (v1 + v2) | CC BY 4.0 | 3,394 |
| UrbanSyn | CC BY-SA 4.0 | 3,258 |
| MegaSynth | MIT | 2,925 |
| InFlux++ Synth (princeton-vl) | CC BY 4.0 | 2,921 |
| stereo-dataset / StereoGenBench | CC BY 4.0 | 2,781 |
| own Blender actor renders: Objaverse animals (CC BY 4.0, ATTRIBUTION_objaverse_d10.md), MPFB2 people (CC0 assets), CMU mocap, Poly Haven props (CC0) | mixed, all permissive | 2,558 |
| NVIDIA SmartSpaces | CC BY 4.0 | 2,532 |
| TransPhy3D (Daniellesry/TransPhy3D) | Apache-2.0 | 2,231 |
| Hypersim (Apple) | CC BY-SA 3.0 | 1,739 |
| TartanAir (side cameras) | CC BY 4.0 | 838 |
| TartanGround | CC BY 4.0 | 566 |
| BlinkVision | CC BY-SA 4.0 | 476 |
| Spring (Blender open movie data) | CC BY 4.0 | 320 |
| own Blender renders (Poly Haven + ambientCG assets; JangaFX EmberGen VDB smoke/fire, CC0) | CC0 assets | 290 |
| own Blender particle renders | CC0 assets | 226 |
| Spring (rotated) | CC BY 4.0 | 77 |
| own Blender spark renders | CC0 assets | 68 |
| own Infinigen render | BSD (generator) | 2 |

- The 3D animal models in our own renders are credited one by one in `ATTRIBUTION_objaverse_d10.md`.
- CMU motion capture: "The data used in this project was obtained from mocap.cs.cmu.edu."
- Base model: MiniMax H3, under the MiniMax H3 Community License Agreement.
