# DepthStage: iPhone Virtual Production Pipeline

**Record yourself anywhere with an iPhone Pro and come out standing in a 3D studio, with the camera move intact.**

DepthStage is an iPhone recorder plus a Mac pipeline. The phone films you with the front camera while the rear camera and LiDAR watch the room behind the phone. The Mac works out how the phone moved, cuts you out with hair detail, renders a 3D room from the same moving camera, and puts you in it with matching light.

![Wireframe, clay and final render of the same handheld camera move](docs/set-reel.gif)

*The virtual set through the solved camera of a real handheld take: tracking grid, clay, final render. [Full-quality MP4](docs/set-reel.mp4).*

![Hair edge cleanup on a synthetic subject](docs/edge-demo.png)

*The hair-edge step on a synthetic subject. A plain composite drags the bright wall along with every strand. DepthStage solves for the real hair colour first.*

> The demos contain no footage of a person on purpose. My test takes show my face and my home, so they are not in this repo.

## Contents

- [Why it exists](#why-it-exists)
- [How it works, step by step](#how-it-works-step-by-step)
- [Measured results](#measured-results)
- [Run it](#run-it)
- [Record your own take](#record-your-own-take)
- [Code map](#code-map)
- [Problems that were hard](#problems-that-were-hard)
- [Limits](#limits)
- [Models, assets and credits](#models-assets-and-credits)

## Why it exists

I wanted good-looking talking-head videos without a good-looking room. A green screen or a "remove background" button gives a flat picture stuck behind you: turn the phone and the illusion breaks, and the hair has a halo.

A shot looks real when four things agree:

1. **Camera:** the background moves exactly as the phone moved.
2. **Edges:** hair and fingers keep their detail, without the old wall's colour.
3. **Light:** the light on the face comes from where the virtual window is.
4. **Lens:** focus, motion blur and grain match.

An iPhone Pro already has the sensors to measure the first three. DepthStage records them all at once.

## How it works, step by step

```
iPhone                                Mac
front video + TrueDepth  ──┐   ┌─> 1 solve camera ──> 2 fix drift ─┐
rear video  + LiDAR        ├──>┤                                   ├─> 5 render set ─> 6 clean edges, relight, composite ─> 7 verify
motion sensor (100 Hz)   ──┘   └─> 3 cut out person   4 find lights┘
```

**0. Capture (`Phone/`).** A SwiftUI and AVFoundation app runs both cameras through one `AVCaptureMultiCamSession`. It saves two videos, two 16-bit depth streams, motion samples, exposure data and the factory lens calibration, all on one clock. Digital stabilisation is off, because it would shift the picture away from the depth map. A Metal viewer lets you scrub a take on the phone as a surface, points or wireframe.

**1. Solve the camera (`solve.py`, `calibration.py`).** The front camera mostly sees a face, which is useless for tracking a room. So the *rear* camera does the tracking. Features matched between rear frames get real distances from LiDAR, and the motion sensor supplies rotation. The result is a six-degree-of-freedom path for the front camera, in metres.

**2. Remove drift (`loop_closure.py`, `path_refine.py`).** Small errors add up, so after a full turn the same wall lands in two places. DepthStage finds moments when the camera sees the same spot again and adjusts the whole path, together with the motion sensor's bias, until they line up.

**3. Cut out the person (`matte.py`, `subject.py`, `hair_matte.py`).** Three models and one sensor each cover what the others miss:
- BiRefNet makes the first high-resolution mask.
- TrueDepth removes anything physically behind you, including mirror reflections, and restores hands the image model dropped.
- SAM 2.1 keeps the same person selected from frame to frame.
- ViTMatte refines hair at native resolution, in tiles that blend without seams.
- Optical flow then steadies the mask over five frames, only where the motion is trustworthy.

**4. Find the lights (`light_probe.py`).** Both cameras and their exposure values are combined into an HDR map of the real room. From it DepthStage estimates where the window and lamps are, their colour temperature, and the contrast between lit and shadow sides.

**5. Render the set (`Studio/studio_render.py`).** A script builds the room in Blender and turns it so its window sits where your real window was. Cycles renders it through the solved camera with matching lens, focus distance from TrueDepth, and real motion blur.

**6. Finish (`finish.py`, `relight.py`).** Edge pixels are a mix of you and the old wall. A multi-level solver separates the two colours in linear light. The face is then relit using surface normals from TrueDepth, bright windows wrap slightly around the edges, and the background gets the camera's grain.

**7. Verify (`verify.py`).** Every output frame is decoded and checked for size and blank frames, the length must match, and the audio must be bit-for-bit the original.

Extras: `reconstruct.py` and `room_scan.py` export the face and the room as `.usdz`, `.glb` and `.ply`. `vfx_breakdown.py` cuts a layer-by-layer breakdown reel.

## Measured results

From one 50-second handheld take (1,512 frames, iPhone 16 Pro Max, 1080p, 30 fps):

| What | Result |
|---|---|
| Tracking error between matched rear views | 1.04 px median over 2,620 view pairs |
| Drift when the camera returns to the same spot | 42.9 mm → 13.8 mm median, 1,328 mm → 37 mm at the 90th percentile |
| LiDAR room scan against 76 depth maps left out of the scan | 12.6 mm median difference, 273,103 triangles |
| Hair-edge colour error on the synthetic demo above | 34.1 → 11.7 on a 0–255 scale (66% lower) |

The first three measure how well the result agrees with the recording. They don't measure absolute accuracy, and one take is a small sample. The last one uses a drawn subject with a deliberately degraded mask; `demo/edge_demo.py` reproduces it.

## Run it

You need an Apple Silicon Mac, Python 3.12, `ffmpeg`, and Blender 5.x.

```bash
git clone https://github.com/aryanjsingh/depthstage && cd depthstage
python3.12 -m venv .venv && .venv/bin/pip install -r Mac/requirements.txt

.venv/bin/python Tests/test_pipeline.py     # 10 tests, a few seconds, no downloads
.venv/bin/python demo/edge_demo.py          # the hair-edge demo
```

Render the studio through the sample camera path, no iPhone needed:

```bash
.venv/bin/python Scripts/fetch.py --assets  # about 90 MB of CC0 assets
/Applications/Blender.app/Contents/MacOS/Blender -b -P Studio/studio_render.py -- \
  --camera samples/Camera.json --output Work/sample --heading 121 --frames 0,120 --scale 0.5 --samples 16
```

Add `--render-mode clay` or `--render-mode wireframe` for the other passes.

## Record your own take

**Phone.** You need a Pro iPhone with rear LiDAR (12 Pro or newer). The app checks at launch whether your model can run both depth cameras together. I have only tested the 16 Pro Max.

1. Create `Signing.local.xcconfig` with `DEVELOPMENT_TEAM = <your team id>` and your own `PRODUCT_BUNDLE_IDENTIFIER`.
2. Open `DepthStage.xcodeproj` and run it on the phone.
3. Face a window, keep both lenses clear, record, then copy the take folder to the Mac.

**Mac.**

```bash
.venv/bin/python Scripts/fetch.py           # adds about 1 GB of model weights
.venv/bin/python Mac/render.py "path/to/Take" --rooms Studio3D --out Renders/MyTake
```

Each stage is cached, so changing the room does not redo the tracking or the mask. `render.py --help` lists the options. For 3D scan export, also install `Mac/requirements-3d.txt`.

## Code map

| Folder | What is inside |
|---|---|
| `Phone/` | Swift app: dual-camera capture, depth recording, Metal depth viewer |
| `Mac/` | Python pipeline: tracking, matting, lighting, compositing, checks |
| `Studio/` | Blender scene builder and renderer |
| `Tests/` | Pipeline tests, plus Swift checks for the depth and Metal code |
| `demo/`, `samples/`, `docs/` | Person-free demos and a sample camera path |
| `Scripts/fetch.py` | Downloads weights and assets |

## Problems that were hard

- **The room tore in half.** After a full turn, the same curtains appeared twice in the scan. Two causes: a flipped sign on the accelerometer when tracking was weak, and no loop closure.
- **A second person showed up.** The image model kept a mirror reflection. TrueDepth showed it was much farther away, so depth now has a veto.
- **Hands disappeared up close.** TrueDepth returns zero at very short range, which punched holes in the palm. Zero now means "unknown", not "background".
- **The light came from the wrong side.** The virtual window's area light pointed out of the building. The relighting maths was right; its input was wrong.

## Limits

- Not real time. Matting and rendering a 50-second take takes an hour or more on a laptop.
- LiDAR is weak on glass, mirrors and very close surfaces.
- Fast hands in dim light are already blurred in the recording, so no mask can fully fix them.
- Matting is built for one to three people. Multi-person handling is covered by synthetic tests, not real takes yet.

## Models, assets and credits

None of these are stored here. `Scripts/fetch.py` downloads them from their owners.

| Used for | Source | Licence |
|---|---|---|
| First mask | [BiRefNet HR matting](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting) | MIT |
| Hair refinement | [ViTMatte-B, Distinctions-646](https://huggingface.co/hustvl/vitmatte-base-distinctions-646) | Apache 2.0 |
| Keeping track of the person | [SAM 2.1 Hiera Small](https://github.com/facebookresearch/sam2) | Apache 2.0 |
| Furniture, textures, skies | [Poly Haven](https://polyhaven.com) | CC0 |

Public matting weights can carry research-only terms from their training data, so check them before any commercial use.

The idea came from [Ryan Vogel's](https://x.com/ryanvogel) iPhone virtual-set videos. This is my own take on it, not affiliated with that work.

Code © 2026 Aryan J Singh. See [LICENSE](LICENSE).
