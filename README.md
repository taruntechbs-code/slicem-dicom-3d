---
title: Slicem Api
emoji: 🐠
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: '3.11'
app_file: app.py
pinned: false
license: mit
short_description: SliceM 3D DICOM reconstruction & segmentation API
---

# SliceM — Geometry-First 3D Anatomical Reconstruction Pipeline

> **Geometry-first 3D anatomical reconstruction from DICOM (CT and MRI)**  
> Production-grade, strictly typed, modular architecture built for macOS (Apple Silicon unified memory) and Linux (12 GB NVIDIA CUDA GPUs).

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5-3178C6.svg)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 1. Overview & 5-Stop Architecture

SliceM solves common clinical pitfalls in 3D anatomical reconstruction:
1. **Unreliable DICOM Slice Ordering**: Sorting by filename or `InstanceNumber` fails on PACs exports; SliceM strictly projects `ImagePositionPatient` (0020,0032) along the acquisition normal $n = \text{IOP}_{row} \times \text{IOP}_{col}$.
2. **Gantry Tilt Distortion**: CT scanners with tilted gantries induce affine shear; SliceM calculates the shear vector from consecutive IPPs and deskews the volume into an orthogonal patient reference frame.
3. **Spacing Mismatches & Gaps**: Flags discrepancies between declared `SliceThickness` (0018,0050) and physical IPP displacement, while identifying missing slice gaps.
4. **Patient Motion Artifacts**: SliceM estimates a robust physical trajectory from reliable slice foregrounds and corrects abrupt in-plane translations. The available measurements depend on scene content and slice coverage.
5. **Mesh topology**: SliceM uses `vtkFlyingEdges3D`, VTK windowed-sinc smoothing, and optional PyMeshLab decimation and repair. Final indexed triangles are checked for defects in edge incidence, vertex links, and winding.

Mesh reports separate indexed topology from orientation and measurement eligibility. The legacy `watertight` flag means edge closure, and `manifold` indicates basic geometry and closed indexed 2-manifold checks. Both refer to newly validated meshes when `mesh_validation` is present. Older reports remain readable. Eligible surface-integral volumes and sphericity estimates are provisional. Voxel volumes are reported independently.

Self-intersection remains `not_checked`. PyMeshLab 2025.7.post1 detected crossing triangles and missed a fully contained coplanar triangle and a coplanar overlap across a shared edge. VTK 9.3.1's triangle predicate reported both an overlap and ordinary shared-edge adjacency as intersections, and missed an isolated nonadjacent point contact. VTK's surface intersection filter requires inputs without overlapping coplanar cells. These checks alone cannot certify exported surfaces. [VTK 9.3 surface intersection documentation](https://vtk.org/doc/nightly/release/9.3/html/classvtkIntersectionPolyDataFilter.html)

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────────┐     ┌───────────────────┐     ┌────────────────────────┐
│  Stop 1: Load   │ ──> │  Stop 2: Verify  │ ──> │  Stop 3: Correct  │ ──> │  Stop 4: Segment  │ ──> │  Stop 5: Inspect/Export │
│ DICOM / Phantom │     │  IPP & Tilt Q/C  │     │ Deskew & Resample │     │ Multi-Engine AI   │     │  Mesh Checks & PDF    │
└─────────────────┘     └──────────────────┘     └───────────────────┘     └───────────────────┘     └────────────────────────┘
```

---

## 2. Directory Structure

```text
slicem-dicom-3d/
├── README.md
├── scripts/
│   ├── start_slicem.sh             # Unified launcher (backend + frontend concurrent)
│   ├── check_slicer_parity.py      # 3D Slicer coordinate & geometry parity cross-check
│   ├── prepare_acdc_nnunet.py      # ACDC cardiac MRI to nnU-Net v2 dataset converter
│   └── train_acdc_nnunet.sh        # Linux 12 GB GPU nnU-Net v2 training runner
├── workspace/                      # Runtime case storage (gitignored)
│   ├── benchmarks/                 # Automated benchmark CSVs & JSON summaries
│   └── PRESET-{slug}/              # Instant demo presets (pre-computed cache)
├── backend/
│   ├── requirements.txt            # Python dependencies (SimpleITK, VTK, trimesh, fpdf2)
│   ├── app/
│   │   ├── main.py                 # FastAPI application & router mounts
│   │   ├── config.py               # WORKSPACE_DIR & server config
│   │   ├── models/schemas.py       # Strict Pydantic v2 CaseReport contract
│   │   ├── api/routes.py           # REST endpoints (cases, presets, benchmarks, export, PDF)
│   │   ├── core/
│   │   │   ├── geometry.py         # IPP sorting, gantry tilt deskew, isotropic resampling
│   │   │   ├── phantoms.py         # Synthetic DICOM CT phantom generator
│   │   │   ├── motion.py           # Physical slice-motion correction & synthetic motion injection
│   │   │   ├── segment.py          # TotalSegmentator, nnU-Net & threshold segmenter
│   │   │   ├── mesh.py             # Headless VTK Flying Edges, sinc smoothing, STL/OBJ/GLB
│   │   │   ├── analytics.py        # SignedMaurer distance map wall thickness & radiomics
│   │   │   ├── reporting.py        # Executive one-page A4 PDF case report generator
│   │   │   └── presets.py          # Deterministic demo presets (< 1s load)
│   │   └── validation/
│   │       ├── metrics.py          # DSC, MSD, HD95, Volume Error, SliceM targets
│   │       ├── mesh_accuracy.py    # Stage-by-stage analytical mesh benchmark
│   │       └── run_benchmark.py    # Multi-case CLI benchmark suite
│   └── tests/                      # Unit and integration tests
└── frontend/                       # Vite + React 18 + TypeScript + Tailwind CSS
    └── src/
        ├── App.tsx                 # Mode switcher: 5-Stop Pipeline vs Validation Dashboard
        ├── components/
        │   ├── Stepper.tsx         # 5-stop horizontal step indicator
        │   ├── StatusBadge.tsx     # Medical PASS/WARN/FAIL badge
        │   ├── MeshViewport3D.tsx  # Three.js 3D WebGL viewport (OrbitControls, raycasting)
        │   ├── InspectStep.tsx     # Quad-view (Axial/Coronal/Sagittal + 3D) & CAD export
        │   └── ValidationDashboard.tsx # Empirical benchmark runner & SVG charts
        ├── lib/api.ts              # Fully typed backend API client
        └── types/                  # Strict TS contracts (case.ts, benchmark.ts)
```

---

## 3. Quick Start

### Development Environment Setup (macOS Apple Silicon)

#### Prerequisites
- macOS 13+ (Apple Silicon M1/M2/M3/M4)
- Python 3.11+
- Node.js 18+ & npm

```bash
# 1. Clone repository
git clone https://github.com/taruntechbs-code/slicem-dicom-3d.git
cd slicem-dicom-3d

# 2. Setup Backend Virtualenv
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd ..

# 3. Setup Frontend Dependencies
cd frontend
npm install
cd ..
```

### One-Command Unified Launch

Start both the backend API and frontend development server with clean shutdown handling:

```bash
./scripts/start_slicem.sh
```

- **Frontend Application**: [http://localhost:5173](http://localhost:5173)
- **Interactive Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Backend Health Check**: [http://localhost:8000/health](http://localhost:8000/health)

### Apple Silicon Model Inference

In the private workspace, select **TotalSegmentator Full (1.5 mm)** for the five-part cached CT model or **TotalSegmentator Fast (3 mm)** for the single-model option. The display and export grid follows the corrected input; these numbers describe model inference spacing. SliceM prefers MPS when PyTorch exposes it, reports the model's execution device, and retries on CPU if the MPS worker fails. MPS runs still use CPU preprocessing and export, and PyTorch can run individual unsupported operators on CPU.

The isolated model worker uses nnU-Net's `predict_from_files_sequential` for preprocessing, inference, and export, so it does not need a multiprocessing Manager socket. Each backend process runs one model worker at a time to limit peak memory. The verified stack is PyTorch 2.15.0, TotalSegmentator 2.18.0 and nnU-Net v2.8.1. It reads existing checkpoints from `~/.totalsegmentator/nnunet/results` or `TOTALSEG_WEIGHTS_PATH`. Missing weights cause a controlled error. The worker does not download checkpoints or send inference usage statistics. No custom nnU-Net checkpoint is required for TotalSegmentator.

### Reconstruction Quality

In **Meshing Parameters**, Fast targets 40% triangle retention, Balanced 50%, and High Quality 90%. These presets act on the current segmentation. Inspect defaults to High Quality after TotalSegmentator Full and Balanced for other engines. Named profiles cap each proposed smoothing shift at 0.75 voxel in grid coordinates. They reduce movement near reversed triangles and try progressively weaker smoothing if geometry, topology, or the 2% signed volume-drift budget would be exceeded. Meshes that still fail those checks keep the extracted surface. Final decimation is checked against both the accepted smoothing surface and the extracted surface. The viewer's **Smooth Lighting** control changes shading normals while preserving vertex positions, physical measurements and exports.

---

## 4. Testing & Verification

### Running Automated Test Suite
SliceM includes unit and integration tests covering phantom generation, gantry deskewing, motion registration, segmentation, mesh topology, PDF generation, and benchmark endpoints:

```bash
test_root=$(mktemp -d)
SLICEM_WORKSPACE_DIR="$test_root/cases" PYTHONPATH=backend \
  backend/.venv/bin/python -B -m pytest --basetemp="$test_root/pytest" backend/tests/ -v
```

### Building Frontend Production Bundle
```bash
cd frontend && npm run build
```

---

## 5. Benchmarks & Validation Suite

SliceM includes an automated benchmark suite with engineering acceptance targets:
- **Dice Similarity (DSC)**: $\ge 0.90$
- **Mean Surface Distance (MSD)**: $\le 2.0\text{ mm}$
- **95th Percentile Hausdorff (HD95)**: $\le 5.0\text{ mm}$
- **Volume Error**: $\le 3.0\%$
- **Execution Runtime**: $< 300\text{ s}$ (5 min on 12 GB GPU)

### Run Synthetic Phantom Benchmark (3 Cases)
```bash
benchmark_root=$(mktemp -d)
(cd backend && .venv/bin/python -B -m app.validation.run_benchmark \
  --mode phantom --output-dir "$benchmark_root")
(cd backend && .venv/bin/python -B -m app.validation.run_benchmark \
  --mode phantom --motion-method sequential --output-dir "$benchmark_root")
```
Each run stores CSV and JSON results under `benchmarks/{run_id}/` in the selected directory. Runs initiated from the frontend **Validation Dashboard** use the configured workspace.

The three synthetic cases recorded Dice of 0.98869 (clean), 0.98768 (tilted), and 0.97775 (motion) with the robust method. The historical sequential control recorded 0.89864 on the motion case. The robust method passed the existing 0.90 Dice target and reported a maximum synthetic vector error of 1.0791 mm, which exceeded the one-voxel warning threshold. Without known shifts the residual measures deviation from an estimated trajectory. The method estimates in-plane translations where the foreground is measurable. These synthetic results establish behavior on the fixtures only.

### Run Mesh Accuracy Benchmark

```bash
(cd backend && .venv/bin/python -B -m app.validation.mesh_accuracy \
  --profiles --output "$benchmark_root/mesh-accuracy.json")
```

The mesh benchmark samples vertices and triangle centroids against analytical sphere and box surfaces in patient LPS millimetres. Its distance quantiles are one-way sample statistics. The JSON includes topology, signed and eligible mesh volumes, separate voxel volume, and face counts by stage and smoothing profile. Named-profile runs record both the proposed and accepted smoothing surfaces. Decimation stage measurements depend on the optional mesh backend.

Milder smoothing reduced absolute sphere volume error from 0.91% to 0.21% while increasing sampled p95 surface distance from 0.18 mm to 0.25 mm. SliceM keeps the published smoothing profile. Face reduction retains the smoothed surface if the candidate changes checked topology or orientation, or exceeds a 2% eligible signed volume drift relative to the smoothed surface. This budget applies to the reduction stage, and final mesh volumes remain provisional.

The original oblique-box control includes samples on both opposing faces along two axes. Counting the foreground voxels as full cells yields +17.85% volume error relative to the 6,048 mm³ analytical box. The extracted mesh has +17.28% error and the final mesh has +17.10%. The benchmark preserves this control and repeats the same reconstruction at eight midpoint offsets along the lattice diagonal, spanning one voxel interval in each axis. The final mesh error ranges from −2.90% to +3.18%, with a mean of −1.38%. This sweep measures sensitivity to grid placement. Binary labels lack the subvoxel boundary measurements needed to recover the true box from the original mask. Production meshing settings and all original fixture results are preserved.

In the preset sweep, High Quality reduced the oblique sphere's sampled p95 distance from 0.165 mm to 0.155 mm and retained 6,084 triangles compared with 3,380 for Balanced. On the oblique box, p95 increased from 0.816 mm to 0.839 mm. The profile preserves more triangle detail, with fixture-dependent accuracy.

### Compare CPU and MPS Inference

Use separate output names and the same pre-existing, authorized CT input and cached weights. Run one worker at a time. Add `--fast` to both invocations for the 3 mm comparison.

```bash
model_test=$(mktemp -d)
for device in cpu mps; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 TOTALSEG_DISABLE_STATS=1 \
    backend/.venv/bin/python -B backend/app/core/totalseg_worker.py \
    -i /path/to/authorized_ct.nii.gz -o "$model_test/labels-$device.nii.gz" \
    --ml -ta total --device "$device" --metrics "$model_test/$device.json"
done
```

The reported worker runtime includes model loading, preprocessing, inference, and label export, and excludes Python imports. Process RSS and sampled Metal driver allocations are distinct measurements and must not be added to estimate unified memory usage. The MPS sample interval is 50 ms. Compare label IDs voxel-for-voxel on the same physical grid. Agreement between devices does not measure anatomical accuracy.

One run per configuration on an Apple M5 with 24 GiB used the upstream `example_ct_sm.nii.gz` reference CT (122 × 101 × 30 at 3 mm). Full executed all five installed model parts. CPU and MPS produced identical integer labels across all 369,660 voxels within each mode, with 41 foreground labels for Full and 40 for Fast. These are observed workstation runtimes. [Reference CT sample described by NIH](https://hpc.nih.gov/apps/totalsegmentator.html)

| CT model | CPU seconds | MPS seconds | CPU peak RSS | MPS peak RSS | MPS sampled Metal peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full 1.5 mm | 366.46 | 25.67 | 13.97 GiB | 2.34 GiB | 4.51 GiB |
| Fast 3 mm | 11.49 | 2.60 | 12.74 GiB | 3.50 GiB | 3.94 GiB |

### Run Paired NIfTI Dataset Benchmark
```bash
(cd backend && .venv/bin/python -B -m app.validation.run_benchmark \
  --mode dataset --output-dir "$benchmark_root" \
  --dataset-dir /path/to/paired_cases \
  --engine intensity_otsu)
```

The dataset runner reports discovered, evaluated, rejected, and failed cases. Supply verified modality and intensity metadata for engines that require it. Run private datasets only in an authorized environment.

### Case Storage and Public Deployment

The Hugging Face Space and `SLICEM_PUBLIC_DEMO=1` serve synthetic cases only. The frontend checks `/api/capabilities` before exposing DICOM uploads. The local launcher binds the backend to loopback by default. Keep any remote private backend behind authentication and use a restricted storage location via `SLICEM_WORKSPACE_DIR`. DICOM headers and images can contain identifying data.

The private workspace accepts a ZIP or multiple DICOM files. Correction publishes the resampled spacing and enables the corrected previews. Changing the spacing and rerunning correction refreshes the previews and invalidates derived results. In Inspect, the PDF, JSON and ZIP controls download separate exports. The ZIP includes the published mesh files and report.

The private uploader limits DICOM input to 256 MiB, expanded archive data to 768 MiB, and entries to 4,096. Case stages publish under a per-case lock. Successful upstream reruns invalidate downstream artifacts. If a process stops during publication, the API blocks that case. An operator can inspect `.publication.json` and the indicated `.stage-*` directory, retain a backup, and recover a consistent generation before reopening the case.

Changes to the backend and deployment files on GitHub `main` trigger the Hugging Face sync workflow. The workflow uses a write-scoped `HF_TOKEN` and advances the Space with a Git fast-forward. Verify the workflow conclusion, the Space revision, `/health`, and the public upload capability after deployment. Build the frontend with `VITE_API_BASE_URL` set to the intended backend.

---

## 6. Cardiac MRI with nnU-Net

In a private workspace, import a **single phase** from a short-axis cine MRI stack, then run Correct and select **Cardiac MRI (ACDC Pretrained)** in Segment. For a stack that is already spatially aligned, leave slice-motion correction off. Cardiac options appear when the accepted DICOM series is marked short-axis (for example, `SAX` or `Short Axis` in Series Description or Protocol Name), a valid corrected volume exists and compatible weights are installed. Re-import earlier cases to record the short-axis flag. SliceM uses the same overlay, topology checks, patient-space mesh exports and reports for the RV cavity, LV myocardium and LV cavity. The report's segmentation task identifies the selected checkpoint.

The [MIC-DKFZ ACDC model](https://huggingface.co/MIC-DKFZ/nnUNet_acdc) and its training data are published under CC BY-NC-SA 4.0. ACDC terms restrict use to non-commercial scientific research. Cite Bernard et al. ([IEEE TMI 2018](https://doi.org/10.1109/TMI.2018.2837502)) and nnU-Net ([Nature Methods 2021](https://doi.org/10.1038/s41592-020-01008-z)) as applicable. The model was trained on end-diastole and end-systole volumes. The workflow evaluates one supplied phase at a time.

### Private checkpoint setup

Install the optional inference runtime in the backend environment if needed (`nnunetv2==2.8.1`, PyTorch and `safetensors`). Install these three files from the [pinned ResEnc M 3D full-resolution folder](https://huggingface.co/MIC-DKFZ/nnUNet_acdc/tree/24e83e8a437611ebd8929d7eb5b62e4fd359075c/Dataset027_ACDC/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres) under `~/.slicem/cardiac-models/acdc-pretrained/`:

```text
dataset.json
plans.json
fold_all/checkpoint_final.safetensors
```

The bundle uses 194.2 MiB. SliceM verifies all three file digests, runs nnU-Net sequentially on MPS when available, and retries failed MPS runs on CPU. Inference uses local files. The public demo has no cardiac inference. To use a different private model directory, set `SLICEM_CARDIAC_MODELS_DIR` to an absolute path outside the checkout. A future trained model can be placed under the separate `acdc-custom/` folder with the same layout and its own `plans.json` and `dataset.json`. The custom option requires compatible 3D full-resolution, single-channel MRI Safetensors weights with the same class IDs. It is selected independently of the official checkpoint.

### Optional ACDC training workflow

### 1. Dataset Preparation
Convert standard ACDC challenge training folders into nnU-Net v2 `Dataset501_ACDC` format:
```bash
python scripts/prepare_acdc_nnunet.py \
  --input-dir /path/to/acdc/database/training \
  --output-dir ./nnUNet_raw/Dataset501_ACDC
```

### 2. GPU Training
Run nnU-Net v2 preprocessing and 3D fullres training on a Linux 12 GB VRAM GPU:
```bash
./scripts/train_acdc_nnunet.sh
```

---

## 7. 3D Slicer Cross-Check & Physical Parity

SliceM provides a cross-check utility to verify coordinate system parity (LPS/RAS origin, spacing, bounding boxes, and volume) against 3D Slicer:

```bash
./scripts/check_slicer_parity.py --case-dir workspace/PRESET-clean-sphere/
```

### Verification Checklist:
1. Open 3D Slicer (v5.0+).
2. Drag and drop `volume_corrected.nii.gz` and `labels.nii.gz`.
3. Import `meshes/*.stl` using Slicer's Models module.
4. Verify physical 2D cross-sections: the STL surface boundary must align with the segmentation contour without any physical offset.

---

## 8. Instant Demo Presets

SliceM includes 3 deterministic pre-computed presets accessible from Stop 1 (Load) for instantaneous evaluation (< 1s load):
- **`clean-sphere`**: Clean 30 mm CT sphere phantom (all-PASS baseline).
- **`tilted-12deg`**: 12° gantry tilt, scrambled order, spacing mismatch, 1-slice gap (demonstrates deskewing and mesh reconstruction).
- **`motion-5mm`**: 5 mm slice-motion perturbed CT phantom (demonstrates in-plane motion correction).

---

## 9. Regulatory Disclaimer & Licensing

### Research & Non-Diagnostic Disclaimer
> **IMPORTANT**: SliceM outputs support medical visualization, biomechanical simulation, 3D printing research, and pre-surgical planning discussion only. **SliceM is not cleared as a medical device and is not intended for primary clinical diagnosis or direct patient treatment.**

### Third-Party Software & Licensing Notes
- **Core Pipeline**: MIT License.
- **PyMeshLab**: Licensed under GPL-3.0. SliceM uses Trimesh repair when PyMeshLab is unavailable.
- **TotalSegmentator**: Licensed under Apache 2.0; please note that specific sub-models may have academic non-commercial terms.
