# FLiTo (Apple, image→3D) on a clean Debian — setup guide

[Русская версия](README.ru.md)

Goal: get the FLiTo demo running on a stock Debian install (upload an image → get a 3D model, web UI on :7860).
Verified on 23.12.2026 on a NucBox 395 (Strix Halo / Radeon 8060S / gfx1151). The NVIDIA path follows Apple's official scheme.

No model or code conversion is required: checkpoints are public and everything downloads automatically.

- Code: https://github.com/apple-aiml-research/ml-flito
- Weights: https://huggingface.co/apple/FLiTo (Apple ML Research license — non-commercial research only)

## 0. Requirements
- Debian 12/13 (trixie ships kernel 6.12 — required for gfx1151; on bookworm with Strix Halo, use a backports kernel 6.12+).
- GPU: NVIDIA (path A) or AMD Strix Halo gfx1151 (path B). 16+ GB VRAM/system memory is comfortable (3.4 GB bf16 model + decoders).
- Disk: ~25 GB free (code + weight caches ~2 GB + checkpoints 3.4–8.5 GB + environment 5–10 GB).
- Network: first launch pulls ~2.5 GB from HuggingFace/torchhub (TRELLIS ss_enc/ss_dec, DINOv2, vgg16-LPIPS, u2net).

## 1. System packages (both paths)
```bash
sudo apt update
sudo apt install -y python3-venv python3-dev build-essential git cmake ninja-build curl
```

## 2. Code + submodules (both paths)
```bash
mkdir -p ~/flito && cd ~/flito
git clone https://github.com/apple-aiml-research/ml-flito.git
cd ml-flito
git submodule update --init --depth 1 third_party/TRELLIS
git -C third_party/TRELLIS submodule update --init --recursive   # nested flexicubes — REQUIRED
```

## 3. Checkpoints (both paths)
```bash
mkdir -p ~/flito/checkpoints && cd ~/flito/checkpoints
wget https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_4step_dmdinit.ckpt   # 3.4 GB, best default
# optional: flito_1step.ckpt (3.8 GB, fast), flito_teacher_fm.ckpt (highest quality, slow)
```

---

## Path A — NVIDIA (recommended, official scheme)
```bash
cd ~/flito
python3 -m venv venv-flito
source venv-flito/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e "ml-flito[infer]"
pip install -e ml-flito/libraries/plibs -e ml-flito/libraries/blender_rendering
pip install onnxruntime open3d spz pytorch3d   # not pulled by [infer] / prebuilt wheels exist
```
Then go to step 6 (verification) and step 7 (launch).

## Path B — AMD Strix Halo (gfx1151), ROCm 10.2 without a container
Validated on Ubuntu 26.04 / Python 3.14. On Debian 13 (Python 3.13) the same commands apply;
if the wheel index has no build for your Python (`pip index versions torch --index-url ...`), install Python 3.13/3.14 via apt/deadsnakes.

```bash
cd ~/flito
python3 -m venv venv-flito
source venv-flito/bin/activate
pip install --upgrade pip

# 1) torch for ROCm 10.2 (self-contained SDK — system /opt/rocm NOT required)
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1151]" "torchvision[device-gfx1151]" torchaudio

# 2) devel components (hipcc + device library) — rocm-sdk init is REQUIRED
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ rocm-sdk-devel
rocm-sdk init

# 3) FLiTo itself
pip install -e "ml-flito[infer]"
pip install -e ml-flito/libraries/plibs -e ml-flito/libraries/blender_rendering
pip install onnxruntime open3d

# 4) pytorch3d (built from source; needs C++20 — patched in setup.py)
git clone https://github.com/facebookresearch/pytorch3d.git && cd pytorch3d
git checkout 590f1630a5c83e053d7f34af2b2c0b4cb3794282
sed -i 's/c++17/c++20/g' setup.py
pip install --no-build-isolation . ; cd ..

# 5) spz (Gaussian-splat IO)
sudo apt install -y zlib1g-dev libzstd-dev
git clone https://github.com/nianticlabs/spz.git && cd spz
git checkout affd0ecea7fbb4c265ee119475af7ee5b2997482
pip install --no-build-isolation . ; cd ..

# 6) do NOT install kaolin — it is not needed without CUDA. Install a compat stub
#    (all of TRELLIS uses from kaolin is the debug helper check_tensor):
SP=$(python -c "import site; print(site.getsitepackages()[0])")
mkdir -p $SP/kaolin/utils
printf '__version__ = "0.0+compat"\n' > $SP/kaolin/__init__.py
touch $SP/kaolin/utils/__init__.py
cat > $SP/kaolin/utils/testing.py <<'EOF'
def check_tensor(t, shape=None, dtype=None, device=None, requires_grad=None, throw=True, verbose=True, **kw):
    return True
EOF

# 7) mesh decoder without spconv: sparse_impl=lito (built-in PyTorch fallback, weights compatible)
python - <<'EOF'
F = "ml-flito/src/lito/configs/lito.yaml"
lines = open(F).read().splitlines(keepends=True)
if not any("sparse_impl" in l for l in lines):
    for i, l in enumerate(lines):
        if "MeshDecoder_v2" in l:
            lines.insert(i + 2, "    sparse_impl: lito\n")
            break
    open(F, "w").writelines(lines)
print("sparse_impl ok")
EOF
```

## 6. Environment check (both paths)
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
cd ~/flito/ml-flito
python demos/flito/fastapi_flito_demo.py --help   # prints usage = all imports are green
```

## 7. Launch the demo
```bash
cd ~/flito/ml-flito
python demos/flito/fastapi_flito_demo.py --port 7860 \
  --checkpoint_url ~/flito/checkpoints/flito_4step_dmdinit.ckpt \
  --rembg_model u2net --rembg_device cpu
```
First launch: downloads TRELLIS/DINOv2/vgg16 (~2.5 GB) + model warm-up takes 1–2 min.
UI: **http://<machine-ip>:7860** (or http://localhost:7860). Upload a PNG/JPG → get a 3D model (viewable in the browser).

Generation results: `~/flito/ml-flito/results/tempdir/` (safe to delete).
Weight caches: `~/.cache/huggingface`, `~/.cache/torch`, `~/.u2net` (re-downloaded if deleted).

## 8. Common pitfalls
- `PermissionError` on `~/.u2net/u2net.onnx` or `~/.cache/torch/...` — files owned by root (something ran under sudo/docker): `sudo chown -R $USER:$USER ~/.cache ~/.u2net`.
- `ModuleNotFoundError: onnxruntime` / `open3d` — see the pip line in step A/B (the `[infer]` extra does not pull them).
- `No module named 'trellis'` — submodule not checked out (step 2, including `--recursive` inside TRELLIS).
- `'NoneType' object has no attribute 'SparseFeatures2Mesh'` — sparse_impl not switched to lito (step B.7), or no spconv on the CUDA path.
- `check_tensor() got an unexpected keyword 'throw'` — kaolin stub missing the `throw` argument (step B.6).
- The line `[SPARSE] Backend: spconv, Attention: flash_attn` on import — that is the *desired* backend name, not a fact: the torch fallback works without spconv/flash_attn.
- `origami GEMM ... disabled` warning on ROCm — harmless.

## 9. License — in short
`LICENSE_MODEL` (Apple ML Research Model License): use, modification and redistribution are allowed
for non-commercial research only; derivatives inherit the restriction. When sharing the model with a
third party, prefer giving the official links (they accept the Apple license directly) rather than the files.
