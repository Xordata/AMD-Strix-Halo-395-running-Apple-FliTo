# FLiTo (Apple, image→3D) на чистой Debian — инструкция воспроизведения

[English version](README.md)

Цель: с «Debian из коробки» поднять FLiTo-демо (загрузка картинки → 3D-модель, веб-UI на :7860).
Проверено 23.12.2026 на NucBox 395 (Strix Halo / Radeon 8060S / gfx1151). Путь NVIDIA — официальная схема Apple.

Модель и код НЕ требуют никакой конвертации: чекпойнты публичные, всё скачивается само.

- Код: https://github.com/apple-aiml-research/ml-flito
- Веса: https://huggingface.co/apple/FLiTo (лицензия Apple ML Research — только некоммерческие исследования)

## 0. Требования
- Debian 12/13 (в trixie ядро 6.12 — нужно для gfx1151; на bookworm для Strix Halo лучше backports-ядро 6.12+).
- GPU: NVIDIA (путь A) или AMD Strix Halo gfx1151 (путь B). VRAM/памяти: 16+ ГБ комфортно (модель 3.4 ГБ bf16 + декодеры).
- Диск: ~25 ГБ свободно (код + кэши весов ~2 ГБ + чекпойнты 3.4–8.5 ГБ + окружение 5–10 ГБ).
- Сеть: при первом запуске тянется ~2.5 ГБ с HuggingFace/torchhub (TRELLIS ss_enc/ss_dec, DINOv2, vgg16-LPIPS, u2net).

## 1. Системные пакеты (оба пути)
```bash
sudo apt update
sudo apt install -y python3-venv python3-dev build-essential git cmake ninja-build curl
```

## 2. Код + подмодули (оба пути)
```bash
mkdir -p ~/flito && cd ~/flito
git clone https://github.com/apple-aiml-research/ml-flito.git
cd ml-flito
git submodule update --init --depth 1 third_party/TRELLIS
git -C third_party/TRELLIS submodule update --init --recursive   # вложенный flexicubes — ОБЯЗАТЕЛЬНО
```

## 3. Чекпойнты (оба пути)
```bash
mkdir -p ~/flito/checkpoints && cd ~/flito/checkpoints
wget https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_4step_dmdinit.ckpt   # 3.4 ГБ, оптимальный
# опционально: flito_1step.ckpt (3.8 ГБ, быстрый), flito_teacher_fm.ckpt (качественный, медленный)
```

---

## Путь A — NVIDIA (рекомендуемый, официальная схема)
```bash
cd ~/flito
python3 -m venv venv-flito
source venv-flito/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e "ml-flito[infer]"
pip install -e ml-flito/libraries/plibs -e ml-flito/libraries/blender_rendering
pip install onnxruntime open3d spz pytorch3d   # [infer] их не тянет / готовые колёса есть
```
Дальше — шаг 6 (проверка) и шаг 7 (запуск).

## Путь B — AMD Strix Halo (gfx1151), ROCm 10.2 без контейнера
Валидировано на Ubuntu 26.04 / Python 3.14. На Debian 13 (Python 3.13) — те же команды;
если колёс под ваш python нет (`pip index versions torch --index-url ...`), поставьте python 3.13/3.14 из apt/deadsnakes.

```bash
cd ~/flito
python3 -m venv venv-flito
source venv-flito/bin/activate
pip install --upgrade pip

# 1) torch под ROCm 10.2 (SDK самодостаточен — системный /opt/rocm НЕ нужен)
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1151]" "torchvision[device-gfx1151]" torchaudio

# 2) devel-компоненты (hipcc + device library) — ОБЯЗАТЕЛЬНО с init
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ rocm-sdk-devel
rocm-sdk init

# 3) сам FLiTo
pip install -e "ml-flito[infer]"
pip install -e ml-flito/libraries/plibs -e ml-flito/libraries/blender_rendering
pip install onnxruntime open3d

# 4) pytorch3d (собиштся из исходников; нужен C++20 — патч в setup.py)
git clone https://github.com/facebookresearch/pytorch3d.git && cd pytorch3d
git checkout 590f1630a5c83e053d7f34af2b2c0b4cb3794282
sed -i 's/c++17/c++20/g' setup.py
pip install --no-build-isolation . ; cd ..

# 5) spz (Gaussian-splat IO)
sudo apt install -y zlib1g-dev libzstd-dev
git clone https://github.com/nianticlabs/spz.git && cd spz
git checkout affd0ecea7fbb4c265ee119475af7ee5b2997482
pip install --no-build-isolation . ; cd ..

# 6) kaolin НЕ ставим — он не нужен без CUDA. Ставим совместимую заглушку
#    (весь TRELLIS использует из kaolin только debug-хелпер check_tensor):
SP=$(python -c "import site; print(site.getsitepackages()[0])")
mkdir -p $SP/kaolin/utils
printf '__version__ = "0.0+compat"\n' > $SP/kaolin/__init__.py
touch $SP/kaolin/utils/__init__.py
cat > $SP/kaolin/utils/testing.py <<'EOF'
def check_tensor(t, shape=None, dtype=None, device=None, requires_grad=None, throw=True, verbose=True, **kw):
    return True
EOF

# 7) mesh-декодер без spconv: sparse_impl=lito (встроенный PyTorch-fallback, веса совместимы)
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

## 6. Проверка окружения (оба пути)
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
cd ~/flito/ml-flito
python demos/flito/fastapi_flito_demo.py --help   # напечатал usage = все импорты зелёные
```

## 7. Запуск демо
```bash
cd ~/flito/ml-flito
python demos/flito/fastapi_flito_demo.py --port 7860 \
  --checkpoint_url ~/flito/checkpoints/flito_4step_dmdinit.ckpt \
  --rembg_model u2net --rembg_device cpu
```
Первый запуск: докачает TRELLIS/DINOv2/vgg16 (~2.5 ГБ) + прогрев модели 1–2 мин.
UI: **http://<ip-машины>:7860** (или http://localhost:7860). Загрузить PNG/JPG → получить 3D (просмотр в браузере).

Результаты генераций: `~/flito/ml-flito/results/tempdir/` (можно чистить).
Кэши весов: `~/.cache/huggingface`, `~/.cache/torch`, `~/.u2net` (при удалении скачаются заново).

## 8. Типичные грабли
- `PermissionError` на `~/.u2net/u2net.onnx` или `~/.cache/torch/...` — файлы от root (если что-то запускалось через sudo/docker): `sudo chown -R $USER:$USER ~/.cache ~/.u2net`.
- `ModuleNotFoundError: onnxruntime` / `open3d` — см. строку pip в шаге A/B ([infer] extra их не тянет).
- `No module named 'trellis'` — не откачан подмодуль (шаг 2, включая `--recursive` внутри TRELLIS).
- `'NoneType' object has no attribute 'SparseFeatures2Mesh'` — sparse_impl не переключён на lito (шаг B.7) или нет spconv на CUDA.
- `check_tensor() got an unexpected keyword 'throw'` — заглушка kaolin без аргумента `throw` (шаг B.6).
- Строка `[SPARSE] Backend: spconv, Attention: flash_attn` при импорте — это желаемое имя, а не факт: без spconv/flash_attn работает torch-фолбэк.
- Предупреждение `origami GEMM ... disabled` на ROCm — безвредно.

## 9. Лицензия — коротко
`LICENSE_MODEL` (Apple ML Research Model License): использование, модификация и распространение —
только для некоммерческих исследований; производные наследуют ограничение. Передавая модель третьему лицу,
лучше давать официальные ссылки (он принимает лицензию напрямую), а не файлы.
