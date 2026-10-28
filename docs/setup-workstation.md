# Workstation setup (simulation, training, servo tools)

Everything you need on a desktop or laptop to train policies and to set up the servos.
The robot itself (Raspberry Pi 5) is covered in [deployment.md](deployment.md).

## Requirements

| | |
|---|---|
| OS | Ubuntu 22.04 / 24.04 (Windows works for Isaac Lab too, these commands are for Linux). **No macOS** |
| GPU | NVIDIA RTX, ≥ 8 GB VRAM (fewer parallel environments on small GPUs, see troubleshooting) |
| Driver | recent NVIDIA driver (≥ 570). Check with `nvidia-smi` |
| Disk | ~ 30 GB for Isaac Sim + caches |
| Python | **3.11** inside the Isaac environment (required by Isaac Sim 5.x) |

> **RTX 50xx (Blackwell) GPUs** need Isaac Sim **5.x**, which ships PyTorch built for CUDA 12.8.
> Older Isaac Sim versions either do not start or fall back to the CPU.

## 1. Clone mcdog

Pick any workspace directory. The commands below assume `mcdog/` and `IsaacLab/` end up
side by side in it:

```bash
cd <your-workspace>
git clone https://github.com/chriremm/mcdog.git
```

## 2. Isaac environment (conda)

One environment holds Isaac Sim, Isaac Lab, the mcdog extension and the servo tools.

```bash
conda create -n mcdog_lab python=3.11 -y
conda activate mcdog_lab
pip install --upgrade pip

# Isaac Sim from NVIDIA's pip index (first time: accept the EULA when asked)
pip install "isaacsim[all,extscache]==5.*" --extra-index-url https://pypi.nvidia.com

# Isaac Lab from source, installed into the active environment
git clone https://github.com/isaac-sim/IsaacLab.git
(cd IsaacLab && ./isaaclab.sh --install)        # isaaclab, isaaclab_tasks, isaaclab_rl, rsl_rl

# mcdog: servo / sysid tools and the Isaac Lab extension
cd mcdog
pip install -e "python[dev,plot]" -e sim/isaaclab
```

Version numbers move. If a step fails, follow the official
[pip installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)
for steps 2.1-2.3 and come back for the mcdog line.

Already have an Isaac Lab environment? Check it and reuse it if it passes:

```bash
conda activate <env>
pip list 2>/dev/null | grep -iE "^isaacsim |^isaaclab |^torch |rsl"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

You need `isaacsim` 5.x, `isaaclab` 2.x, and `True` for CUDA.

## 3. Verify

```bash
conda activate mcdog_lab && cd <your-workspace>/mcdog
pytest python/tests tools/tests                       # mcdog tools, < 10 s
mcdog-servo --virtual scan                            # servo CLI without hardware
python sim/isaaclab/scripts/check_asset.py --headless # robot stands in Isaac Sim
```

The first Isaac start takes several minutes (shader and extension caches). `check_asset.py`
must end with `[mcdog] OK - ready to train`.

## 4. Train

```bash
python sim/isaaclab/scripts/train.py --task Mcdog-Velocity-Flat-v0 --headless
tensorboard --logdir logs/rsl_rl                      # in a second terminal
python sim/isaaclab/scripts/play.py --task Mcdog-Velocity-Flat-Play-v0   # viewer + export
```

With a pip-installed Isaac Sim, `python` inside the environment is all you need.
With a source/binary install, prefix the scripts with `<path-to-IsaacLab>/isaaclab.sh -p`
as shown in [simulation.md](simulation.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` | wrong PyTorch build: reinstall Isaac Sim 5.x in a fresh environment, check `nvidia-smi` |
| `CUDA error: no kernel image is available` | PyTorch too old for the GPU (RTX 50xx needs CUDA 12.8 builds) |
| out of GPU memory | `--num_envs 2048` (or 1024) |
| hangs on first start | it is building caches. Wait, and use `--headless` |
| Vulkan / display errors in viewer mode | update the NVIDIA driver, or train `--headless` and only play with the viewer |
| `ModuleNotFoundError: mcdog_lab` | `pip install -e sim/isaaclab` in the active environment |
| `cannot find the mcdog repository root` | run from the checkout or `export MCDOG_ROOT=<path-to-mcdog>` |
| API error inside Isaac Lab (renamed class/argument) | note your `isaaclab` version and open an issue with the traceback |

## Servo tools only (no GPU)

For the servo setup on any machine (also macOS / the Pi) the Isaac part is not needed:

```bash
python3 -m venv ~/.venvs/mcdog && source ~/.venvs/mcdog/bin/activate
pip install -e "<path-to-mcdog>/python[plot]"
mcdog-servo scan          # with the USB bus adapter plugged in
```

On Linux add yourself to the `dialout` group for serial access: `sudo usermod -aG dialout $USER`
(log out and in again).
