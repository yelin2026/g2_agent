#!/usr/bin/env bash
# 装 cuRobo（NVlabs/curobo v2 @3fd54dc，Apache-2.0）给 A 轨技能服务用（skills/curobo_planner.py，SKILL_CUROBO=1）。
# 装到单独目录（缺省 $BMKGEN_SIM/opt/curobo_py312），不动镜像 / 共享 rootfs 的 site-packages；技能服务按 CUROBO_DIR 找。
# 在跑仿真的机器上、宿主机环境里跑（和技能服务同一个 python3.12，要有 Isaac 自带的 torch 和 warp）：
#   source $SIM/bin/geniesim-host-env.rc
#   bash tools/skills/install_curobo.sh [安装目录]
# 装完会自检：导入 + 在 GPU 上建一个 G2 规划器、空场景规划一次（tools/skills/curobo_probe.py）。
#
# 坑（2026-12-03 在 mm-dev4b 上踩的）：
#   - 不用 nvcc：cuRobo v2 的核函数走 warp / NVRTC，pip 装纯 Python 包即可
#   - setuptools_scm 10 要 vcs_versioning，装不上 → 构建时用 8.x（放单独目录，只在构建时进 PYTHONPATH）
#   - cuda-bindings：Isaac 自带 12.9.x，新版 cuda-core 要更新的 bindings → 固定 cuda-core==0.7.0（和 12.9 兼容）
#   - pip --target 遇到已有目录会跳过 → 重装先删目录或加 --upgrade
#   - 运行时 torch 和 warp 各 dlopen 一份 libcuda（镜像 rootfs 一份、/usr/lib 一份）→ warp CUDA error 304：
#     进程要 LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1（回合脚本 SKILL_CUROBO=1 时自动加）
set -euo pipefail
SIM=${BMKGEN_SIM:-/mnt/training/robot_learning/users/yelin/sim}
T=${1:-${CUROBO_DIR:-$SIM/opt/curobo_py312}}
SRC=${CUROBO_SRC:-$(dirname "$T")/curobo_src}
BUILD=${CUROBO_BUILD:-$(dirname "$T")/curobo_build}
COMMIT=3fd54dc
PY=${PYTHON:-python3.12}
HERE=$(cd "$(dirname "$0")/../.." && pwd)

echo "[curobo] 安装到 $T（源码 $SRC，构建依赖 $BUILD），python $($PY -c 'import sys; print(sys.version.split()[0])')"
$PY -c "import torch, warp; print('[curobo] torch', torch.__version__, 'warp', warp.__version__)" \
  || { echo "[curobo] 这个 python 里没有 torch / warp：先 source 宿主机环境（geniesim-host-env.rc）"; exit 2; }

if [ ! -d "$SRC/.git" ]; then
  git clone https://github.com/NVlabs/curobo.git "$SRC"
fi
git -C "$SRC" fetch -q origin || true
git -C "$SRC" checkout -q "$COMMIT"

mkdir -p "$BUILD"
$PY -m pip install -q --target "$BUILD" --upgrade "setuptools_scm>=8,<9"

rm -rf "$T"
PYTHONPATH="$BUILD${PYTHONPATH:+:$PYTHONPATH}" SETUPTOOLS_SCM_PRETEND_VERSION=0.8.1 \
  $PY -m pip install -q --no-build-isolation --no-deps --target "$T" "$SRC"
$PY -m pip install -q --no-deps --target "$T" "cuda-core==0.7.0" cuda-pathfinder numpy-quaternion yourdfpy

echo "[curobo] 自检：导入"
PYTHONPATH="$T${PYTHONPATH:+:$PYTHONPATH}" LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1 \
  $PY -c "import cuda.core, curobo; from curobo.motion_planner import MotionPlanner; print('[curobo] import ok', curobo.__file__)"
echo "[curobo] 自检：G2 规划器 + 空场景 / 方块规划（要 GPU，约 1 分钟）"
CUROBO_DIR="$T" LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcuda.so.1 $PY "$HERE/tools/skills/curobo_probe.py" 2>&1 \
  | grep -E "^(init|\[|   [0-9]+ steps)" || { echo "[curobo] 规划自检失败"; exit 3; }
echo "[curobo] 装好了。用法：回合脚本 SKILL_CUROBO=1（CUROBO_DIR=$T）"
