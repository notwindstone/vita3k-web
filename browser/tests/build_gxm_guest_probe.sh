#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export TMPDIR="$PWD/.limbo_work/tmp"
mkdir -p "$TMPDIR" .limbo_work/gxm
sdk=${VITASDK:-/opt/vitasdk/vitasdk}
# Embed repository-owned GXP binaries, never game assets or generated WGSL.
python3 - <<'PY'
from pathlib import Path
out = Path('.limbo_work/gxm/probe_shaders.h')
with out.open('w') as f:
    for name in ('color_v', 'color_f', 'texture_v', 'texture_f'):
        data = Path(f'tools/native-tool/src/shaders/{name}.gxp').read_bytes()
        f.write(f'static const unsigned char {name}[] __attribute__((aligned(16))) = {{')
        f.write(','.join(str(b) for b in data))
        f.write('};\n')
PY
build_probe() {
    local output=.limbo_work/gxm/$1
    shift
    timeout -s KILL 30s "$sdk/bin/arm-vita-eabi-gcc" "$@" -I.limbo_work/gxm browser/tests/vita_homebrew_fixture/gxm_probe.c \
      -Wl,-q -lSceGxm_stub -lSceDisplay_stub -o "$output.elf"
    timeout -s KILL 10s "$sdk/bin/vita-elf-create" "$output.elf" "$output.velf"
    timeout -s KILL 10s "$sdk/bin/vita-make-fself" "$output.velf" "$output.bin"
}
build_probe guest_probe
build_probe guest_exit -DEXIT_AFTER_SCENE
build_probe guest_idle -DWAIT_AFTER_SCENE
