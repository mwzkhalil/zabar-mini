#!/bin/sh
set -eu
"${ZIG:-zig}" cc -target wasm32-freestanding -fno-builtin -ffreestanding -nostdlib -msimd128 -O3 -Wl,--no-entry -Wl,--export=wptr -Wl,--export=iptr -Wl,--export=optr -Wl,--export=forward -Wl,--export-memory -Wl,--strip-all -o web/zabar.wasm web/kernel.c
