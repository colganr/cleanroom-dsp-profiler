#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"

echo "[1/6] Building Pure-Rust DSP starter crate (release cdylib)..."
(cd "${REPO_ROOT}/dsp-core-rust" && cargo build --release)

echo "[2/6] Setting up local virtual environment & installing Python profiler (NumPy-only)..."
if [ ! -d "${VENV_DIR}" ]; then
  python3 -m venv "${VENV_DIR}"
fi
"${VENV_DIR}/bin/python" -m pip install -q -e "${REPO_ROOT}/profiler"

echo "[3/6] Running clean-room synthetic Amp + Overdrive capture & held-out verification demo..."
"${VENV_DIR}/bin/cleanroom-profiler" demo --out-dir "${REPO_ROOT}/captures/demo"

echo ""
echo "[4/6] Running clean-room synthetic Spring Reverb, BBD Delay, Tremolo, Envelope Filter & Compressor demos..."
"${VENV_DIR}/bin/cleanroom-profiler" demo-fx

echo ""
echo "[5/6] Running clean-room synthetic Wavetable/VA, Stereo Unison & 2-Op FM Synthesizer demos..."
"${VENV_DIR}/bin/cleanroom-profiler" demo-synth --out-dir "${REPO_ROOT}/captures/demo_synth"

echo ""
echo "[6/6] Running clean-room v2.1 Studio Chorus/Flanger, Phaser, Modulated FDN Reverb, Program Dynamics, Tape & Fuzz demos..."
"${VENV_DIR}/bin/cleanroom-profiler" demo-studio-fx --out-dir "${REPO_ROOT}/captures/demo_studio_fx"
