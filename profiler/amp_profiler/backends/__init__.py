"""Target plugin & hardware backend interfaces."""

from .base import MidiEvent, ParamInfo, TargetBackend
from .clap_host import ClapHostBackend, find_clap_by_id, inspect_clap_bundle, list_installed_claps
from .macos_au import MacOSAudioUnitBackend, list_installed_aus
from .synthetic import SyntheticAmpBackend, SyntheticOverdriveBackend
from .synthetic_fx import (
    SyntheticBbdDelayBackend,
    SyntheticCompressorBackend,
    SyntheticEnvelopeFilterBackend,
    SyntheticHarmonicTremoloBackend,
    SyntheticSpringReverbBackend,
)
from .synthetic_studio_fx import (
    SyntheticAnalogPhaserBackend,
    SyntheticFuzzRectifierBackend,
    SyntheticModulatedFdnReverbBackend,
    SyntheticProgramDynamicsBackend,
    SyntheticStereoChorusFlangerBackend,
    SyntheticTapeMachineBackend,
)
from .synthetic_synth import SyntheticFmSynthBackend, SyntheticWavetableVaSynthBackend
from .wav_pair import WavPairBackend

__all__ = [
    "MidiEvent",
    "ParamInfo",
    "TargetBackend",
    "ClapHostBackend",
    "find_clap_by_id",
    "inspect_clap_bundle",
    "list_installed_claps",
    "MacOSAudioUnitBackend",
    "list_installed_aus",
    "WavPairBackend",
    "SyntheticAmpBackend",
    "SyntheticOverdriveBackend",
    "SyntheticSpringReverbBackend",
    "SyntheticHarmonicTremoloBackend",
    "SyntheticBbdDelayBackend",
    "SyntheticEnvelopeFilterBackend",
    "SyntheticCompressorBackend",
    "SyntheticWavetableVaSynthBackend",
    "SyntheticFmSynthBackend",
    "SyntheticStereoChorusFlangerBackend",
    "SyntheticAnalogPhaserBackend",
    "SyntheticModulatedFdnReverbBackend",
    "SyntheticProgramDynamicsBackend",
    "SyntheticTapeMachineBackend",
    "SyntheticFuzzRectifierBackend",
]
