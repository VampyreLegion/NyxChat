import soundfile as sf
import resampy
import numpy as np

def read_audio_file(file_path):
    # read the audio file via soundfile
    audio, sample_rate = sf.read(file_path)
    return audio, sample_rate

def change_sample_rate(audio, current_rate, target_rate):
    # resample via resampy
    new_audio = resampy.resample(audio, current_rate, target_rate)
    return new_audio, target_rate

def change_channels(audio, current_channels, target_channels):
    # reshape via numpy to change channels
    new_audio = audio.reshape(-1, current_channels)
    new_audio = np.tile(new_audio, (1, target_channels // current_channels))
    return new_audio, target_channels

def change_bit_depth(audio, current_depth, target_depth):
    # [NYX-HARD r4] scale in float first (in-place int*float raised UFuncTypeError on down-convert)
    dtype = {8: np.uint8, 16: np.int16, 24: np.int32, 32: np.int32}.get(target_depth, np.int16)
    scaled = audio.astype(np.float64)
    if target_depth != current_depth:
        scaled *= 2 ** (target_depth - current_depth)
    if target_depth == 8:
        scaled += 128.0   # [NYX-HARD r5] uint8 is offset-signed; without this negatives wrap
    return scaled.astype(dtype), target_depth

def save_audio_file(audio, sample_rate, file_path):
    # write the audio file via soundfile
    sf.write(file_path, audio, sample_rate)