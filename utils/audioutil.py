import soundfile as sf
import resampy
import numpy as np

def read_audio_file(file_path):
    # 使用soundfile库的read函数读取音频文件
    audio, sample_rate = sf.read(file_path)
    return audio, sample_rate

def change_sample_rate(audio, current_rate, target_rate):
    # 使用resampy库的resample函数改变采样率
    new_audio = resampy.resample(audio, current_rate, target_rate)
    return new_audio, target_rate

def change_channels(audio, current_channels, target_channels):
    # 使用numpy库的reshape函数改变通道数
    new_audio = audio.reshape(-1, current_channels)
    new_audio = np.tile(new_audio, (1, target_channels // current_channels))
    return new_audio, target_channels

def change_bit_depth(audio, current_depth, target_depth):
    # [NYX-HARD r3] honour target_depth (was hardcoded np.int16)
    dtype = {8: np.uint8, 16: np.int16, 24: np.int32, 32: np.int32}.get(target_depth, np.int16)
    new_audio = audio.astype(dtype)
    if target_depth != current_depth:
        new_audio *= 2 ** (target_depth - current_depth)
    return new_audio, target_depth

def save_audio_file(audio, sample_rate, file_path):
    # 使用soundfile库的write函数保存音频文件
    sf.write(file_path, audio, sample_rate)