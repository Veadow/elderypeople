from __future__ import annotations

import io
import math
import os
import struct
import subprocess
import tempfile
import wave
from array import array
from typing import Iterable

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    import streamlit as st
except ModuleNotFoundError:
    st = None

try:
    from imageio_ffmpeg import get_ffmpeg_exe
except ModuleNotFoundError:
    get_ffmpeg_exe = None


PRESETS = {
    "轻度老年听感（约 60 岁）": {
        "audiogram": {
            250: 0,
            500: 0,
            1000: 2,
            2000: 6,
            4000: 16,
            6000: 24,
            8000: 30,
        },
        "smear_ms": 2.0,
        "smear_mix": 0.08,
        "description": "低频基本保留，只让齿音和亮度轻微下降。",
    },
    "中度老年听感（约 70 岁）": {
        "audiogram": {
            250: 0,
            500: 2,
            1000: 6,
            2000: 14,
            4000: 30,
            6000: 42,
            8000: 52,
        },
        "smear_ms": 4.0,
        "smear_mix": 0.14,
        "description": "高频细节与辅音清晰度明显下降，更接近日常老年听感。",
    },
    "重度老年听感（约 80 岁以上）": {
        "audiogram": {
            250: 2,
            500: 5,
            1000: 10,
            2000: 22,
            4000: 45,
            6000: 58,
            8000: 70,
        },
        "smear_ms": 7.0,
        "smear_mix": 0.22,
        "description": "高频大量丢失，并伴随一定时间模糊，听感更闷更钝。",
    },
}

SUPPORTED_UPLOAD_TYPES = [
    "wav",
    "wave",
    "mp3",
    "m4a",
    "aac",
    "flac",
    "ogg",
    "oga",
    "opus",
    "wma",
    "aiff",
    "aif",
    "webm",
]
SUPPORTED_SAMPLE_WIDTHS = {1, 2, 3, 4}


def ensure_runtime_dependencies() -> str:
    missing = []

    if np is None:
        missing.append("numpy")
    if st is None:
        missing.append("streamlit")
    if get_ffmpeg_exe is None:
        missing.append("imageio-ffmpeg")

    if missing:
        raise SystemExit(
            "缺少运行依赖，请先执行："
            f"pip install {' '.join(missing)}\n"
            "或者执行：pip install -r requirements.txt"
        )

    return get_ffmpeg_exe()


def get_extension(filename: str) -> str:
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower()


def transcode_to_wav_bytes(file_bytes: bytes, file_name: str, ffmpeg_path: str) -> bytes:
    suffix = f".{get_extension(file_name)}" if get_extension(file_name) else ".audio"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    command = [
        ffmpeg_path,
        "-v",
        "error",
        "-y",
        "-i",
        temp_path,
        "-vn",
        "-f",
        "wav",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    if result.returncode != 0 or not result.stdout:
        stderr_text = result.stderr.decode("utf-8", errors="ignore").strip()
        error_detail = stderr_text.splitlines()[-1] if stderr_text else "未知解码错误。"
        raise ValueError(f"音频解析失败：{error_detail}")

    return result.stdout


def decode_pcm_samples(raw_frames: bytes, sample_width: int) -> list[int]:
    if sample_width == 1:
        return [sample - 128 for sample in raw_frames]

    if sample_width == 2:
        sample_count = len(raw_frames) // 2
        return list(struct.unpack(f"<{sample_count}h", raw_frames))

    if sample_width == 3:
        samples: list[int] = []
        for index in range(0, len(raw_frames), 3):
            chunk = raw_frames[index : index + 3]
            sign_byte = b"\xff" if chunk[2] & 0x80 else b"\x00"
            samples.append(int.from_bytes(chunk + sign_byte, "little", signed=True))
        return samples

    if sample_width == 4:
        sample_count = len(raw_frames) // 4
        return list(struct.unpack(f"<{sample_count}i", raw_frames))

    raise ValueError("当前只支持 8/16/24/32-bit PCM 音频。")


def split_channels(
    samples: Iterable[int], channel_count: int, sample_width: int
) -> list[list[float]]:
    if channel_count < 1:
        raise ValueError("音频声道数无效。")

    max_abs_value = 128.0 if sample_width == 1 else float(1 << (8 * sample_width - 1))
    channels = [[] for _ in range(channel_count)]

    for index, sample in enumerate(samples):
        channels[index % channel_count].append(sample / max_abs_value)

    return channels


def downmix_to_stereo(channels: list[list[float]]) -> list[list[float]]:
    if len(channels) <= 2:
        return channels

    left_sources = channels[::2]
    right_sources = channels[1::2] or channels[::2]

    left_channel = [sum(samples) / len(samples) for samples in zip(*left_sources)]
    right_channel = [sum(samples) / len(samples) for samples in zip(*right_sources)]
    return [left_channel, right_channel]


def read_wav_bytes(file_bytes: bytes) -> tuple[int, list[list[float]], dict[str, int | float]]:
    try:
        with wave.open(io.BytesIO(file_bytes), "rb") as wav_file:
            channel_count = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            raw_frames = wav_file.readframes(frame_count)
    except wave.Error as exc:
        raise ValueError("解码后的音频数据不是有效的 WAV。") from exc

    if sample_width not in SUPPORTED_SAMPLE_WIDTHS:
        raise ValueError("当前只支持 8/16/24/32-bit PCM 音频。")

    channels = split_channels(
        samples=decode_pcm_samples(raw_frames, sample_width),
        channel_count=channel_count,
        sample_width=sample_width,
    )

    metadata = {
        "channel_count": channel_count,
        "sample_width": sample_width,
        "sample_rate": sample_rate,
        "frame_count": frame_count,
        "duration_seconds": frame_count / sample_rate if sample_rate else 0.0,
    }
    return sample_rate, channels, metadata


def load_audio_bytes(
    file_bytes: bytes, file_name: str, ffmpeg_path: str
) -> tuple[int, list[list[float]], dict[str, int | float | str]]:
    extension = get_extension(file_name)
    wav_bytes = transcode_to_wav_bytes(file_bytes, file_name=file_name, ffmpeg_path=ffmpeg_path)
    sample_rate, channels, decoded_metadata = read_wav_bytes(wav_bytes)

    original_channel_count = len(channels)
    preview_channels = downmix_to_stereo(channels)

    metadata = {
        "format_name": extension.upper() if extension else "UNKNOWN",
        "channel_count": len(preview_channels),
        "original_channel_count": original_channel_count,
        "sample_width": int(decoded_metadata["sample_width"]),
        "sample_rate": sample_rate,
        "frame_count": len(preview_channels[0]) if preview_channels else 0,
        "duration_seconds": float(decoded_metadata["duration_seconds"]),
    }
    return sample_rate, preview_channels, metadata


def make_audiogram(
    loss_2k_db: float,
    loss_4k_db: float,
    loss_8k_db: float,
) -> dict[int, float]:
    return {
        250: 0.0,
        500: min(3.0, loss_2k_db * 0.15),
        1000: min(loss_2k_db * 0.45, loss_2k_db),
        1500: min(loss_2k_db * 0.75, loss_2k_db),
        2000: loss_2k_db,
        3000: (loss_2k_db + loss_4k_db) / 2.0,
        4000: loss_4k_db,
        6000: (loss_4k_db + loss_8k_db) / 2.0,
        8000: loss_8k_db,
        12000: loss_8k_db,
    }


def apply_audiogram_loss(
    channel: list[float],
    sample_rate: int,
    audiogram: dict[int, float],
) -> list[float]:
    if not channel:
        return []

    samples = np.asarray(channel, dtype=np.float64)
    if len(samples) < 8:
        return channel[:]

    padding = min(max(256, sample_rate // 20), len(samples) - 1)
    padded = np.pad(samples, (padding, padding), mode="reflect")

    spectrum = np.fft.rfft(padded)
    frequencies = np.fft.rfftfreq(len(padded), d=1.0 / sample_rate)
    audiogram_freqs = np.asarray(sorted(audiogram), dtype=np.float64)
    audiogram_losses = np.asarray([audiogram[int(freq)] for freq in audiogram_freqs], dtype=np.float64)

    loss_curve = np.interp(
        frequencies,
        audiogram_freqs,
        audiogram_losses,
        left=audiogram_losses[0],
        right=audiogram_losses[-1],
    )
    gains = np.power(10.0, -loss_curve / 20.0)
    filtered = np.fft.irfft(spectrum * gains, n=len(padded))
    restored = filtered[padding:-padding]
    return restored.tolist()


def apply_temporal_smearing(
    channel: list[float],
    sample_rate: int,
    smear_ms: float,
    smear_mix: float,
) -> list[float]:
    if not channel or smear_ms <= 0 or smear_mix <= 0:
        return channel[:]

    samples = np.asarray(channel, dtype=np.float64)
    kernel_size = max(2, int(round(sample_rate * smear_ms / 1000.0)))
    decay = np.linspace(0.0, 3.5, kernel_size, dtype=np.float64)
    kernel = np.exp(-decay)
    kernel /= kernel.sum()

    smeared = np.convolve(samples, kernel, mode="full")[: len(samples)]
    output = samples * (1.0 - smear_mix) + smeared * smear_mix
    return output.tolist()


def process_channels(
    channels: list[list[float]],
    sample_rate: int,
    audiogram: dict[int, float],
    smear_ms: float,
    smear_mix: float,
) -> list[list[float]]:
    processed_channels: list[list[float]] = []
    for channel in channels:
        frequency_shaped = apply_audiogram_loss(
            channel=channel,
            sample_rate=sample_rate,
            audiogram=audiogram,
        )
        smeared = apply_temporal_smearing(
            channel=frequency_shaped,
            sample_rate=sample_rate,
            smear_ms=smear_ms,
            smear_mix=smear_mix,
        )
        processed_channels.append(smeared)

    return processed_channels


def encode_wav_bytes(sample_rate: int, channels: list[list[float]]) -> bytes:
    if not channels:
        raise ValueError("没有可写出的音频数据。")

    frame_count = len(channels[0])
    if any(len(channel) != frame_count for channel in channels):
        raise ValueError("声道长度不一致，无法写出 WAV。")

    interleaved = array("h")
    for frame_index in range(frame_count):
        for channel in channels:
            sample = max(-1.0, min(1.0, channel[frame_index]))
            interleaved.append(int(round(sample * 32767)))

    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(len(channels))
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(interleaved.tobytes())

    return output.getvalue()


def format_duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    remaining_seconds = seconds - minutes * 60
    return f"{minutes:02d}:{remaining_seconds:04.1f}"


def render_metadata(metadata: dict[str, int | float | str]) -> None:
    info_parts = [
        f"时长 {format_duration(float(metadata['duration_seconds']))}",
        f"{metadata['sample_rate']} Hz",
        f"{metadata['channel_count']} 声道预览",
        f"{int(metadata['sample_width']) * 8}-bit 解码",
        str(metadata["format_name"]),
    ]

    if int(metadata["original_channel_count"]) > int(metadata["channel_count"]):
        info_parts.append(f"已从 {metadata['original_channel_count']} 声道下混为立体声")

    st.caption(" / ".join(info_parts))


def main() -> None:
    ffmpeg_path = ensure_runtime_dependencies()

    st.set_page_config(page_title="老年人听觉模拟器", layout="centered")
    st.title("老年人听觉模拟器")
    st.write("上传音频文件后，程序会削弱高频部分，模拟老年人对高频声音不敏感的听感。")

    with st.sidebar:
        st.header("模拟参数")
        preset_name = st.selectbox("选择模拟强度", [*PRESETS.keys(), "自定义"])

        if preset_name == "自定义":
            loss_2k_db = st.slider("2 kHz 衰减（dB）", min_value=0, max_value=30, value=12, step=1)
            loss_4k_db = st.slider("4 kHz 衰减（dB）", min_value=5, max_value=55, value=28, step=1)
            loss_8k_db = st.slider("8 kHz 衰减（dB）", min_value=10, max_value=80, value=48, step=1)
            smear_ms = st.slider("时间模糊（ms）", min_value=0.0, max_value=12.0, value=4.0, step=0.5)
            smear_mix = st.slider("时间模糊强度", min_value=0.0, max_value=0.35, value=0.14, step=0.01)
            audiogram = make_audiogram(
                loss_2k_db=loss_2k_db,
                loss_4k_db=loss_4k_db,
                loss_8k_db=loss_8k_db,
            )
            st.caption("这个模式会按频段衰减高频，并加入少量时间模糊，让辅音和细节退化更自然。")
        else:
            preset = PRESETS[preset_name]
            audiogram = dict(preset["audiogram"])
            smear_ms = float(preset["smear_ms"])
            smear_mix = float(preset["smear_mix"])
            st.caption(
                f"当前参数：2 kHz 衰减 {audiogram[2000]} dB，4 kHz 衰减 {audiogram[4000]} dB，"
                f"8 kHz 衰减 {audiogram[8000]} dB，时间模糊 {smear_ms:.1f} ms。{preset['description']}"
            )

    uploaded_file = st.file_uploader(
        "上传音频文件",
        type=SUPPORTED_UPLOAD_TYPES,
        help="支持 WAV、MP3、M4A、AAC、FLAC、OGG、OPUS、WMA、AIFF、WEBM 等常见音频格式。",
    )

    if uploaded_file is None:
        st.info("上传任意支持的音频后，页面会显示输入与输出两个可播放音频。")
        return

    input_bytes = uploaded_file.getvalue()

    try:
        sample_rate, input_channels, metadata = load_audio_bytes(
            input_bytes,
            uploaded_file.name,
            ffmpeg_path=ffmpeg_path,
        )
        input_preview_bytes = encode_wav_bytes(sample_rate=sample_rate, channels=input_channels)
        output_channels = process_channels(
            channels=input_channels,
            sample_rate=sample_rate,
            audiogram=audiogram,
            smear_ms=smear_ms,
            smear_mix=smear_mix,
        )
        output_bytes = encode_wav_bytes(sample_rate=sample_rate, channels=output_channels)
    except ValueError as exc:
        st.error(str(exc))
        return

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("输入音频")
        render_metadata(metadata)
        st.audio(input_preview_bytes, format="audio/wav")

    with right_column:
        st.subheader("输出音频")
        st.caption(
            f"输出为 16-bit WAV / 2k {audiogram[2000]:.0f} dB / 4k {audiogram[4000]:.0f} dB / "
            f"8k {audiogram[8000]:.0f} dB / 时间模糊 {smear_ms:.1f} ms"
        )
        st.audio(output_bytes, format="audio/wav")

    st.download_button(
        label="下载处理后的音频",
        data=output_bytes,
        file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_elderly_simulated.wav",
        mime="audio/wav",
    )


if __name__ == "__main__":
    main()
