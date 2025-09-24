from __future__ import annotations

import traceback
from typing import Dict, List

import streamlit as st

from tts_service import KokoroTTS, SynthesisChunk, timestamp_label


st.set_page_config(page_title="Kokoro TTS Studio", page_icon="🎤", layout="wide")


@st.cache_resource(show_spinner="Loading Kokoro 82M model…")
def get_tts() -> KokoroTTS:
    return KokoroTTS()


def get_voice_options(tts: KokoroTTS) -> List[Dict[str, str]]:
    voices = tts.list_voices()
    pretty = [voice.title() for voice in voices]
    return [
        {"label": display_name, "value": internal_name}
        for display_name, internal_name in zip(pretty, voices)
    ]


def ensure_history_container() -> List[Dict[str, object]]:
    if "history" not in st.session_state:
        st.session_state.history = []
    return st.session_state.history  # type: ignore[return-value]


def main() -> None:
    tts = get_tts()
    history = ensure_history_container()

    st.title("Kokoro 82M Text-to-Speech")
    st.caption(
        "Type long passages, pick a voice, and stream high-quality speech synthesis from the Kokoro model."
    )

    with st.sidebar:
        st.header("Synthesis Settings")
        voice_options = get_voice_options(tts)
        try:
            default_index = next(
                idx for idx, option in enumerate(voice_options) if option["value"] == "heart"
            )
        except StopIteration:
            default_index = 0
        voice_choice = st.selectbox(
            "Voice",
            voice_options,
            format_func=lambda item: item["label"],
            index=default_index,
        )["value"]

        chunk_size = st.slider("Chunk size (characters)", 120, 500, 280, step=20)
        strip_silence = st.toggle(
            "Trim leading/trailing silence per chunk",
            value=True,
            help="Helps keep long narrations tight when chunks are stitched together.",
        )

    text_input = st.text_area(
        "Enter text to synthesise",
        height=200,
        placeholder="Paste a paragraph or upload a script…",
    )

    generate = st.button("Generate Audio", type="primary")

    if generate:
        if not text_input.strip():
            st.warning("Please provide some text before generating audio.")
        else:
            chunks_stream = tts.generate_stream(
                text_input,
                voice_choice,
                chunk_char_limit=chunk_size,
                strip_silence=strip_silence,
            )

            chunk_transcript_container = st.container()
            progress_bar = st.progress(0, text="Preparing streaming synthesis…")
            status_placeholder = st.empty()

            try:
                while True:
                    try:
                        chunk: SynthesisChunk = next(chunks_stream)
                        percentage = int((chunk.index / chunk.total) * 100)
                        progress_bar.progress(percentage, text=f"Chunk {chunk.index}/{chunk.total}")
                        with chunk_transcript_container.expander(
                            f"Chunk {chunk.index} transcript", expanded=False
                        ):
                            st.write(chunk.text)
                    except StopIteration as stop:
                        combined_audio, sample_rate = stop.value
                        break
                status_placeholder.success("Synthesis complete!", icon="✅")

                audio_bytes = tts.to_wav_bytes(combined_audio, sample_rate)
                st.audio(audio_bytes, format="audio/wav")

                entry = {
                    "timestamp": timestamp_label(),
                    "voice": voice_choice.title(),
                    "text": text_input.strip(),
                    "audio_bytes": audio_bytes,
                    "sample_rate": sample_rate,
                }
                history.insert(0, entry)
                if len(history) > 10:
                    del history[10:]

                col_download, col_copy = st.columns([1, 1])
                with col_download:
                    st.download_button(
                        "Download WAV",
                        data=audio_bytes,
                        file_name=f"kokoro_{voice_choice}_{timestamp_label().replace(' ', '_')}.wav",
                        mime="audio/wav",
                        use_container_width=True,
                    )
                with col_copy:
                    st.code(text_input.strip(), language="text")
            except Exception as exc:
                progress_bar.empty()
                status_placeholder.error("Generation failed", icon="⚠️")
                st.error(
                    "\n".join(
                        [
                            "An error occurred while generating speech.",
                            "Make sure the Kokoro dependencies are installed correctly.",
                            f"{exc.__class__.__name__}: {exc}",
                        ]
                    )
                )
                with st.expander("Traceback", icon="🐛"):
                    st.code(traceback.format_exc())

    st.divider()
    st.subheader("Previous Generations")
    if not history:
        st.info("No audio generated yet. Your work will appear here after synthesis.")
    else:
        for idx, item in enumerate(history, start=1):
            with st.container():
                st.markdown(f"**{item['timestamp']} · Voice: {item['voice']}**")
                st.audio(item["audio_bytes"], format="audio/wav")
                with st.expander("Transcribed text", expanded=False):
                    st.write(item["text"])
                if idx != len(history):
                    st.divider()


if __name__ == "__main__":
    main()
