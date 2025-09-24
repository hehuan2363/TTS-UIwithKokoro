# Kokoro 82M TTS UI

This repository hosts a lightweight Streamlit UI for the [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) text-to-speech model. Enter long-form text, pick one of the available voices (defaults to **Heart**), and stream chunked synthesis so narration stays responsive even for large passages. The page keeps a rolling history so you can replay or download previous generations.

## Features

- Streamlit UI with text area, voice picker, and chunk size control.
- Default voice is **Heart**; the selector populates from the Kokoro runtime.
- Chunked streaming synthesis keeps memory usage reasonable for long scripts.
- Trim silence toggle for tighter concatenation between chunks.
- Audio history (most recent 10) with embedded playback and transcripts.

## Getting started

1. Create and activate a virtual environment (optional but recommended).
2. Install the Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** The Kokoro project is evolving quickly. If `kokoro-tts` is not the correct wheel name on your platform, follow the installation instructions provided on the [model card](https://huggingface.co/hexgrad/Kokoro-82M) and ensure the `kokoro` Python package is importable.

3. Launch the UI:

   ```bash
   streamlit run app.py
   ```

4. Open the provided local URL in your browser, enter text, and click **Generate Audio**.

## Tips

- Prefer smaller chunk sizes for highly expressive voices, and larger chunk sizes for neutral narrations.
- If you have a GPU, install a CUDA-enabled PyTorch build to speed up inference.
- When running on CPU, keep the chunk size moderate (200–300 characters) to avoid long waits.
- Generated audio is stored in-memory for the session only; download files you wish to keep.

## Troubleshooting

- If Streamlit reports missing dependencies, double-check your virtual environment and rerun the `pip install` command.
- For voice-related errors, verify that the Kokoro package exposes either a `Kokoro.from_pretrained(...)` helper or the `load_model`, `load_tokenizer`, and `load_voices` functions. Update `tts_service.py` if the package API changes.
- Pending GPU availability, you can override the device by editing the `get_tts()` helper in `app.py` (pass `device="cuda"`).
