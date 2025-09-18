import sounddevice as sd
import numpy as np
import soundfile as sf
import whisper
import json
import torch
import os
from pyannote.audio import Pipeline

from dotenv import load_dotenv

load_dotenv()
HF_TOKEN=os.getenv("HuggingFace_Token")

def list_input_devices():
    print("Available audio input devices:")
    devices = sd.query_devices()
    input_devices = []
    for idx, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            print(f"{idx}: {dev['name']} (inputs: {dev['max_input_channels']})")
            input_devices.append(idx)
    return input_devices

def record_audio(filename, duration=10, samplerate=16000, device=None):
    print(f"Recording using device {device} ...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16', device=device)
    sd.wait()
    sf.write(filename, audio, samplerate)
    print(f"Audio saved to {filename}")

def run_diarization(audio_file):
    print("Running speaker diarization...")        
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN)    
    pipeline.to(torch.device("cpu"))
    # pipeline.to(torch.device("cuda"))
    diarization = pipeline(audio_file)
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "speaker": speaker,
            "start": turn.start,
            "end": turn.end
        })
    return segments

def run_transcription(audio_file, model_size="base"):
    print("Transcribing with Whisper...")
    model = whisper.load_model(model_size, device="cpu")
    result = model.transcribe(audio_file, word_timestamps=True)
    words = result["segments"] if "segments" in result else []
    return words

def align_segments(diarization_segments, transcript_segments):
    output = []
    for seg in diarization_segments:
        text = ""
        for t in transcript_segments:
            if t["start"] < seg["end"] and t["end"] > seg["start"]:
                text += t["text"] + " "
        output.append({
            "speaker": seg["speaker"],
            "start": seg["start"],
            "end": seg["end"],
            "text": text.strip()
        })
    return output

def main():
    # Step 1: List devices and choose
    input_devices = list_input_devices()
    if not input_devices:
        print("No input audio devices found!")
        return

    selected_idx = int(input(f"Select input device index from above [{input_devices[0]}]: ") or input_devices[0])
    if selected_idx not in input_devices:
        print("Invalid selection.")
        return

    # Step 2: Record audio
    audio_file = "recorded.wav"
    duration = int(input("How many seconds do you want to record? (e.g., 10): ") or "10")
    record_audio(audio_file, duration=duration, device=selected_idx)

    # Step 3: Speaker diarization
    audio_file = "recorded.wav"
    diarization_segments = run_diarization(audio_file)

    # Step 4: Transcription
    transcript_segments = run_transcription(audio_file)

    # Step 5: Align
    result = align_segments(diarization_segments, transcript_segments)

    # Step 6: Output as JSON
    output_file = "speaker_transcript.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSpeaker-labeled transcript saved to {output_file}.")

    for entry in result:
        print(f"[{entry['speaker']}][{entry['start']:.1f}-{entry['end']:.1f}s]: {entry['text']}")

if __name__ == "__main__":
    main()
