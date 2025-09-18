import sounddevice as sd
import numpy as np
import soundfile as sf
import whisper
import json
import torch
import os
import queue
import threading
import time
import numpy as np
from pyannote.audio import Pipeline
from collections import deque
import heapq

from dotenv import load_dotenv
from config import *

load_dotenv()
HF_TOKEN=os.getenv("HuggingFace_Token")

# Calculate derived values
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_DURATION
OVERLAP_SAMPLES = SAMPLE_RATE * OVERLAP_DURATION

# Initialize Whisper and pyannote
print("Loading model....")
model = whisper.load_model(WHISPER_MODEL_SIZE, device="cpu")

if ENABLE_DIARIZATION:
    print("Loading Speaker Diarization....")
    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=HF_TOKEN)    
    pipeline.to(torch.device("cpu"))
else:
    pipeline = None

# Queue to hold audio chunks
audio_queue = queue.Queue()

# Sliding window buffer
class SlidingWindowBuffer:
    def __init__(self, window_size_seconds, sample_rate):
        self.window_size = window_size_seconds * sample_rate
        self.buffer = deque()
        self.current_size = 0
        self.sample_rate = sample_rate
        
    def add_chunk(self, audio_chunk):
        """Add a new audio chunk to the buffer"""
        chunk_size = len(audio_chunk)
        self.buffer.append(audio_chunk)
        self.current_size += chunk_size
        
        # Remove old chunks if buffer exceeds window size
        while self.current_size > self.window_size:
            old_chunk = self.buffer.popleft()
            self.current_size -= len(old_chunk)
    
    def get_window_audio(self):
        """Get the current window audio as a single array"""
        if not self.buffer:
            return np.array([])
        return np.concatenate(list(self.buffer))
    
    def get_window_duration(self):
        """Get the current window duration in seconds"""
        return self.current_size / self.sample_rate

# Transcription segment with confidence and timing
class TranscriptionSegment:
    def __init__(self, text, start_time, end_time, confidence=1.0, speaker=None):
        self.text = text
        self.start_time = start_time
        self.end_time = end_time
        self.confidence = confidence
        self.speaker = speaker
    
    def __lt__(self, other):
        return self.start_time < other.start_time

class SlidingWindowFusion:
    def __init__(self, window_size_seconds, overlap_seconds):
        self.window_size = window_size_seconds
        self.overlap = overlap_seconds
        self.segments = []
        self.last_processed_time = 0
        
    def add_transcription(self, transcription_result, chunk_start_time):
        """Add transcription results from a new chunk"""
        if 'segments' not in transcription_result:
            return
            
        for segment in transcription_result['segments']:
            # Adjust timing to global time
            global_start = chunk_start_time + segment['start']
            global_end = chunk_start_time + segment['end']
            
            # Only add segments that are in the current window
            if global_end > self.last_processed_time:
                new_segment = TranscriptionSegment(
                    text=segment['text'].strip(),
                    start_time=global_start,
                    end_time=global_end,
                    confidence=segment.get('avg_logprob', 0.5),
                    speaker=segment.get('speaker', None)  # Get speaker from segment
                )
                self.segments.append(new_segment)
    
    def fuse_transcriptions(self, current_time):
        """Fuse overlapping transcriptions and return final result"""
        if not self.segments:
            return []
        
        # Sort segments by start time
        self.segments.sort()
        
        # Remove segments outside the current window
        window_start = current_time - self.window_size
        self.segments = [s for s in self.segments if s.end_time > window_start]
        
        # Group overlapping segments
        fused_segments = []
        current_group = []
        
        for segment in self.segments:
            if not current_group:
                current_group = [segment]
            else:
                # Check if this segment overlaps with the current group
                last_segment = current_group[-1]
                if segment.start_time <= last_segment.end_time + OVERLAP_TOLERANCE:  # Use config tolerance
                    current_group.append(segment)
                else:
                    # No overlap, process current group and start new one
                    fused_segments.append(self._merge_segment_group(current_group))
                    current_group = [segment]
        
        # Process the last group
        if current_group:
            fused_segments.append(self._merge_segment_group(current_group))
        
        self.last_processed_time = current_time
        return fused_segments
    
    def _merge_segment_group(self, segments):
        """Merge overlapping segments in a group"""
        if len(segments) == 1:
            return segments[0]
        
        # Sort by confidence and take the best text
        best_segment = max(segments, key=lambda s: s.confidence)
        
        # Merge timing (take the earliest start and latest end)
        start_time = min(s.start_time for s in segments)
        end_time = max(s.end_time for s in segments)
        
        # For speaker, prefer the one from the best segment, or the most common one
        speakers = [s.speaker for s in segments if s.speaker is not None]
        if speakers:
            # Use the speaker from the best segment if available, otherwise most common
            final_speaker = best_segment.speaker if best_segment.speaker else max(set(speakers), key=speakers.count)
        else:
            final_speaker = None
        
        return TranscriptionSegment(
            text=best_segment.text,
            start_time=start_time,
            end_time=end_time,
            confidence=best_segment.confidence,
            speaker=final_speaker
        )

# Global instances
audio_buffer = SlidingWindowBuffer(SLIDING_WINDOW_SIZE, SAMPLE_RATE)
fusion_engine = SlidingWindowFusion(SLIDING_WINDOW_SIZE, OVERLAP_DURATION)
chunk_counter = 0
    
def list_input_devices():
    print("Available audio input devices:")
    devices = sd.query_devices()
    input_devices = []
    for idx, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            print(f"{idx}: {dev['name']} (inputs: {dev['max_input_channels']})")
            input_devices.append(idx)
    return input_devices

def audio_callback(indata, frames, time_info, status):
    """Callback from sounddevice to collect audio chunks."""
    audio_queue.put(indata.copy())

def audio_streamer(device=None):
    """Streams audio from mic in chunks."""
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=CHUNK_SAMPLES,
        dtype='int16',
        callback=audio_callback,
        device=device
    ):
        print("Recording... Press Ctrl+C to stop.")
        while True:
            time.sleep(0.1)

def process_audio_chunks():
    """Processes each audio chunk from the queue as it arrives."""
    global chunk_counter
    
    while True:
        audio_chunk = audio_queue.get()
        audio_chunk = audio_chunk.flatten().astype(np.float32) / 32768.0  # Convert to float32 in [-1, 1]
        
        # Add to sliding window buffer
        audio_buffer.add_chunk(audio_chunk)
        
        # Calculate timing
        chunk_start_time = chunk_counter * (CHUNK_DURATION - OVERLAP_DURATION)
        current_time = chunk_start_time + CHUNK_DURATION
        
        # Process the current chunk
        process_chunk(audio_chunk, chunk_start_time, current_time)
        
        chunk_counter += 1

def process_chunk(audio_chunk, chunk_start_time, current_time):
    """Process a single audio chunk and update the fusion engine"""
    try:
        # Run Whisper transcription on the chunk
        transcription = model.transcribe(
            audio_chunk, 
            language=WHISPER_LANGUAGE, 
            fp16=False, 
            task=WHISPER_TASK, 
            word_timestamps=True, 
            prompt=''
        )
        
        # Run diarization on the chunk if enabled
        speaker_info = {}
        if ENABLE_DIARIZATION and pipeline is not None:
            import io
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, audio_chunk, SAMPLE_RATE, format='WAV')
            wav_buffer.seek(0)
            
            try:
                diarization = pipeline(wav_buffer)
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    speaker_info[(turn.start, turn.end)] = speaker
            except Exception as e:
                print(f"Diarization error: {e}")
        
        # Add speaker information to transcription segments
        if 'segments' in transcription and speaker_info:
            for segment in transcription['segments']:
                # Find matching speaker for this segment
                segment_speaker = None
                for (turn_start, turn_end), speaker in speaker_info.items():
                    if (segment['start'] >= turn_start and segment['end'] <= turn_end) or \
                       (segment['start'] <= turn_end and segment['end'] >= turn_start):
                        segment_speaker = speaker
                        break
                segment['speaker'] = segment_speaker
        
        # Add to fusion engine if enabled
        if ENABLE_FUSION:
            fusion_engine.add_transcription(transcription, chunk_start_time)
            fused_segments = fusion_engine.fuse_transcriptions(current_time)
        else:
            fused_segments = []
        
        # Display results
        print(f"\n=== Chunk {chunk_counter} (Time: {chunk_start_time:.1f}s - {current_time:.1f}s) ===")
        
        if SHOW_CHUNK_TRANSCRIPTION:
            print("Chunk Transcription:", transcription['text'])
        
        if SHOW_SPEAKER_INFO and speaker_info:
            print("Speakers in chunk:")
            for (start, end), speaker in speaker_info.items():
                print(f"  {speaker}: {start:.1f}s - {end:.1f}s")
        
        if SHOW_FUSED_RESULT and fused_segments:
            print("\n--- Fused Window Result ---")
            for segment in fused_segments:
                speaker_info = f" ({segment.speaker})" if segment.speaker else ""
                print(f"[{segment.start_time:.1f}s - {segment.end_time:.1f}s] {segment.text}{speaker_info}")
        elif ENABLE_FUSION and not fused_segments:
            print("No fused segments yet (window not full)")
            
    except Exception as e:
        print(f"Error processing chunk: {e}")
        import traceback
        traceback.print_exc()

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
        
    print(f"\nSliding Window Configuration:")
    print(f"- Chunk Duration: {CHUNK_DURATION}s")
    print(f"- Overlap Duration: {OVERLAP_DURATION}s")
    print(f"- Window Size: {SLIDING_WINDOW_SIZE}s")
    print(f"- Effective overlap: {OVERLAP_DURATION/CHUNK_DURATION*100:.1f}%")
    
    # Start the streamer and processor in parallel
    stream_thread = threading.Thread(target=audio_streamer,args=(selected_idx,), daemon=True)
    processor_thread = threading.Thread(target=process_audio_chunks, daemon=True)
    stream_thread.start()
    processor_thread.start()

    # Wait for keyboard interrupt
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping...")

if __name__ == "__main__":
    main()
