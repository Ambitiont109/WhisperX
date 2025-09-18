# Real-time Sliding Window Transcription with Speaker Diarization

This project implements a real-time audio transcription system using a sliding window approach with overlapping chunks for improved accuracy and continuous processing.

## How Sliding Window Fusion Works

### Concept
Instead of processing audio in isolated chunks, this system uses overlapping windows to create a continuous, more accurate transcription:

```
Time:    0s    1s    2s    3s    4s    5s    6s    7s    8s
Chunk 1: [========]
Chunk 2:    [========]
Chunk 3:       [========]
Chunk 4:          [========]
Window:  [=================]  (5s sliding window)
```

### Benefits
1. **Continuous Processing**: No gaps between chunks
2. **Improved Accuracy**: Overlapping regions are processed multiple times
3. **Better Context**: Each transcription benefits from context in adjacent chunks
4. **Real-time Output**: Results are available as soon as the window fills

### Fusion Algorithm
1. **Chunk Processing**: Each 2-second chunk is transcribed independently
2. **Overlap Detection**: Segments that overlap in time are identified
3. **Confidence-based Merging**: When segments overlap, the one with higher confidence is selected
4. **Speaker Assignment**: Speaker diarization is applied to each chunk and preserved in fusion
5. **Window Management**: Only segments within the current 5-second window are considered

## Configuration

Edit `config.py` to adjust the system behavior:

```python
# Sliding Window Configuration
CHUNK_DURATION = 2  # seconds per chunk
OVERLAP_DURATION = 1  # seconds of overlap between chunks
SLIDING_WINDOW_SIZE = 5  # total window size in seconds

# Whisper Configuration
WHISPER_MODEL_SIZE = 'base'  # 'tiny', 'base', 'small', 'medium', 'large'
WHISPER_LANGUAGE = 'en'

# Processing Configuration
ENABLE_DIARIZATION = True
ENABLE_FUSION = True
OVERLAP_TOLERANCE = 0.1  # seconds tolerance for overlapping segments
```

## Installation

1. Install required packages:
```bash
pip install sounddevice numpy soundfile openai-whisper torch pyannote.audio python-dotenv
```

2. Set up your HuggingFace token in `.env`:
```
HuggingFace_Token=your_token_here
```

3. Run the application:
```bash
python main.py
```

## Usage

1. The system will list available audio input devices
2. Select your microphone device
3. Start speaking - the system will process audio in real-time
4. Press Ctrl+C to stop

## Output Format

The system provides three types of output:

1. **Chunk Transcription**: Raw transcription of each 2-second chunk
2. **Speaker Information**: Speaker diarization results for each chunk
3. **Fused Window Result**: Final transcription after sliding window fusion

Example output:
```
=== Chunk 0 (Time: 0.0s - 2.0s) ===
Chunk Transcription: Hello, how are you today?
Speakers in chunk:
  SPEAKER_00: 0.0s - 2.0s

--- Fused Window Result ---
[0.0s - 2.0s] Hello, how are you today? (SPEAKER_00)
```

## Advanced Configuration

### Adjusting Window Parameters

- **Smaller chunks** (1s): More frequent updates, higher computational load
- **Larger chunks** (3s): Less frequent updates, better context
- **More overlap**: Better accuracy, higher computational load
- **Larger window**: More context, higher latency

### Performance Tuning

- Use `WHISPER_MODEL_SIZE = 'tiny'` for faster processing
- Set `ENABLE_DIARIZATION = False` to disable speaker detection
- Adjust `OVERLAP_TOLERANCE` for different overlap detection sensitivity

## Technical Details

### Audio Processing Pipeline
1. **Audio Capture**: Continuous audio streaming via sounddevice
2. **Chunking**: Audio is split into overlapping 2-second chunks
3. **Transcription**: Whisper processes each chunk independently
4. **Diarization**: Speaker detection on each chunk
5. **Fusion**: Overlapping segments are merged based on confidence
6. **Output**: Final transcription with speaker labels

### Memory Management
- Audio buffer maintains only the current window (5 seconds)
- Old segments are automatically removed
- Memory usage is constant regardless of recording duration

### Error Handling
- Graceful handling of transcription errors
- Fallback for diarization failures
- Continuous operation even with occasional processing errors

## Troubleshooting

### Common Issues

1. **No audio input detected**: Check microphone permissions and device selection
2. **Diarization errors**: Verify HuggingFace token is valid
3. **High CPU usage**: Reduce chunk duration or use smaller Whisper model
4. **Poor transcription quality**: Increase chunk duration or use larger Whisper model

### Performance Optimization

- Use GPU if available: Change `device="cpu"` to `device="cuda"`
- Reduce overlap for faster processing
- Use smaller Whisper models for real-time applications 