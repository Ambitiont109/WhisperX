# Configuration for Sliding Window Real-time Transcription

# Audio Configuration
SAMPLE_RATE = 16000

# Sliding Window Configuration
CHUNK_DURATION = 2  # seconds per chunk
OVERLAP_DURATION = 1  # seconds of overlap between chunks
SLIDING_WINDOW_SIZE = 5  # total window size in seconds

# Whisper Configuration
WHISPER_MODEL_SIZE = 'base'  # 'tiny', 'base', 'small', 'medium', 'large'
WHISPER_LANGUAGE = 'en'
WHISPER_TASK = 'transcribe'  # 'transcribe' or 'translate'

# Diarization Configuration
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

# Processing Configuration
ENABLE_DIARIZATION = True
ENABLE_FUSION = True
OVERLAP_TOLERANCE = 0.1  # seconds tolerance for overlapping segments

# Display Configuration
SHOW_CHUNK_TRANSCRIPTION = True
SHOW_SPEAKER_INFO = True
SHOW_FUSED_RESULT = True 