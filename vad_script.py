import torch
import numpy as np
import pyaudio
import threading
import queue
import time
from typing import Callable, Optional
from collections import deque


class RealtimeVAD:
    """
    Real-time Voice Activity Detection using Silero VAD.
    Captures audio from microphone and detects speech in real-time.
    """
    
    def __init__(self, 
                 threshold: float = 0.5,
                 sampling_rate: int = 16000,
                 min_silence_duration_ms: int = 500,
                 speech_pad_ms: int = 300,
                 on_speech_start: Optional[Callable] = None,
                 on_speech_end: Optional[Callable] = None,
                 on_audio_chunk: Optional[Callable[[np.ndarray, float], None]] = None):
        """
        Initialize Real-time VAD.
        
        Args:
            threshold: Speech probability threshold (0.0 - 1.0)
            sampling_rate: Audio sampling rate (8000 or 16000)
            min_silence_duration_ms: Minimum silence duration to end speech segment
            speech_pad_ms: Padding around speech segments
            on_speech_start: Callback when speech starts
            on_speech_end: Callback when speech ends (receives audio array)
            on_audio_chunk: Callback for each audio chunk (receives audio and probability)
        """
        self.threshold = threshold
        self.sampling_rate = sampling_rate
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms
        
        # Callbacks
        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end
        self.on_audio_chunk = on_audio_chunk
        
        # Load Silero VAD model
        print("Loading Silero VAD model...")
        self.model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        print("Silero VAD model loaded successfully!")
        
        # Audio parameters
        self.chunk_size = 512 if sampling_rate == 16000 else 256
        self.format = pyaudio.paFloat32
        self.channels = 1
        
        # State management
        self.is_running = False
        self.is_speaking = False
        self.audio_queue = queue.Queue()
        self.speech_buffer = []
        
        # Silence tracking
        self.min_silence_samples = int(sampling_rate * min_silence_duration_ms / 1000)
        self.silence_samples = 0
        
        # Audio stream
        self.audio = None
        self.stream = None
        
        # Processing thread
        self.processing_thread = None
        
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for PyAudio stream."""
        if status:
            print(f"Audio status: {status}")
        
        # Convert bytes to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        
        # Add to processing queue
        self.audio_queue.put(audio_data.copy())
        
        return (in_data, pyaudio.paContinue)
    
    def _process_audio(self):
        """Process audio chunks from queue."""
        print("Audio processing started...")
        
        while self.is_running:
            try:
                # Get audio chunk with timeout
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Ensure correct chunk size
                if len(audio_chunk) != self.chunk_size:
                    continue
                
                # Convert to torch tensor
                audio_tensor = torch.from_numpy(audio_chunk)
                
                # Get speech probability
                speech_prob = self.model(audio_tensor, self.sampling_rate).item()
                
                # Call chunk callback if provided
                if self.on_audio_chunk:
                    self.on_audio_chunk(audio_chunk, speech_prob)
                
                # Speech detection logic
                if speech_prob >= self.threshold:
                    # Speech detected
                    self.silence_samples = 0
                    
                    if not self.is_speaking:
                        # Speech started
                        self.is_speaking = True
                        self.speech_buffer = [audio_chunk]
                        
                        if self.on_speech_start:
                            self.on_speech_start()
                        
                        print(f"\n🎤 Speech started! (prob: {speech_prob:.3f})")
                    else:
                        # Continue speech
                        self.speech_buffer.append(audio_chunk)
                else:
                    # Silence detected
                    if self.is_speaking:
                        self.speech_buffer.append(audio_chunk)
                        self.silence_samples += len(audio_chunk)
                        
                        # Check if silence duration exceeded threshold
                        if self.silence_samples >= self.min_silence_samples:
                            # Speech ended
                            self.is_speaking = False
                            
                            # Concatenate all speech chunks
                            speech_audio = np.concatenate(self.speech_buffer)
                            
                            print(f"🔇 Speech ended! Duration: {len(speech_audio)/self.sampling_rate:.2f}s")
                            
                            if self.on_speech_end:
                                self.on_speech_end(speech_audio)
                            
                            # Reset buffer
                            self.speech_buffer = []
                            self.silence_samples = 0
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error processing audio: {e}")
                import traceback
                traceback.print_exc()
        
        print("Audio processing stopped.")
    
    def start(self):
        """Start real-time VAD."""
        if self.is_running:
            print("VAD is already running!")
            return
        
        self.is_running = True
        
        # Initialize PyAudio
        self.audio = pyaudio.PyAudio()
        
        # Open audio stream
        print(f"\nStarting audio stream...")
        print(f"Sample rate: {self.sampling_rate} Hz")
        print(f"Chunk size: {self.chunk_size} samples")
        print(f"Threshold: {self.threshold}")
        print(f"Min silence: {self.min_silence_duration_ms}ms")
        
        self.stream = self.audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.sampling_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._audio_callback
        )
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self._process_audio)
        self.processing_thread.start()
        
        # Start stream
        self.stream.start_stream()
        
        print("✅ Real-time VAD started! Listening for speech...")
        print("Press Ctrl+C to stop.\n")
    
    def stop(self):
        """Stop real-time VAD."""
        if not self.is_running:
            return
        
        print("\nStopping real-time VAD...")
        self.is_running = False
        
        # Stop stream
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        
        # Close PyAudio
        if self.audio:
            self.audio.terminate()
        
        # Wait for processing thread
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
        
        print("Real-time VAD stopped.")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


def speech_start_callback():
    """Called when speech starts."""
    print("🔊 [CALLBACK] Speech detection started!")


def speech_end_callback(audio_data: np.ndarray):
    """Called when speech ends."""
    duration = len(audio_data) / 16000  # Assuming 16kHz
    print(f"📝 [CALLBACK] Speech ended. Captured {duration:.2f}s of audio ({len(audio_data)} samples)")
    
    # You can process the audio here (e.g., save to file, send to ASR, etc.)
    # Example: Save to file
    # import soundfile as sf
    # sf.write(f'speech_{int(time.time())}.wav', audio_data, 16000)


def audio_chunk_callback(audio_chunk: np.ndarray, probability: float):
    """Called for each audio chunk with speech probability."""
    # Visual indicator
    bar_length = 30
    filled = int(bar_length * probability)
    bar = '█' * filled + '░' * (bar_length - filled)
    
    # Color coding
    if probability >= 0.7:
        status = "🟢 SPEECH"
    elif probability >= 0.4:
        status = "🟡 MAYBE "
    else:
        status = "🔴 SILENT"
    
    # Print on same line
    print(f"\r{status} [{bar}] {probability:.3f}", end='', flush=True)


def main():
    """Main function to run real-time VAD."""
    print("=" * 70)
    print("Real-time Voice Activity Detection")
    print("=" * 70)
    
    # Create real-time VAD instance
    vad = RealtimeVAD(
        threshold=0.5,
        sampling_rate=16000,
        min_silence_duration_ms=500,  # 500ms of silence ends speech
        speech_pad_ms=300,  # 300ms padding
        on_speech_start=speech_start_callback,
        on_speech_end=speech_end_callback,
        on_audio_chunk=audio_chunk_callback
    )
    
    try:
        # Start VAD
        vad.start()
        
        # Keep running until interrupted
        while True:
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    finally:
        vad.stop()
        print("\nGoodbye!")


def simple_example():
    """Simple example using context manager."""
    print("Simple Real-time VAD Example")
    print("-" * 40)
    
    # Using context manager (automatically starts and stops)
    with RealtimeVAD(
        threshold=0.5,
        on_speech_start=lambda: print("🎤 Started speaking!"),
        on_speech_end=lambda audio: print(f"🔇 Stopped speaking! ({len(audio)} samples)")
    ) as vad:
        try:
            print("Speak into your microphone...")
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopping...")


if __name__ == "__main__":
    # Run the main example with visual feedback
    main()
    
    # Or run the simple example:
    # simple_example()