"""
Live Microphone Recording Module

Handles real-time audio recording from microphone with visual feedback.
Supports continuous recording with start/stop controls.
"""

import sounddevice as sd
import numpy as np
import soundfile as sf
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple
import threading
import logging
import sys

logger = logging.getLogger(__name__)


class MicrophoneRecorder:
    """
    Records audio from microphone in real-time with visual feedback.
    
    Attributes:
        sample_rate: Sample rate for recording (default: 16000 Hz)
        channels: Number of audio channels (default: 1 - mono)
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        output_dir: str = "data"
    ):
        """
        Initialize the microphone recorder.
        
        Args:
            sample_rate: Sample rate in Hz (default: 16000)
            channels: Number of channels (default: 1 - mono)
            output_dir: Directory to save recordings
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.is_recording = False
        self.audio_data = None
        self.stream = None
        self.max_level = 0.0
        
    def list_input_devices(self) -> None:
        """List available input devices."""
        try:
            devices = sd.query_devices()
            
            print("\n" + "="*60)
            print("AVAILABLE AUDIO INPUT DEVICES")
            print("="*60)
            
            default_input = sd.default.device[0]
            
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    device_name = device['name']
                    input_channels = device['max_input_channels']
                    sample_rate = int(device['default_samplerate'])
                    
                    print(f"\n[{i}] {device_name}")
                    print(f"    Input Channels: {input_channels}")
                    print(f"    Sample Rate: {sample_rate} Hz")
                    
                    # Mark default device
                    if i == default_input:
                        print(f"    ✓ DEFAULT DEVICE")
            
            print("\n" + "="*60 + "\n")
            
        except Exception as e:
            logger.error(f"Error listing devices: {str(e)}")
    
    def start_recording(self, device_index: Optional[int] = None) -> None:
        """
        Start recording from microphone.
        
        Args:
            device_index: Audio device index (None for default)
        
        Raises:
            RuntimeError: If audio device cannot be opened
        """
        try:
            self.is_recording = True
            self.audio_data = []
            self.max_level = 0.0
            
            # Start recording in background thread
            record_thread = threading.Thread(
                target=self._record_audio,
                args=(device_index,)
            )
            record_thread.daemon = True
            record_thread.start()
            
            logger.info("Recording started")
            
        except Exception as e:
            raise RuntimeError(f"Failed to start recording: {str(e)}")
    
    def stop_recording(self) -> Optional[str]:
        """
        Stop recording and save to file.
        
        Returns:
            Path to saved audio file, or None if no data recorded
        """
        self.is_recording = False
        
        # Wait a bit for recording thread to finish
        import time
        time.sleep(0.5)
        
        # Save audio data
        if self.audio_data and len(self.audio_data) > 0:
            try:
                audio_array = np.concatenate(self.audio_data)
                
                # Generate filename with timestamp
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = self.output_dir / f"recording_{timestamp}.wav"
                
                sf.write(str(output_path), audio_array, self.sample_rate)
                logger.info(f"Recording saved: {output_path}")
                return str(output_path)
            except Exception as e:
                logger.error(f"Error saving recording: {str(e)}")
                return None
        
        return None
    
    def _record_audio(self, device_index: Optional[int] = None) -> None:
        """
        Internal method to record audio in background thread.
        """
        try:
            def audio_callback(indata, frames, time_info, status):
                if status:
                    logger.debug(f"Audio stream status: {status}")
                
                # Copy audio data
                audio_chunk = indata[:, 0].copy() if self.channels == 1 else indata.copy()
                self.audio_data.append(audio_chunk)
                
                # Calculate audio level
                level = np.sqrt(np.mean(audio_chunk ** 2))
                if level > self.max_level:
                    self.max_level = level
            
            # Open audio stream
            with sd.InputStream(
                device=device_index,
                samplerate=self.sample_rate,
                channels=self.channels,
                callback=audio_callback,
                blocksize=1024
            ):
                # Keep stream open while recording
                while self.is_recording:
                    import time
                    time.sleep(0.05)
        
        except Exception as e:
            logger.error(f"Recording thread error: {str(e)}")
    
    def get_recording_duration(self) -> float:
        """Get duration of recorded audio in seconds."""
        if self.audio_data and len(self.audio_data) > 0:
            total_samples = sum(len(chunk) for chunk in self.audio_data)
            return total_samples / self.sample_rate
        return 0.0
    
    def get_audio_level(self) -> float:
        """Get current audio level (0.0 to 1.0)."""
        if not self.audio_data or len(self.audio_data) == 0:
            return 0.0
        
        try:
            audio_array = np.concatenate(self.audio_data)
            level = np.sqrt(np.mean(audio_array ** 2))
            # Normalize to 0-1 range
            return min(level * 10, 1.0)
        except:
            return 0.0


class InteractiveRecorder:
    """
    User-friendly interface for recording with visual feedback.
    """
    
    def __init__(self, sample_rate: int = 16000):
        """Initialize interactive recorder."""
        self.recorder = MicrophoneRecorder(sample_rate=sample_rate)
        self.recording_thread = None
    
    def run_interactive(self, device_index: Optional[int] = None) -> Optional[str]:
        """
        Run interactive recording interface.
        
        Returns:
            Path to saved audio file
        """
        print("\n" + "="*60)
        print("🎤 LIVE MICROPHONE RECORDING")
        print("="*60)
        
        try:
            # Start recording
            self.recorder.start_recording(device_index=device_index)
            
            print("\n✓ Recording started!")
            print("Press ENTER to stop and process...\n")
            
            # Start status thread
            status_thread = threading.Thread(target=self._show_recording_status)
            status_thread.daemon = True
            status_thread.start()
            
            # Wait for user to press Enter
            input()
            
            # Stop recording
            print("\nStopping recording...")
            output_path = self.recorder.stop_recording()
            
            if output_path:
                duration = self.recorder.get_recording_duration()
                print(f"\n✓ Recording saved: {output_path}")
                print(f"  Duration: {duration:.2f} seconds\n")
                return output_path
            else:
                print("\n❌ Failed to save recording\n")
                return None
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Recording interrupted by user")
            self.recorder.stop_recording()
            return None
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")
            logger.exception("Recording error")
            return None
    
    def _show_recording_status(self) -> None:
        """Display real-time recording status."""
        import time
        
        start_time = time.time()
        
        while self.recorder.is_recording:
            elapsed = time.time() - start_time
            level = self.recorder.get_audio_level()
            
            # Create visual bar
            bar_length = 30
            filled = int(bar_length * level)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            # Display status
            status = (
                f"\r⏱️  Time: {elapsed:06.2f}s | "
                f"🔊 Level: [{bar}] {level*100:3.0f}%"
            )
            
            sys.stdout.write(status)
            sys.stdout.flush()
            
            time.sleep(0.1)
        
        # Clear the line
        sys.stdout.write("\r" + " "*80 + "\r")
        sys.stdout.flush()
