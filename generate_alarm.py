import wave
import struct
import math
import os

def generate_beep(filename="alarm.wav", duration=3.0, freq=1200.0, rate=44100):
    """
    Generates a pulsating dual-tone alarm beep sound and saves it as a WAV file.
    
    Parameters:
    - filename: The name of the output WAV file.
    - duration: Total duration of the sound in seconds.
    - freq: Primary alarm frequency in Hz.
    - rate: Sample rate in Hz.
    """
    print(f"Generating alarm audio file: {filename}...")
    num_frames = int(duration * rate)
    data = []
    
    for i in range(num_frames):
        t = i / rate
        # 0.4 seconds beep, 0.15 seconds silence cycle
        cycle = t % 0.55
        if cycle < 0.4:
            # Primary sine wave + secondary harmonics for a harsher alarm sound
            val = 0.6 * math.sin(2 * math.pi * freq * t)
            val += 0.3 * math.sin(2 * math.pi * (freq * 1.25) * t)
            val += 0.1 * math.sin(2 * math.pi * (freq * 0.75) * t)
            # Clip the value and map to 16-bit signed integer range (-32768 to 32767)
            val = max(-1.0, min(1.0, val))
            sample = int(val * 32767 * 0.4)  # 40% volume limit
        else:
            sample = 0
            
        # Pack sample as a 16-bit signed integer (little-endian)
        data.append(struct.pack('<h', sample))
        
    # Ensure directory exists
    dir_name = os.path.dirname(filename)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name)
        
    with wave.open(filename, 'wb') as wav_file:
        wav_file.setnchannels(1)      # Mono channel
        wav_file.setsampwidth(2)      # 2 bytes per sample (16-bit)
        wav_file.setframerate(rate)   # Sample rate
        wav_file.writeframes(b''.join(data))
        
    print(f"Alarm sound saved successfully at {os.path.abspath(filename)}")

if __name__ == "__main__":
    generate_beep()
