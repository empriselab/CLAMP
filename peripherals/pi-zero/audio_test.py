import pyaudio
import wave

# p = pyaudio.PyAudio()
# for ii in range(p.get_device_count()):
#     print(p.get_device_info_by_index(ii).get('name'))
form = pyaudio.paInt16
chan = 1
samp_rate = 44100
chunk = 4096
record_secs = 10
dev_index = -1
wav_output_filename = 'test1.wav'

audio = pyaudio.PyAudio()

stream = audio.open(format = form, rate = samp_rate, channels = chan, \
                    input_device_index = dev_index, input = True, \
                    frames_per_buffer = chunk)

print("Recording")

frames = []

for ii in range(0, int((samp_rate/chunk)*record_secs)):
    data = stream.read(chunk)
    frames.append(data)

print("Finished recording")

stream.stop_stream()
stream.close()
audio.terminate()

# Save the file as a waveform
wavefile = wave.open(wav_output_filename,'wb')
wavefile.setnchannels(chan)
wavefile.setsampwidth(audio.get_sample_size(form))
wavefile.setframerate(samp_rate)
wavefile.writeframes(b''.join(frames))
wavefile.close()