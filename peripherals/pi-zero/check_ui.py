import pygame
import os
from picamera import PiCamera
import time
from time import sleep
import RPi.GPIO as GPIO
import pyaudio
import wave
import collections
import numpy as np
import re
import serial
import time
import multiprocessing
import queue
import sys
from threading import Thread

# Colors for the Pygame display

global black, white
black = 0, 0, 0
white = 255, 255, 255

# Hardcoded list of metric names

METRIC_NAMES = [
    'EXT ADC 0',
    'ACCEL X',
    'ACCEL Y',
    'ACCEL Z',
    'GYRO X',
    'GYRO Y',
    'GYRO Z',
    'ACTIVE THERM',
    'PASSIVE THERM',
    'FSR',
]

# Simple wrapper around collections.deque to maintain a sliding window of the
# last `size` samples (a time and value tuple) and plot these samples onto a
# matplotlib axis.

class MetricStream:
    def __init__(self, name, size):
        self.name = name
        self.size = size
        self.buffer = collections.deque(maxlen=size)

    def write(self, timestamp, value):
        self.buffer.append((timestamp, value))

def decode_event_str(metrics, event_str):
    # Events are serialized as a simple comma separated string.
    elements = event_str.split(',')

    # If there aren't enough values to decode, this event is malformed.
    if len(elements) < 3:
        print(f'Couldnt decode event str {event_str}')
        return

    # Extract the type and timestamp, the first two elements of any event.
    event_type = int(elements[0])
    timestamp_s = int(elements[1])/1000000

    # The fields of the event data are the remaining elements, these have
    # variable type and length depending on the event type.
    fields = elements[2:]

    if event_type == 1:
        # IMU event, log to all IMU data streams
        #
        # All fields are floats, preconvert to floats and unpack into
        # components.
        if len(fields) != 6:
            return

        fields = map(float, fields)
        ax, ay, az, gx, gy, gz = fields

        # Manually log to all streams, there's definitely a cleaner way to do
        # this but this is easily understandable and simple.
        metrics['ACCEL X'].write(timestamp_s, ax)
        
        metrics['ACCEL Y'].write(timestamp_s, ay)
        metrics['ACCEL Z'].write(timestamp_s, az)
        metrics['GYRO X'].write(timestamp_s, gx)
        metrics['GYRO Y'].write(timestamp_s, gy)
        metrics['GYRO Z'].write(timestamp_s, gz)
    elif event_type == 2:
        if len(fields) != 3:
            return

        # Resistive sensors event, same as above, unpack floats fields.
        fields = map(float, fields)
        at, pt, fsr = fields

        # Manually log to all streams, there's definitely a cleaner way to do
        # this but this is easily understandable and simple.
        metrics['ACTIVE THERM'].write(timestamp_s, at)
        metrics['PASSIVE THERM'].write(timestamp_s, pt)
        metrics['FSR'].write(timestamp_s, fsr)
    
# Creates a dict of metrics that map from the given name to a MetricStream of
# the same name. This dict is a nice way to access a collection of name metric
# streams, addressing them by name.
#
# Also returns a mapping of metric names to indexes used for plotting - since
# dict iteration order is not guaranteed, this helps maintain stable plotting
# order.

def init_metrics(names, size):
    metrics = {}
    metric_idxs = {}
    for idx, name in enumerate(names):
        metrics[name] = MetricStream(name, size)
        metric_idxs[name] = idx
    return metrics, metric_idxs

def serial_process(port, msg_q):
    print(f'Opening serial port {port}')
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = 115200
    #ser.timeout = 5
    ser.open()
    if not ser.is_open:
        print(f'ERROR - Failed to open {port}')
        return

    # Discard the first line, which may be partially complete.
    _ = ser.readline() 

    # Buffer messages until the end of time. Or the process ends. Whichever
    # comes first.
    while True:
        try:
            data = ser.readline().decode('utf-8')
            # print(data)
            msg_q.put(data)
        except KeyboardInterrupt:
            break


# Takes all available items from the queue.
def drain_queue(q):
    items = []
    while True:
        try:
            items.append(q.get(block=False))
        except queue.Empty:
            break
    return items



def run_serial_process(port, event_q):
    serial_process(port, event_q)

# Function to drain the queue and write data to a file
def write_data_to_file(event_q, filename):
    with open(filename, 'w') as file:
        while True:
            try:
                data = event_q.get(block=False)
                file.write(data)
                file.write('\n')
            except queue.Empty:
                break
            
def initialize_gpio(button_map):
    GPIO.setmode(GPIO.BCM)
    for k in button_map.keys():
        GPIO.setup(k, GPIO.IN, pull_up_down=GPIO.PUD_UP)

def setup_display(width, height, title):
    os.putenv('SDL_FBDEV', '/dev/fb1')
    pygame.init()
    pygame.mouse.set_visible(False)
    size = width, height
    return pygame.display.set_mode(size)

def load_images(image_path, arrow_path, audio_path):
    icon = pygame.image.load(image_path)
    arrow = pygame.image.load(arrow_path)
    aud = pygame.image.load(audio_path)
    return icon, arrow, aud

def display_text(window, font, text, position):
    text_surface = font.render(text, True, black)
    text_rect = text_surface.get_rect(center=position)
    window.fill(white)
    window.blit(text_surface, text_rect)
    pygame.display.flip()

def record_audio(samp_rate, chunk, record_secs, folder):
    wav_output_filename = os.path.join(folder, 'audio.wav')
    print(wav_output_filename)
    audio = pyaudio.PyAudio()
    stream = audio.open(format=pyaudio.paInt16, rate=samp_rate, channels=1, input_device_index = -1, input=True,
                        frames_per_buffer=chunk)
    print("Recording")

    frames = []
    for _ in range(int((samp_rate / chunk) * record_secs)):
        data = stream.read(chunk)
        frames.append(data)

    print("Finished recording")
    stream.stop_stream()
    stream.close()
    audio.terminate()
    wave_file = wave.open(wav_output_filename, 'wb')
    wave_file.setnchannels(1)
    wave_file.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
    wave_file.setframerate(samp_rate)
    wave_file.writeframes(b''.join(frames))
    wave_file.close()
    
def timer(window, font, text, t):
    text = font.render(text, True, black)
    window.fill(white)
    # window.blit(aud, aud_r)
    width = 640
    bottom = 300
    text_rect = text.get_rect(center=(width //2 , 250))
    window.blit(text, text_rect)
    pygame.display.update()
    while t > 0:
        text2 = font.render('%d s'%t, True, black)
        text_rect2 = text2.get_rect(center=(width //2 , bottom))
        window.fill(white)
        #window.blit(aud, aud_r)
        window.blit(text, text_rect)
        window.blit(text2, text_rect2)
        pygame.display.update()
        t = t - 1
        sleep(1)
               

def main():
    button_map = {23: (255, 0, 0), 22: (0, 255, 0), 27: (0, 0, 255), 17: (0, 0, 0)}
    folder_name = "/home/pi/Desktop/data"
    image_path = "/home/pi/Desktop/data/image.jpg"
    arrow_path = "/home/pi/Desktop/data/arrow_image.jpg"
    audio_path = "/home/pi/Desktop/data/audio.jpg"
    font_size = 50
    width, height = 640, 480
    title = "Haptic dataset"

    initialize_gpio(button_map)
    window = setup_display(width, height, title)
    font = pygame.font.SysFont("montserrat", font_size)
    icon, arrow, aud = load_images(image_path, arrow_path, audio_path)
    arrow_r = icon.get_rect(center = (290, 350))
    aud_r= icon.get_rect(center = (width //2, 100))
    iconr = icon.get_rect(center = (width //2, 100))
    text = font.render("Ready for new object? Press here.", True, black)
    text_rect = text.get_rect(center=(width //2 , 220))
    window.fill(white)
    window.blit(text, text_rect)
    # window.blit(icon, iconr)
    window.blit(arrow, arrow_r)
    pygame.display.flip()
    running = True
    
    port = "/dev/ttyACM0"
    event_q = multiprocessing.Queue()
    p = multiprocessing.Process(target=run_serial_process, args=(port, event_q), daemon=True)
    p.start()
    
    task = -2
    try:
        while running:
            for (k, v) in button_map.items():
                # if GPIO.input(17) == False:
                #     pygame.quit()
                #     running = False
                if GPIO.input(22) == False:
                    if task == -2:
                        display_text(window, font, "Press this button to capture image.", (width // 2, 220))
                        window.blit(icon, iconr)
                        window.blit(arrow, arrow_r)
                        pygame.display.flip()
                        task = task + 1
                        sleep(2)
                    elif task == -1:
                        timestamp = time.strftime("%m%d-%H%M%S")
                        time_stamped_folder = os.path.join(folder_name, f"{timestamp}")
                        if not os.path.exists(time_stamped_folder):
                            os.makedirs(time_stamped_folder)
                        
                        picture_path = os.path.join(time_stamped_folder, "image.jpg")
                        
                        try:
                            camera = PiCamera()
                            camera.start_preview()
                            sleep(5)
                    
                            camera.capture(picture_path)
                            camera.stop_preview()
                            print("Picture saved")
                        finally:
                            camera.close()
                            
                        display_text(window, font, "Picture saved!", (width // 2, height // 2))
                        sleep(1)
                        
                        text = font.render("Press here to start recording.", True, black)
                        text_rect = text.get_rect(center=(width //2 , 220))
                        window.fill(white)
                        window.blit(aud, aud_r)
                        window.blit(text, text_rect) 
                        window.blit(arrow, arrow_r)
                        pygame.display.flip()
                        task = task + 1
                    elif task == 0:
                        timer(window, font, "Describe the object in", 3)
                            
                        # Start 10 second countdown Thread

                        ct_thread = Thread(target = timer, args=(window, font, "Recording ends in", 10))
                        ct_thread.start()
                        
                        #  Start audio Thread

                        audio_thread = Thread(target = record_audio, args = (44100, 4096, 10, time_stamped_folder))
                        audio_thread.start()
                        
                        # Join Threads

                        ct_thread.join()
                        audio_thread.join()
                        
                        display_text(window, font, "Recording complete!", (width // 2, height // 2))
                        sleep(1)
                        metrics, metric_idxs = init_metrics(METRIC_NAMES, 2*500)
                        num_metrics = len(metrics)
                        task = task + 1
                        display_text(window, font, "Press here to start grasping.", (width // 2, height // 2))
                        window.blit(arrow, arrow_r)
                        pygame.display.flip()

                    # Create a message queue and start the background serial reader process
                    elif task > 0:
                        trial_number = task
                        timer(window, font, "Grasp object in", 5)   
                        filename = os.path.join(time_stamped_folder, f'trial_{trial_number}.txt')
                        ct_thread = Thread(target = timer, args=(window, font, "Hold the SAME object for", 10))
                        ct_thread.start()
                        items = drain_queue(event_q)

                        with open(filename, 'w') as file:
                            # Now drain the queue and write to the file
                            t0 = time.time() 
                            while time.time()-t0 <= 10:
                                try:
                                    items = drain_queue(event_q)
                                    if len(items) == 0:
                                        time.sleep(0.01)
                                        continue
                                    for msg in items:
                                        decode_event_str(metrics, msg)
                                        # Write the data to the file
                                        file.write(msg)
                                        file.write('\n')
                                except KeyboardInterrupt:
                                    break      
                                      
                        text = font.render('Trial %d complete' %trial_number, True, black)
                        window.fill(white)
                        text_rect = text.get_rect(center=(width //2 , 250))
                        window.blit(text, text_rect)
                        file_stats = os.stat(filename)
                        pygame.display.update()
                        pygame.display.flip()                    
                        sleep(2)     
                        if file_stats.st_size == 0: 
                            display_text(window, font, "Something went wrong. Shutting down.", (width // 2, height // 2))
                            pygame.display.flip()   
                            sleep(5)
                            display_text(window, font, "Disconnect from power.", (width // 2, 220))
                            os.system("sudo shutdown -h now")         
                        task = task + 1
                        if task > 5:
                            display_text(window, font, "All 5 trials complete!", (width // 2, 220))
                            sleep(3)
                            display_text(window, font, "Ready for new object? Press here", (width // 2, 220))
                            window.blit(arrow, arrow_r)
                            window.blit(icon, iconr)
                            pygame.display.flip()
                            task = -1
                        else:
                            display_text(window, font, "Click here to start next trial.", (width // 2, height // 2))
                            window.blit(arrow, arrow_r)
                            pygame.display.flip()           

                if GPIO.input(23) == False:
                    with os.scandir(folder_name) as entries:
                        folders = [entry.name for entry in entries if entry.is_dir()]
                        num = len(folders)
                    display_text(window, font, f"{num}/100 objects completed!", (width // 2, 220))
                    pygame.display.update()
                    sleep(5)

                    
                    display_text(window, font, "Ready for new object? Press here.", (width // 2, 220))
                    window.blit(arrow, arrow_r)
                    window.blit(icon, iconr)
                    pygame.display.update()
                if GPIO.input(27) == False:
                    display_text(window, font, "Shutting down!", (width // 2, 220))
                    pygame.display.update()
                    sleep(3)
                    display_text(window, font, "Disconnect from power.", (width // 2, 220))
                    os.system("sudo shutdown -h now")
                sleep(0.1)
        pygame.quit()
    except Exception as e:
        print(f"An error occurred: {e}")
        pygame.quit()

if __name__ == "__main__":
    main()
    
