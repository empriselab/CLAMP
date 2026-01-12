import collections
import re
import serial
import time
import multiprocessing
import queue

# Hardcoded list of metric names
METRIC_NAMES = [
    'EXT ADC 0',
    'EXT ADC 1',
    'EXT ADC 2',
    'EXT ADC 3',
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
# last `size` samples (a time and value tuple).
class MetricStream:
    def __init__(self, name, size):
        self.name = name
        self.size = size
        self.buffer = collections.deque(maxlen=size)

    def write(self, timestamp, value):
        self.buffer.append((timestamp, value))

def decode_event_str(metrics, event_str):
    # Events are serialized as a simple comma-separated string.
    elements = event_str.split(',')

    # If there aren't enough values to decode, this event is malformed.
    if len(elements) < 3:
        print(f'Could not decode event str {event_str}')
        return

    # Extract the type and timestamp, the first two elements of any event.
    try:
        event_type = int(float(elements[0]))
        timestamp_s = float(elements[1]) / 1000000
    except ValueError as e:
        print(f"Error converting to integer: {e}")
        return
    print(timestamp_s)
    # The fields of the event data are the remaining elements, these have
    # variable type and length depending on the event type.
    fields = elements[2:]

    if event_type == 0:
        if len(fields) != 2:
            return
        # EXT_ADC event, log to corresponding channel's stream
        channel = int(fields[0])
        metric_name = f'EXT ADC {channel}'
        metrics[metric_name].write(timestamp_s, int(fields[1]))
    elif event_type == 1:
        # IMU event, log to all IMU data streams
        if len(fields) != 6:
            return
        fields = map(float, fields)
        ax, ay, az, gx, gy, gz = fields
        metrics['ACCEL X'].write(timestamp_s, ax)
        metrics['ACCEL Y'].write(timestamp_s, ay)
        metrics['ACCEL Z'].write(timestamp_s, az)
        metrics['GYRO X'].write(timestamp_s, gx)
        metrics['GYRO Y'].write(timestamp_s, gy)
        metrics['GYRO Z'].write(timestamp_s, gz)
    elif event_type == 2:
        if len(fields) != 3:
            return
        # Resistive sensors event, unpack float fields.
        fields = map(float, fields)
        at, pt, fsr = fields
        metrics['ACTIVE THERM'].write(timestamp_s, at)
        metrics['PASSIVE THERM'].write(timestamp_s, pt)
        metrics['FSR'].write(timestamp_s, fsr)

# Creates a dict of metrics that map from the given name to a MetricStream of
# the same name.
def init_metrics(names, size):
    metrics = {}
    for name in names:
        metrics[name] = MetricStream(name, size)
    return metrics
# It is important to not drop data, and the serial rx buffer is small, and the
# plotting is slow... What we can do is read from the serial port in a separate
# process and just stash the raw messages in a really large queue, then process
# them in bulk in the main loop. This will help ensure that even if the main
# loop is busy drawing plots, the other process can service the serial
# connection and just buffer the received data.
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


def drain_queue(q):
    items = []
    while True:
        try:
            items.append(q.get(block=False))
        except queue.Empty:
            break
    return items
# Get port from args
#
import sys
port = sys.argv[1]

# Connect to the serial port and discard the first line, which may contain partial
# data and is maybe invalid.
# Initialize metric streams
metrics = init_metrics(METRIC_NAMES, 2*500)

# Create a message queue
event_q = multiprocessing.Queue()

# Open a file to save the data
filename = "/home/pi/Desktop/sensor_data.txt"
with open(filename, 'w') as file:
    # Create the background serial reader process
    p = multiprocessing.Process(target=lambda: serial_process(port, event_q), daemon=True)
    p.start()

    # Now drain the queue and write to the file
    while True:
        try:
            items = drain_queue(event_q)
            if len(items) == 0:
                time.sleep(0.001)
                continue

            print(f'Read {len(items)} from queue!')
            for msg in items:
                decode_event_str(metrics, msg)
                # Write the data to the file
                file.write(msg)
                file.write('\n')
                
        except KeyboardInterrupt:
            break

# Close the file
file.close()
