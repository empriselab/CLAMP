import os
from picamera import PiCamera
import time
from time import sleep

# Create time stamp for naming the folder
timestamp = time.strftime("%m%d-%H%M%S")

# Define path to the folder
folder_name = f"/home/pi/Desktop/images"
if not os.path.exists(folder_name):
    os.makedirs(folder_name)
print(folder_name)
# Initialize camera
camera = PiCamera()

try:
    picture_path = os.path.join(folder_name, f"{timestamp}.jpg")
    camera.start_preview()
    sleep(15)
    
    camera.capture(picture_path)
    camera.stop_preview()
    print("Picture saved")
finally:
    
    camera.close()
