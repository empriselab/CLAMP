Instructions for enabling all the peripherals with Raspberry Pi Zero 2 W and running the User Interface.
Raspberry OS version: Raspberry Pi OS Bullseye (Legacy, 32-bit) 

Raspberry Pi Camera Module
------------------
Ensure that the original ribbon cable that comes with the Pi Cam is replaced by the ribbon cable compatible with the Raspberry Pi Zero 2 W  **(IMPORTANT) with the power supply off or it may damage the camera**. Run ``sudo raspi-config`` in the terminal, then navigate to 'interfaces' to enable the 'Legacy Camera' and reboot. To check if the camera is detected, run ``vcgencmd get_camera`` on the terminal to check if it says supported: 1 and detected: 1. Now, you can run the ``camera.py`` script.

USB Microphone
------------------
Follow these instructions carefully for enabling the USB microphone: https://makersportal.com/blog/2018/8/23/recording-audio-on-the-raspberry-pi-with-python-and-a-usb-microphone

In terminal:

```
sudo apt-get install libportaudio0 libportaudio2 libportaudiocpp0 portaudio19-dev
sudo pip3 install pyaudio
```
The ``dev_index`` variable in ``audio_test.py`` is currently set to '-1', which should be enough to auto detect the microphone. But can be changed manually according to the index of the microphone. Set the volume of the USB microphone to the maximum using Alsamixer or in the desktop environment. Run the ``audio_test.py`` to test the microphone.

Adafruit PiTFT 
------------------
In terminal:

```
cd ~
sudo apt-get update
sudo apt-get install -y git python3-pip
pip3 install --upgrade adafruit-python-shell click
git clone https://github.com/adafruit/Raspberry-Pi-Installer-Scripts.git
cd Raspberry-Pi-Installer-Scripts
cd ~
sudo pip3 install --upgrade adafruit-python-shell click==7.0
sudo apt-get install -y git
```
Now for HDMI mirroring, do the following in the terminal: 

```
cd Raspberry-Pi-Installer-Scripts
sudo -E env PATH=$PATH python3 adafruit-pitft.py --display=22 --rotation=270 --install-type=fbcp
```
Reboot and put on the PiTFT. It should mirror the HDMI output. 

If everything works, run the script `` buttons.py `` to check all the buttons.

**DO NOT TRY THE INTERACTIVE INSTALLATION.** If the PiTFT appears white even after installing the scripts, do this:
* Disconnect the Pi from the power source.
* In the SD card, find the ``congfig.txt`` file, uncomment the line ``hdmi_safe=1`` and restart the Pi.
* In the safe mode, run `` sudo -E env PATH=$PATH python3 adafruit-pitft.py --install-type=uninstall ``

User Interface
------------------
The interface is created using PyGame which is preinstalled. 

Autostart PyGame interface at boot 
------------------
In terminal:
```
sudo nano /etc/xdg/lxsession/LXDE-pi/autostart
```
Add this line:
```
@/usr/bin/python /home/pi/Desktop/check_ui.py
```
Reboot and now the interface should run on boot. 

DO THIS AT THE VERY END
```
sudo -E env PATH=$PATH python3 adafruit-pitft.py --install-type=uninstall
sudo -E env PATH=$PATH python3 adafruit-pitft.py --display=22 --rotation=270 --install-type=fbcp
```