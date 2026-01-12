import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import cos, sin, pi

def downsample(arr, window_size=2):
    return [np.mean(arr[i-window_size+1:i+1]) for i in range(window_size-1, len(arr), window_size)]

def moving_average(arr, window_size=3):
    # Pad the beginning with the first element to fill in the initial windows
    padded = np.pad(arr, (window_size - 1, ), mode='edge')
    # Compute the moving average: for each position in the original array,
    # take the average of the current and previous (window_size - 1) elements.
    return np.array([np.mean(padded[i:i+window_size]) for i in range(len(arr))])

def rotate_to_frame_1(angle_z=-20, angle_x=-90):
    
    ''' Rotates the data from frame 2 to frame 1. Remember that since the CLAMP device has one degree of freedom, 
    this rotation matrix is time-varying, and depends on the value of angle_z. 
    The other two angles are fixed.
    
    The frame transformations can as follows:
    IMU 1 frame -----(rotation about Z)-----> --------(rotation about X by -90 deg)-------> IMU 2 frame 
    These rotations are about fixed frames, thus the premultiplication of the rotation matrices.
    '''
    
    angle_z = angle_z * pi / 180
    angle_x = angle_x * pi / 180
    
    R = np.array([[cos(angle_z), -sin(angle_z), 0], [sin(angle_z), cos(angle_z), 0], [0, 0, 1]])
    R = R @ np.array([[1, 0, 0], [0, cos(angle_x), -sin(angle_x)], [0, sin(angle_x), cos(angle_x)]])
    
    return R

def rotate_to_frame_2(angle_z=-20, angle_x=-90):
    
    ''' Rotates the data from frame 1 to frame 2. For simplicity, we will use the inverse of the rotation matrix 
    that is obtained from rotate_to_frame_1() function. 
    '''
    
    return rotate_to_frame_1(angle_z=angle_z, angle_x=angle_x).T

def integrate_angle(imu1_gyro, imu2_gyro, angle_z_init):
    
    ''' We rotate the second IMU's gyroscope data into the frame of the first IMU, and integrate the z-axis rotation.'''

    assert imu1_gyro.shape == imu2_gyro.shape, "IMU data shapes do not match."
    time_period = 0.02                          # Sampling rate of the IMUs is 50Hz

    num_samples = imu1_gyro.shape[0]
    imu2_gyro_rotated = np.zeros_like(imu2_gyro)
    angle_z_hist = np.zeros(num_samples)
    
    angle_z = angle_z_init

    for i in range(num_samples):
        angle_z_hist[i] = angle_z
        imu2_gyro_rotated[i,:] = rotate_to_frame_1(angle_z=angle_z) @ imu2_gyro[i,:]
        angle_z = angle_z + (imu2_gyro_rotated[i,2] - imu1_gyro[i,2]) * time_period

    return imu2_gyro_rotated, angle_z_hist

def rotate_imu2(imu1_data, imu2_data, angle_z_init, parallel_jaw=False):
    
    '''Rotate IMU2 accelerometer data to align with IMU1's frame using the provided angle history.
    This is important because our device has one degree of freedom, thus needing the device state (in terms of Z-angle in frame 1).'''
    
    # Separate gyroscope and accelerometer data
    n1, _ = imu1_data.shape
    n2, _ = imu2_data.shape

    imu1_gyro = imu1_data[0:min(n1, n2), 4:]
    imu2_gyro = imu2_data[0:min(n1, n2), 4:]
    imu1_accel = imu1_data[0:min(n1, n2), 1:4]
    imu2_accel = imu2_data[0:min(n1, n2), 1:4]

    # unbias the IMU gyros based on last 50 samples (1 second) of data (assuming the device is stationary at the end)
    imu1_gyro_unbiased = imu1_gyro - np.mean(imu1_gyro[-50:], axis=0)
    imu2_gyro_unbiased = imu2_gyro - np.mean(imu2_gyro[-50:], axis=0)

    # rotate IMU2 to be in frame of IMU1.
    imu2_gyro_rotated, angle_z_hist = integrate_angle(imu1_gyro=imu1_gyro_unbiased, imu2_gyro=imu2_gyro_unbiased, angle_z_init=angle_z_init)
    imu2_accel_rotated = np.zeros_like(imu2_accel)
    
    if parallel_jaw:
        angle_z_hist = 90 * np.ones_like(angle_z_hist)      # ignore above computation for parallel jaw grippers

    for i in range(imu1_accel.shape[0]):
        imu2_accel_rotated[i,:] = rotate_to_frame_1(angle_z=angle_z_hist[i]) @ imu2_accel[i,:]

    return imu2_gyro_rotated, imu2_accel_rotated, angle_z_hist

# Plotting with Seaborn for a more modern look
def plot_features(position, data, labels, title, xlabel, ylabel, palette, linewidth=2.5):
    ax = plt.subplot(4, 2, position)
    for i in range(1, len(data[0])):
        sns.lineplot(x=data[:, 0], y=data[:, i], label=labels[i-1], ax=ax, color=palette[i-1], linewidth=linewidth)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend()

def plot_imu(position, time, data, labels, title, xlabel, ylabel, palette, linewidth=2.5):
    ax = plt.subplot(3, 1, position)
    for i in range(0, len(data[0])):
        sns.lineplot(x=time, y=data[:, i], label=labels[i], ax=ax, color=palette[i-1], linewidth=linewidth)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend()

def plot_impedance(position, time, data, labels, title, xlabel, ylabel, palette, linewidth=2.5, limit_setter=False):
    ax = plt.subplot(3, 1, position)
    for i in range(0, len(data[0])):
        sns.lineplot(x=time, y=data[:, i], label=labels[i], ax=ax, color=palette[i-1], linewidth=linewidth)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if(limit_setter):
        ax.set_ylim(-50,50)
    ax.legend()