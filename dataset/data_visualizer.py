import os
import glob

import matplotlib.pyplot as plt
import numpy as np
import speech_recognition as sr
from scipy import signal
from data_importer import *
import seaborn as sns

from util import plot_features, plot_imu
from data_importer import get_sensor_data, postprocess_imu, postprocess_therm, postprocess_force, postprocess_cm
from featurizer import featurize_impedance, featurize_force, featurize_therm, featurize_imu

# Function to transcribe an audio file

def plot_raw_sensor_data(filename, trial_name):
    """Plot raw IMU, thermal, force, and contact microphone data."""
    imu1_raw, imu2_raw, therm_raw, fsr_raw, cm_raw = get_sensor_data(filename)

    fig = plt.figure(figsize=(18, 10))
    parts = os.path.normpath(filename).split(os.sep)
    device, folder, obj, trial = parts[-4:]
    
    fig.suptitle(
        f"Device: {device}    Folder: {folder}    Object: {obj}    Trial: {trial}",
        fontsize=14,
        y=0.99,
    )

    # Second line: Raw/Processed Data
    fig.text(
        0.5, 0.95, "Raw Data",
        ha="center", va="top",
        fontsize=18, fontweight="bold"
    )

    imu_palette   = sns.color_palette("bright", 3)
    therm_palette = sns.color_palette("husl", 2)
    fsr_palette   = sns.color_palette("deep", 1)
    cm_palette    = sns.color_palette("pastel", 1)

    # --- IMU-1 ---
    plot_features(
        1,
        imu1_raw[:, [0, 1, 2, 3]],
        ["ACCEL X", "ACCEL Y", "ACCEL Z"],
        "IMU-1 Acceleration",
        "",
        "Acceleration (g)",
        imu_palette,
    )
    plot_features(
        3,
        imu1_raw[:, [0, 4, 5, 6]],
        ["GYRO X", "GYRO Y", "GYRO Z"],
        "IMU-1 Gyroscope",
        "Time (s)",
        "Angular Velocity (rad/s)",
        imu_palette,
    )

    # --- IMU-2 ---
    plot_features(
        2,
        imu2_raw[:, [0, 1, 2, 3]],
        ["ACCEL X", "ACCEL Y", "ACCEL Z"],
        "IMU-2 Acceleration",
        "",
        "Acceleration (g)",
        imu_palette,
    )
    plot_features(
        4,
        imu2_raw[:, [0, 4, 5, 6]],
        ["GYRO X", "GYRO Y", "GYRO Z"],
        "IMU-2 Gyroscope",
        "Time (s)",
        "Angular Velocity (rad/s)",
        imu_palette,
    )

    # --- Thermal sensors ---
    plot_features(
        5,
        therm_raw[:, [0, 1]],
        ["Active Thermal"],
        "Thermal Sensor (Active)",
        "",
        "Temperature (°C)",
        therm_palette,
    )
    plot_features(
        7,
        therm_raw[:, [0, 2]],
        ["Passive Thermal"],
        "Thermal Sensor (Passive)",
        "Time (s)",
        "Temperature (°C)",
        therm_palette,
    )

    # --- Force sensor ---
    plot_features(
        6,
        fsr_raw,
        ["Force Sensor"],
        "Force Sensor",
        "",
        "Force (N)",
        fsr_palette,
    )

    # --- Contact microphone ---
    plot_features(
        8,
        cm_raw,
        ["Contact microphone"],
        "Contact Microphone",
        "Time (s)",
        "Bias (V)",
        cm_palette,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
def plot_processed_sensor_data(filename, trial_name):
    """Plot processed IMU, thermal, force, and contact microphone data with smoothing and filters."""
    imu1_raw, imu2_raw, therm_raw, fsr_raw, cm_raw = get_sensor_data(filename)

    # --- Postprocessing ---
    imu1_smoothed = postprocess_imu(imu1_raw)
    imu2_smoothed = postprocess_imu(imu2_raw)
    therm_smoothed = postprocess_therm(therm_raw)
    fsr_processed = postprocess_force(fsr_raw)
    cm_smoothed = postprocess_cm(cm_raw)

    fig = plt.figure(figsize=(18, 10))
    parts = os.path.normpath(filename).split(os.sep)
    device, folder, obj, trial = parts[-4:]
    
    fig.suptitle(
        f"Device: {device}    Folder: {folder}    Object: {obj}    Trial: {trial}",
        fontsize=14,
        y=0.99,
    )

    # Second line: Raw/Processed Data
    fig.text(
        0.5, 0.95, "Processed Data",
        ha="center", va="top",
        fontsize=18, fontweight="bold"
    )

    imu_palette   = sns.color_palette("bright", 3)
    therm_palette = sns.color_palette("husl", 2)
    fsr_palette   = sns.color_palette("deep", 1)
    cm_palette    = sns.color_palette("pastel", 1)

    # --- IMU-1 ---
    plot_features(
        1,
        imu1_smoothed[:, [0, 1, 2, 3]],
        ["ACCEL X", "ACCEL Y", "ACCEL Z"],
        "IMU-1 Acceleration",
        "",
        "Acceleration (g)",
        imu_palette,
    )
    plot_features(
        3,
        imu1_smoothed[:, [0, 4, 5, 6]],
        ["GYRO X", "GYRO Y", "GYRO Z"],
        "IMU-1 Gyroscope",
        "Time (s)",
        "Angular Velocity (rad/s)",
        imu_palette,
    )

    # --- IMU-2 ---
    plot_features(
        2,
        imu2_smoothed[:, [0, 1, 2, 3]],
        ["ACCEL X", "ACCEL Y", "ACCEL Z"],
        "IMU-2 Acceleration",
        "",
        "Acceleration (g)",
        imu_palette,
    )
    plot_features(
        4,
        imu2_smoothed[:, [0, 4, 5, 6]],
        ["GYRO X", "GYRO Y", "GYRO Z"],
        "IMU-2 Gyroscope",
        "Time (s)",
        "Angular Velocity (rad/s)",
        imu_palette,
    )

    # --- Thermal sensors ---
    plot_features(
        5,
        therm_smoothed[:, [0, 1]],
        ["Active Thermal"],
        "Thermal Sensor (Active)",
        "",
        "Temperature (°C)",
        therm_palette,
    )
    plot_features(
        7,
        therm_smoothed[:, [0, 2]],
        ["Passive Thermal"],
        "Thermal Sensor (Passive)",
        "Time (s)",
        "Temperature (°C)",
        therm_palette,
    )

    # --- Force sensor ---
    plot_features(
        6,
        fsr_processed,
        ["Force Sensor"],
        "Force Sensor",
        "",
        "Force (N)",
        fsr_palette,
    )

    # --- Contact microphone ---
    plot_features(
        8,
        cm_smoothed,
        ["Contact microphone"],
        "Contact Microphone",
        "Time (s)",
        "Bias (V)",
        cm_palette,
    )
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.rcParams["keymap.quit"].append(" ")

def plot_impedance(filename, trial_name, parallel_jaw: bool = False):
    """
    Plot impedance features: force, proprioception (angular vel Z or accel Z),
    and impedance ratio.
    Mirrors the same logic as HapticDataset.create_features.
    """
    imu1_raw, imu2_raw, therm_raw, fsr_raw, cm_raw = get_sensor_data(filename)

    # --- Step 1: Extract base features ---
    force_feature, force_diff_feature = featurize_force(fsr_raw)
    active_therm, passive_therm, _, _ = featurize_therm(therm_raw)
    if active_therm is None or passive_therm is None:
        print("Thermal features invalid, skipping plot.")
        return

    angle_z, angular_vel_z, accel_z = featurize_imu(
        imu1_raw, imu2_raw, len(passive_therm), parallel_jaw=parallel_jaw
    )
    if angle_z is None or angular_vel_z is None or accel_z is None:
        print("IMU features invalid, skipping plot.")
        return

    # --- Step 2: Choose proprioception + impedance ---
    if parallel_jaw:
        proprioception_feature = accel_z
        impedance = featurize_impedance(
            force_diff_feature=force_diff_feature,
            accel_z_feature=accel_z,
            parallel_jaw=True,
        )
        proprio_label = "Accel Z"
        proprio_ylabel = "Acceleration (g)"
    else:
        proprioception_feature = angular_vel_z
        impedance = featurize_impedance(
            force_diff_feature=force_diff_feature,
            angular_vel_z_feature=angular_vel_z,
            parallel_jaw=False,
        )
        proprio_label = "Angular Vel Z"
        proprio_ylabel = "Angular Velocity (rad/s)"

    # --- Step 3: Plot ---
    fig = plt.figure(figsize=(18, 8))  # shrink height to leave more space
    parts = os.path.normpath(filename).split(os.sep)
    device, folder, obj, trial = parts[-4:]

    # First line: metadata
    fig.suptitle(
        f"Device: {device}    Folder: {folder}    Object: {obj}    Trial: {trial}",
        fontsize=14,
        y=0.99,
    )

    # Second line: data type
    fig.text(
        0.5, 0.94, "Force, Proprioception, and Impedance Data",
        ha="center", va="top",
        fontsize=18, fontweight="bold"
    )

    imu_palette = sns.color_palette("bright", 3)
    impedance_palette = sns.color_palette("husl", 3)

    # Force sensor
    plot_imu(
        1, np.arange(len(force_feature)), np.array(force_feature).reshape(-1, 1),
        ["Force"], "Force Sensor", "", "Force (N)", imu_palette
    )

    # Proprioception
    plot_imu(
        2, np.arange(len(proprioception_feature)),
        np.array(proprioception_feature).reshape(-1, 1),
        [proprio_label], "Proprioception", "", proprio_ylabel, imu_palette
    )

    # Impedance
    plot_imu(
        3, np.arange(len(impedance)), np.array(impedance).reshape(-1, 1),
        ["Impedance"], "Impedance", "Time (samples)", "Impedance", impedance_palette
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.94])  # push plots downward