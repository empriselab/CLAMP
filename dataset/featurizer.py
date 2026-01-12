import numpy as np
from math import pi
from scipy.signal import savgol_filter, butter, sosfiltfilt
from statistics import mean

from util import moving_average, downsample, rotate_imu2, rotate_to_frame_2
from data_importer import postprocess_force, postprocess_therm, postprocess_cm, postprocess_imu

def calculate_angular_impedance_feature(force_diff_feature, angular_vel_z_feature):

    force_diff_feature = np.array(force_diff_feature)
    angular_vel_z_feature = np.array(angular_vel_z_feature) * pi/180
    
    # Set negative force differences to zero
    force_diff_feature[force_diff_feature < 0] = 0

    # Compute impedance only where angular velocity > 1 deg/s (in radians)
    threshold = 1 * (pi / 180)
    impedance = np.zeros_like(force_diff_feature)
    valid = angular_vel_z_feature > threshold
    impedance[valid] = force_diff_feature[valid] / angular_vel_z_feature[valid]
    
    # Clip impedance values between 0 and 2
    impedance = np.clip(impedance, 0, 2)

    return impedance.tolist()

def calculate_linear_impedance_feature(force_diff_feature, accel_z_feature):

    force_diff_feature = np.array(force_diff_feature)
    accel_z_feature = np.array(accel_z_feature)

    # Compute impedance feature as ratio of force difference to acceleration
    impedance = (force_diff_feature / accel_z_feature) 
    
    # Clip impedance values to be above 0
    impedance = np.clip(impedance, 0, None)
    
    inf_indices = np.where(np.isinf(impedance))
    
    for idx in inf_indices:
        impedance[idx] = impedance[idx-1]        # assuming surrounding values aren't inf (which seems to be true for our data)
    
    return impedance.tolist()

def featurize_force(force_data):
    
    # Apply initial postprocessing to the force data.
    force_data_processed = postprocess_force(force_data[:,1])
    
    # Apply a moving average filter to smooth the force data.
    force_data_smoothed = moving_average(force_data_processed, window_size=10)
    
    # Compute the first derivative of the force data.
    force_diff_smoothed = moving_average((force_data_smoothed[1:] - force_data_smoothed[:-1]), window_size=10)
    return force_data_smoothed, force_diff_smoothed

def featurize_therm(therm_data):
    
    # Apply initial postprocessing to the thermal data.
    therm_data_processed= postprocess_therm(therm_data)
    
    # Create a low-pass Butterworth filter for active and passive thermal sensor each. 
    passive_therm_filter = butter(2, 20, 'lp', fs=1000, output='sos')
    active_therm_filter = butter(5, 50, 'lp', fs=1000, output='sos')

    # Check if the thermal data is too short to be processed.
    if therm_data_processed.shape[0] < 20 : 
        print("Number of samples received from thermal data is less than 20")
        return None, None, None, None

    # Apply a Butterworth filter to smooth the active thermal sensor data.
    active_therm_smoothed = therm_data_processed[:,1]
    active_therm_smoothed = sosfiltfilt(active_therm_filter, active_therm_smoothed)
        
    # Apply a Savitzky-Golay filter and then a Butterworth filter to smooth the passive thermal sensor data.
    passive_therm_smoothed = savgol_filter(therm_data_processed[:,2], window_length=min(therm_data_processed.shape[0], 40), polyorder=2)
    passive_therm_smoothed = sosfiltfilt(passive_therm_filter, passive_therm_smoothed)
    
    # Check for sensor defects. Usually, sensor defects manifest as very low temperature readings (after conversion to Celsius).
    if np.any(active_therm_smoothed<-30) or np.any(passive_therm_smoothed<-30):
        print("Active or passive therm is less than -30 degrees Celsius. This probably indicates a sensor defect. Check if the pins for the thermistors are connected properly.")
        return None, None, None, None
    
    # Compute the first derivative of the active and passive thermal sensor data and smooth the result.
    passive_therm_diff_smoothed = moving_average((passive_therm_smoothed[1:] - passive_therm_smoothed[:-1]), window_size=5)
    active_therm_diff_smoothed = moving_average((active_therm_smoothed[1:] - active_therm_smoothed[:-1]), window_size=5)
    
    # The order of return is very important here!
    return active_therm_smoothed, passive_therm_smoothed, active_therm_diff_smoothed, passive_therm_diff_smoothed

def featurize_cm(cm):

    # Downsample the contact microphone data to match sampling frequency of other sensors.
    cm = downsample(postprocess_cm(cm[:,1]).squeeze(), window_size=2)
    
    # Apply a moving average filter to smooth the contact microphone data.
    cm_smoothed = moving_average(np.array(cm), window_size=3).tolist()
    
    # Debias the contact microphone data.
    cm_smoothed = cm_smoothed - np.mean(np.array(cm_smoothed[-50:]))
    
    assert len(cm_smoothed) < 500, "Did you downsample the cm data?"
    
    return cm_smoothed

def featurize_imu(imu1, imu2, therm_feature_len, parallel_jaw=False):
    
    # Apply initial postprocessing to the IMU data.
    imu1_smoothed = postprocess_imu(imu1)
    imu2_smoothed = postprocess_imu(imu2)
    
    angle_z_init = 90 if parallel_jaw else -25
        
    # Rotate IMU2 data to align with IMU1 data.
    imu2_gyro_rotated, imu2_accel_rotated, angle_z = rotate_imu2(imu1_data=imu1_smoothed, imu2_data=imu2_smoothed, angle_z_init=angle_z_init, parallel_jaw=parallel_jaw)
    
    # For situations in which the CLAMP device is already pressed at the start of the data collection, the angle data computation diverges
    # greatly as our guess of angle_z_init. Unfortunately, we do not have access to measure angle_z_init so we cannot correct this.
    # In such cases, we set the angle data to zero.
    
    angle_z_max = max(abs(angle_z))

    if angle_z_max > 50:          # we detect the anomalous situation where the angle data is too high
        angle_z = [0.0] * (therm_feature_len)
    else :                      
        angle_z = angle_z - 25      # initial angle offset (for non-parallel jaw grippers)          
        
    if parallel_jaw:               # ignore above computation for parallel jaw grippers
        angle_z = 90 * np.ones_like(angle_z)

    m = imu2_accel_rotated.shape[0]
    n = imu1_smoothed.shape[0]

    # Crop relative gyro readings to the minimum length of the two IMU datasets.
    imu2_gyro_relative = imu2_gyro_rotated[:min(m,n),:] - imu1_smoothed[:min(m,n), 4:7]
    imu2_accel_relative = imu2_accel_rotated[:min(m,n),:] - imu1_smoothed[:min(m,n), 1:4]

    # First, we process the angular velocity feature.
    # Apply a Savitzky-Golay filter to smooth the relative angular velocity data of IMU2 about the z-axis (of IMU1)
    angular_vel_z_feature = savgol_filter(imu2_gyro_relative[:,2], window_length=min(imu2_gyro_relative[:,2].shape[0], 40), polyorder=1)
    
    # Debias the angular velocity data by removing the mean of those data points at which the derivative is close to zero.
    if not np.all(np.array(angular_vel_z_feature) == 0):    
        angular_vel_z_feature_diff = angular_vel_z_feature[1:] - angular_vel_z_feature[:-1]
        angular_vel_z_feature_bias_calc = angular_vel_z_feature[:-1] * (np.abs(np.array(angular_vel_z_feature_diff)) < 0.1)
        bias_array = []
        for item in angular_vel_z_feature_bias_calc:
            if item != 0:
                bias_array.append(item)
                
        # Usually there exception is because there are no data points in bias_array
        try:
            angular_vel_z_feature = angular_vel_z_feature - mean(bias_array)
        except:
            pass
    else:
        print("No angular velocity data seems to have been recorded.")
        return None, None, None
    
    # Now, we process the linear acceleration feature. 
    # We first rotate the relative acceleration to the frame of IMU2.
    
    imu2_accel_relative_rotated = np.zeros_like(imu2_accel_relative)
    
    # Rotate relative acceleration to frame of IMU2, using the angle history.
    for i in range(imu2_accel_relative.shape[0]):
        imu2_accel_relative_rotated[i,:] = rotate_to_frame_2(angle_z=angle_z[i]) @ imu2_accel_relative[i,:]
    
    accel_z_feature = imu2_accel_relative_rotated[:,2]
    
    # Apply a Savitzky-Golay filter to smooth the relative acceleration data of IMU2 about the z-axis (of IMU1)
    accel_z_feature = savgol_filter(accel_z_feature, 21, 3)
    
    # Debias the acceleration data based on mean from the last 50 samples (assuming the device is at rest at the end)
    accel_z_feature = np.array(accel_z_feature) - np.mean(accel_z_feature[:50])
    
    # Compensate for drift (which is assumed to be linear)
    accel_z_feature = accel_z_feature - np.linspace(0, accel_z_feature[-1], len(accel_z_feature))
    
    return angle_z, angular_vel_z_feature, accel_z_feature

def featurize_impedance(force_diff_feature, angular_vel_z_feature=None, accel_z_feature=None, parallel_jaw=False):
    
    # Calculate min length between force diff and angular velocity data.
    if accel_z_feature is None:
        impedance_len = min(len(force_diff_feature), len(angular_vel_z_feature))
    elif angular_vel_z_feature is None:
        impedance_len = min(len(force_diff_feature), len(accel_z_feature))
    
    # Depending on gripper geometry, compute relevant impedance feature.
    if parallel_jaw:
        impedance = calculate_linear_impedance_feature(force_diff_feature=force_diff_feature[:impedance_len], 
                                                       accel_z_feature=accel_z_feature[:impedance_len])
    else:
        impedance = calculate_angular_impedance_feature(force_diff_feature=force_diff_feature[:impedance_len], 
                                                        angular_vel_z_feature=angular_vel_z_feature[:impedance_len])
    
    # Apply a moving average filter to smooth the impedance data.
    impedance = moving_average(impedance, window_size=10)
    
    return impedance
        
def force_activation(force): 
    """
    This function determines contact for the right sensing suite, which involves the FSR, right IMU, and contact mic,
    based on a force thresholding rule. Our rule considers contact when force crosses a threshold and exceeds a further
    'delta threshold' for a further 'offset' timesteps. 
    """

    is_activated = False

    min_force = 0.1       # We determine minimum force using a mixture of absolute and relative force values.
    delta_threshold = 0.1                           # This threshold ensures that we do not count spikes in force (occur due to grasp-related issues) as contact.
    offset = 5                                      # We check delta threshold between two data poitns separated by <offset> timesteps.

    pos, neg = [], []
    
    for i in range(len(force) - offset):
        upward_crossing = (force[i] < min_force and force[i+offset] > min_force)
        sufficient_delta = (force[i+offset] - force[i] > delta_threshold)
        if upward_crossing and not is_activated:
            is_activated = True
            pos.append(i)
            
        downward_crossing = (force[i] > min_force and force[i+offset] < min_force)
        sufficient_delta_down = (force[i+offset] - force[i] < -delta_threshold)
        if downward_crossing and is_activated:
            is_activated = False
            neg.append(i)
    
    if not pos:
        print("No onset of contact detected for force response. Maybe the object was grasped too early. ")
        return None, None
    if not neg:
        neg.append(len(force))
    if len(neg) > len(pos):
        print("Error: length of neg > len of pos")
    if len(neg) < len(pos):
        neg.append(len(force))
        
    # uncomment to print the force activation points for each trial
    # print("Force pos: ", pos)
    # print("Force neg: ", neg)

    return pos, neg

def therm_activation(a_therm):
    """
    This function determines contact for the left sensing suite, which involves the active and passive thermal sensors,
    based on an active thermal thresholding rule. Our rule considers contact when the active thermal difference readings
    crosses a threshold and remains below the threshold for a further 'offset' timesteps.
    'delta threshold' for a further 'offset' timesteps. 
    """
    
    is_activated = False
    
    min_diff_threshold = 0.01                       # Min threshold for active thermal difference readings
    offset = 10                                     # We check if the difference readings remain below the threshold for <offset> timesteps.
    
    # We check if the active thermal readings are below this threshold when detecting loss of contact.
    # This prevents us from counting the on-off response of active thermal sensing (due to the on-off controller) 
    # as switching contact.
    neg_temp_threshold = 53.0                      
    
    therm_diff_data = (a_therm[1:] - a_therm[:-1]) 

    pos, neg = [], []
    
    for i in range(len(therm_diff_data)):
        future_index = min(len(therm_diff_data) - 1, i + offset)
        
        diff_threshold_check = therm_diff_data[i] < - min_diff_threshold
        diff_threshold_check_future = therm_diff_data[future_index] < - min_diff_threshold
        if diff_threshold_check and diff_threshold_check_future and not is_activated:
            pos.append(i)
            is_activated = True

        diff_threshold_check = therm_diff_data[i] > 0
        temp_threshold_check = a_therm[i] < neg_temp_threshold
        if diff_threshold_check and temp_threshold_check and is_activated:
            neg.append(i)
            is_activated = False
    
    if not pos:
        # Unlike force response, no contact detected for thermal response does not necessarily mean that the sensor bed did not make contact with the object. 
        # Heat-insulating materials such as fabric do not produce a significant thermal response. 
        # Thus we do not discard the data point in these situations. 
        pos.append(0)     
                  
    if not neg:
        neg.append(len(a_therm))
    if len(neg) > len(pos):
        print("Error: length of neg > len of pos")
    if len(neg) < len(pos):
        neg.append(len(a_therm))
        
    # uncomment to print the thermal activation points for each trial
    # print("Therm pos: ", pos)
    # print("Therm neg: ", neg)
    
    assert len(pos) == len(neg), "Length of therm pos and neg is not equal"
        
    return pos, neg

pad_config = [
    ('edge', None),   # force
    ('edge', None),   # a_temp
    ('edge', None),   # p_temp
    ('constant', 0),  # a_temp_diff
    ('constant', 0),  # p_temp_diff
    ('edge', None),   # cm
    ('edge', None),   # angle
    ('constant', 0),  # force_diff_feature
    ('constant', 0),  # angular_vel_z_feature
    ('constant', 0)   # impedance
]

def pad_features(features, target_length=491):
    # Combine the padding operation in one comprehension.
    padded_features = tuple(
        np.pad(feat, (0, target_length - len(feat)), mode=mode, constant_values=const)
        if mode == 'constant' else
        np.pad(feat, (0, target_length - len(feat)), mode=mode)
        for feat, (mode, const) in zip(features, pad_config)
    )
    
    return padded_features

def align_index(i, max_count, current_count):
    """
    Adjust an index to account for a difference in event counts.
    This helper maps an index i (from a total of max_count events) to the correct index
    in a list with current_count events.
    """
    return max(0, i - (max_count - current_count))

def assert_padded_lengths(augmented_features, expected_length=491):
    """
    Assert that every feature in augmented_features has the expected length.
    """
    for idx, feature in enumerate(augmented_features):
        assert len(feature) == expected_length, (
            f"Feature at index {idx} has length {len(feature)}; expected {expected_length}"
        )
        
def shift_features(features):
    """ Function to shift dataset"""
    fsr_data, a_therm, p_therm, a_therm_diff, p_therm_diff, cm_sobel, angle, force_diff_feature, angular_vel_z_feature, impedance = features
    force_pos, force_neg = force_activation(fsr_data)
    therm_pos, therm_neg = therm_activation(a_therm)
    
    if force_pos is None or therm_pos is None:
        return None, None
    
    if len(therm_pos) == 0 or len(force_pos) == 0:
        return None, None
    
    features_list = []
    unpadded_lengths = []
    max_events = max(len(force_pos), len(therm_pos))
    for i in range(max_events):
        # Align indices for force and thermal events.
        force_idx = align_index(i, max_events, len(force_pos))
        therm_idx = align_index(i, max_events, len(therm_pos))
            
        # print("i: ", i)
        # print("Force idx: ", force_idx)
        # print("Therm idx: ", therm_idx)
            
        force_pos[force_idx] = max(force_pos[force_idx], 0)
        therm_pos[therm_idx] = max(therm_pos[therm_idx], 0)
        
        force_start = force_pos[force_idx]
        force_end   = force_neg[force_idx]
        therm_start = therm_pos[therm_idx]
        therm_end   = therm_neg[therm_idx]
    
        features_slice = (
            fsr_data[force_start:force_end],
            a_therm[therm_start:therm_end],
            p_therm[therm_start:therm_end],
            a_therm_diff[therm_start:therm_end],
            p_therm_diff[therm_start:therm_end],
            cm_sobel[force_start:force_end],
            angle[force_start:force_end],
            force_diff_feature[force_start:force_end],
            angular_vel_z_feature[force_start:force_end],
            impedance[force_start:force_end]
        )
        features_list.append(features_slice)

        # Use the smaller window length between force and thermal slices.
        unpadded_lengths.append(min(force_end - force_start, therm_end - therm_start))
    
    padded_features = []
    for feat_slice in features_list:
        # Only augment if each feature in the slice has positive length.
        if min(len(feature) for feature in feat_slice) > 0:
            f = pad_features(feat_slice)
            padded_features.append(f)

    # Verify that each augmented feature has the expected length.
    for f in padded_features:
        assert_padded_lengths(f, expected_length=491)
    
    return padded_features, unpadded_lengths