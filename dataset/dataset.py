
import re
import os
import sys
import glob
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

from data_importer import get_sensor_data
from featurizer import (
    featurize_force, featurize_therm, featurize_cm, featurize_imu,
    featurize_impedance, pad_features, shift_features
)
from util import moving_average
from annotations.vision import Vision, encode_image

@dataclass
class HapticObject:
    object_label: str
    material_label: str
    heterogenous_surfaces_label: bool
    hardness_adjective_label: Optional[str] = None
    temperature_adjective_label: Optional[str] = None
    raw_gpt_probs: dict = field(default_factory=dict)
    segmented_gpt_probs: dict = field(default_factory=dict)
    cropped_gpt_probs: dict = field(default_factory=dict)
    contact_instances: List[dict] = field(default_factory=list)
    contact_durations: List[int] = field(default_factory=list)
    filenames: List[str] = field(default_factory=list)

class HapticDataset():

    # class for loading dataset

    def __init__(self, device=None, folder=None, obj=None, pattern=None, save_name=None, 
                 robot_eval=False, parallel_jaw=False):

        self.device = device
        self.folder = folder
        self.obj = obj
        self.pattern = pattern

        # Create a dictionary to map each feature to an index, so that we can keep track of the order of features
        self.feature_key = {"Force" : 0, 
                            "Active thermal" : 1, 
                            "Passive thermal" : 2, 
                            "Active thermal diff" : 3, 
                            "Passive thermal diff" : 4, 
                            "Contact microphone" : 5, 
                            "Angle" : 6, 
                            "Force diff" : 7, 
                            "Proprioception" : 8, 
                            "Impedance" : 9}

        self.save_name = save_name
        self.robot_eval = robot_eval
        self.parallel_jaw = parallel_jaw

        self.vision_obj = Vision()
        
        self.load_dataset()

    def preprocess_material_labels(self, label_path):
        
        if not os.path.exists(label_path):
            print("Labels don't exist yet!")
            return None

        # load labels from file
        with open(label_path, 'r') as file:
            label_string = file.read().rstrip()
             
        # Define the patterns to match the words in front of "Object:", "Materials:", and "Heterogenous Surfaces:"
        obj_pattern = r"Object:\s*([a-zA-Z\s_-]+)"
        materials_pattern = r"Materials:\s*([a-zA-Z\s._-]+)"
        heterogenous_surfaces_pattern = r"Heterogenous Surfaces:\s*(\w+)"

        # Find the matches
        obj_match = re.search(obj_pattern, label_string)
        materials_match = re.search(materials_pattern, label_string)
        heterogenous_surfaces_match = re.search(heterogenous_surfaces_pattern, label_string)            

        # Extract the words
        obj_word = obj_match.group(1) if obj_match else None
        materials_word = materials_match.group(1) if materials_match else None
        heterogenous_surfaces_word = heterogenous_surfaces_match.group(1) if heterogenous_surfaces_match else None
        
        if obj_word is None or materials_word is None or heterogenous_surfaces_word is None:
            print("GPT could not generate material labels!")
            return None

        material_labels =  {"Object" : obj_word.rstrip(), 
                            "Materials" : materials_word.rstrip(), 
                            "Heterogenous Surfaces" : heterogenous_surfaces_word.rstrip(), 
                            "File Path" : label_path}
        
        if material_labels["Materials"].lower() == "unknown" or material_labels["Materials"].lower() == "n":
            print("Invalid material label: ", material_labels["Materials"])
            return None
        
        return material_labels
    
    def preprocess_adjective_labels(self, label_path):
        
        if not os.path.exists(label_path):
            print("Labels don't exist yet!")
            return None

        # load labels from file
        with open(label_path, 'r') as file:
            label_string = file.read().rstrip()
             
        # Patterns to extract words after each label.
        object_pattern = r"Object:\s*([a-zA-Z\s-]+)"
        hardness_pattern = r"Hardness Adjective:\s*([a-zA-Z\s-]+)"
        temperature_pattern = r"Temperature Adjective:\s*([a-zA-Z\s-]+)"

        # Use regex to find matches.
        object_match = re.search(object_pattern, label_string)
        hardness_match = re.search(hardness_pattern, label_string)
        temperature_match = re.search(temperature_pattern, label_string)

        object_word = object_match.group(1).strip() if object_match else None
        hardness_word = hardness_match.group(1).strip() if hardness_match else None
        temperature_word = temperature_match.group(1).strip() if temperature_match else None

        # Check that all required labels were found.
        if object_word is None or hardness_word is None or temperature_word is None:
            print("GPT could not generate adjective labels!")
            return None

        # Return a dictionary with the extracted labels.
        return {
            "Object": object_word,
            "Hardness Adjective": hardness_word.lower(),
            "Temperature Adjective": temperature_word.lower(),
            "File Path": label_path
        }

    def create_features(self, imu1, imu2, therm, fsr, cm):
        
        force_feature, force_diff_feature = featurize_force(fsr)
        active_therm_feature, passive_therm_feature, active_therm_diff_feature, passive_therm_diff_feature = featurize_therm(therm)
        if active_therm_feature is None or passive_therm_feature is None:
            return None
        cm_feature = featurize_cm(cm)
        angle_z_feature, angular_vel_z_feature, accel_z_feature = featurize_imu(imu1, imu2, len(passive_therm_feature), self.parallel_jaw)
        
        if angle_z_feature is None or angular_vel_z_feature is None or accel_z_feature is None:
            return None
        
        if self.parallel_jaw:
            # For parallel jaw grippers, we will use the relative linear acceleration as proprioception feature and for calculating impedance feature
            proprioception_feature = accel_z_feature
            impedance_feature = featurize_impedance(force_diff_feature=force_diff_feature, accel_z_feature=accel_z_feature, parallel_jaw=self.parallel_jaw)
        else:
            # For non-parallel jaw grippers (such as the CLAMP Device gripper), we will use the relative angular velocity as proprioception feature and for calculating impedance feature
            proprioception_feature = angular_vel_z_feature
            impedance_feature = featurize_impedance(force_diff_feature=force_diff_feature, angular_vel_z_feature=angular_vel_z_feature, parallel_jaw=self.parallel_jaw)
        
        if force_feature is None or \
            active_therm_feature is None or \
            cm_feature is None or \
            angle_z_feature is None or \
            proprioception_feature is None or \
            impedance_feature is None:
                
            if force_feature is None:
                print("Force feature is None")
            if active_therm_feature is None:
                print("Active thermal feature is None")
            if cm_feature is None:
                print("Contact microphone feature is None")
            if angle_z_feature is None:
                print("Angle feature is None")
            if proprioception_feature is None:
                print("Proprioception feature is None")
            if impedance_feature is None:
                print("Impedance feature is None")
            
            print("Some features have returned a None. Skipping...")
            return None
        
        min_len = min(len(feature) for feature in (active_therm_feature, 
                                                   passive_therm_feature, 
                                                   angle_z_feature, 
                                                   force_diff_feature, 
                                                   proprioception_feature, 
                                                   impedance_feature))
        
        # Truncate all features to the minimum length while adding them into a 2-dimensional feature vector
        features = (force_feature[0:min_len],
                    active_therm_feature[0:min_len],
                    passive_therm_feature[0:min_len],
                    active_therm_diff_feature[0:min_len],
                    passive_therm_diff_feature[0:min_len],
                    cm_feature[0:min_len],
                    angle_z_feature[0:min_len], 
                    force_diff_feature[0:min_len],
                    proprioception_feature[0:min_len],
                    impedance_feature[0:min_len])

        # Pad the features to the same length (491 samples)
        final_features = pad_features(features)

        return final_features
    
    def parse_config(self):
        
        ''' This function returns the set of devices, folders and objects to be parsed, based on the arguments passed while creating the HapticDataset object'''
        
        obj = "*" if self.obj is None else self.obj

        if self.robot_eval:
            device = "robot"
        elif self.device is None:
            device = "device_*"
        else:
            device = f"device_{self.device}"
        folder = "*" if self.folder is None else self.folder

        if self.robot_eval:
            pattern = ["trial_1.txt", "trial_2.txt", "trial_3.txt", "trial_4.txt", "trial_5.txt", "trial_6.txt"]
        elif self.pattern is None:
            pattern = ["trial_1.txt", "trial_2.txt", "trial_3.txt", "trial_4.txt", "trial_5.txt"]
        else:
            pattern = self.pattern

        directory = None
        assert directory is not None, "Please set the dataset path here!"
        
        return directory, pattern
    
    def process_labels(self, foldername):
        material_labels_path = os.path.join(foldername, "material_label.txt")
        adjective_labels_path = os.path.join(foldername, "adjective_label.txt")
        
        material_labels = self.preprocess_material_labels(material_labels_path)
        if material_labels is None:
            return None, None
        
        adjective_labels = self.preprocess_adjective_labels(adjective_labels_path)
        if adjective_labels is None:
            return None, None
        
        return material_labels, adjective_labels
    
    def process_images(self, foldername, material_labels):
        img_types = ['raw', 'segmented', 'cropped']
        img_names = ['image.jpg', 'segmented_image.jpg', 'cropped_image.jpg']
        linear_probs_dicts = []
        for img_type, img_name in zip(img_types, img_names):
            img_path = os.path.join(foldername, img_name)
            img = encode_image(img_path)
            heterogenous_surfaces_label = material_labels["Heterogenous Surfaces"]

            linear_probs_name = f"{img_type}_image_linear_probs.npz"
            lp_path = os.path.join(foldername, linear_probs_name)
            if not os.path.exists(lp_path):
                object_pred = self.vision_obj.gpt_prompt_object(img)
                if object_pred is None or object_pred[0] is None:
                    print("No object prediction. Skipping image...")
                    continue
                pred, log_probs = self.vision_obj.gpt_prompt_material(object_pred, img)
                try:
                    pred = self.vision_obj.materials_dict[pred]
                except KeyError:
                    print(f"Material '{pred}' not found. Skipping image...")
                    continue

                print(f"Type: {img_type}")
                print("Predicted Object:", object_pred)
                print("Actual Object:", material_labels["Object"])
                print("Predicted Material:", pred)
                print("Actual Material:", material_labels["Materials"])

                if pred is not None:
                    linear_probs_dict = self.vision_obj.process_log_probs(log_probs)
                    print("Linear probs dict:", linear_probs_dict)
                    np.savez(lp_path, **linear_probs_dict)
                    print("Saved linear probs dict at:", lp_path)
                else:
                    continue
            else:
                linear_probs_dict = dict(np.load(lp_path, allow_pickle=True))
                # print("Linear probs already calculated for", img_type)
            linear_probs_dicts.append(linear_probs_dict)
        return linear_probs_dicts
    
    def process_trial(self, foldername, trial, material_labels, adjective_labels):
        
        # Find matching file for that foldername and trial
        matching_files = glob.glob(os.path.join(foldername, trial))
        if len(matching_files) == 0:
            print(f"{trial} not found.")
            return None
        assert len(matching_files) == 1, "More than one matching file found!"
        filename = matching_files[0]
        if os.path.getsize(filename) == 0:
            return None
        
        # Get sensor data and create features
        try:
            imu1, imu2, therm, fsr, cm = get_sensor_data(filename)
        except Exception as e:
            print(f"Error processing sensor data from {filename}: {e}")
            return None

        features_list = self.create_features(imu1, imu2, therm, fsr, cm)
        if features_list is None:
            print("Features returned None.")
            return None
        
        shifted_features, contact_durations = shift_features(features_list)
        if shifted_features is None:
            print("Shifted features returned None.")
            return None
        
        for shifted_feature in shifted_features:
            if shifted_feature[1][0] < 50:
                print("Initial active temperature too low. Skipping trial.")
                return None
            
            if np.isnan(np.array(shifted_feature)).any():
                print("NaN values found in shifted features. Skipping trial.")
                return None
            
            at_diff = moving_average((shifted_feature[1][1:] - shifted_feature[1][:-1]), window_size=5)
            if at_diff[0] > 0 and np.mean(at_diff[0:15]) > 0:
                print("Invalid temperature gradient. Skipping trial.")
                return None
            
        return shifted_features, contact_durations, filename

    def load_dataset(self):
        
        dataset_objects: List[HapticObject] = []
        directory, pattern = self.parse_config()
        print("Loading full raw dataset from directory: ", directory)
        
        for folderpath in sorted(glob.glob(directory), key=os.path.getctime):
            foldername = os.path.join(*folderpath.split(os.sep)[-3:])
            if not os.path.exists(os.path.join(folderpath, "material_label.txt")):
                continue

            print("*" * 120)
            print("Object folder:", foldername)
            
            material_labels, adjective_labels = self.process_labels(folderpath)
            if material_labels is None or adjective_labels is None:
                print("\033[91mLabels missing. Skipping folder.\033[0m")
                continue
            
            object_label = material_labels["Object"]
            material_label = material_labels["Materials"]
            
            heterogenous_surfaces_label = material_labels["Heterogenous Surfaces"].lower()
            assert heterogenous_surfaces_label in ["yes", "no"], "Invalid heterogenous surfaces label"
            heterogenous_surfaces_label = heterogenous_surfaces_label == "yes"
            
            print("Object label:", object_label)
            print("Material label:", material_label)
            
            hardness_adjective_label = adjective_labels["Hardness Adjective"]
            temperature_adjective_label = adjective_labels["Temperature Adjective"]
            print("Hardness label: ", hardness_adjective_label)
            print("Temperature label: ", temperature_adjective_label)
                
            linear_probs_dicts = self.process_images(folderpath, material_labels)
                
            dataset_obj = HapticObject(
                object_label=object_label,
                material_label=material_label,
                heterogenous_surfaces_label=heterogenous_surfaces_label,
                hardness_adjective_label=adjective_labels.get("Hardness Adjective"),
                temperature_adjective_label=adjective_labels.get("Temperature Adjective"),
                raw_gpt_probs=linear_probs_dicts[0] if len(linear_probs_dicts) > 0 else None,
                segmented_gpt_probs=linear_probs_dicts[1] if len(linear_probs_dicts) > 1 else None,
                cropped_gpt_probs=linear_probs_dicts[2] if len(linear_probs_dicts) > 2 else None,
            )
                    
            for trial in pattern:
                
                # Find all files matching the pattern in the directory
                trial_result = self.process_trial(folderpath, trial, material_labels, adjective_labels)
                if trial_result is None:
                    print(f"\033[91m{trial} skipped.\033[0m")
                    continue
                contact_instances, contact_durations, filename = trial_result
                for contact, contact_duration in zip(contact_instances, contact_durations):
                    dataset_obj.contact_instances.append(contact)
                    dataset_obj.contact_durations.append(contact_duration)
                    dataset_obj.filenames.append(filename)
            
                print(f"\033[92m{trial} added with {len(contact_durations)} contacts \033[0m")
            dataset_objects.append(dataset_obj)

        self.dataset = dataset_objects
    
    def save_dataset(self):
        save_name = self.save_name or datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        save_path = os.path.join(os.getcwd(), "data/datasets", f"{save_name}_base.npz")
        
        self.dataset = {
            "dataset" : self.dataset,
            "feature_key" : self.feature_key
        }
    
        print("Saving dataset to:", save_path)
        np.savez(save_path, **self.dataset)
        print("Dataset saved successfully.")
