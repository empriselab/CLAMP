
import re
import os
import sys
import glob
from copy import deepcopy
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
from sklearn.preprocessing import LabelEncoder

from dataset import HapticObject
from common.util import *

class HapticDatasetFilter():
    
    def __init__(self, 
             save_name, 
             allow_heterogenous_surfaces=False, 
             unseen_objects=False,
             contact_duration_threshold=100,
             keep_features=None,
             img_type=None,
             parallel_jaw=False,
             device_folder_allowlist=None,
             **kwargs):

        
        self.save_name = save_name
        
        self.allow_heterogenous_surfaces = allow_heterogenous_surfaces
        self.contact_duration_threshold = contact_duration_threshold
        self.keep_features = keep_features
        self.device_folder_allowlist = device_folder_allowlist
        
        self.unseen_objects = unseen_objects
        
        self.filtered_dataset = []
        self.filtered_feature_key = {}
        
        self.parallel_jaw = parallel_jaw
        
        self.img_type = img_type
        print("Img type: ", img_type)
        
        if not (self.img_type == "raw" or self.img_type == "segmented" or self.img_type == "cropped"):
            raise ValueError("img_type is currently " + img_type + ". It should be either raw, segmented, or cropped.")
        
        # We keep all materials except "dry wall" and "granite" due to their small class size
        self.keep_material_labels = ["aluminium", "brass", "cardboard", 
			"fabric", "foam", "glass", "hard_plastic", "soft_plastic", "paper", 
            "porcelain", "rubber", "steel", "vegetable_matter", "wood"]
        
        if self.keep_features is None:
            self.keep_features = {"Force", "Active thermal", "Passive thermal",
                                  "Active thermal diff", "Passive thermal diff",
                                  "Contact microphone", "Force diff", 
                                  "Proprioception", "Impedance"} 
        
    def load_base_dataset(self):
        
        # Load dataset from .npz file
        save_path = os.path.join(os.getcwd(), "data/datasets", f"{self.save_name}_base.npz")
        base_file_data = np.load(save_path, allow_pickle=True)
        
        assert base_file_data["dataset"] is not None, "Dataset is empty or does not exist."
        self.base_dataset = base_file_data["dataset"]
        self.base_feature_key = base_file_data["feature_key"].item()
        
    def filter_heterogenous_surfaces(self, obj):
        
        if not self.allow_heterogenous_surfaces and obj.heterogenous_surfaces_label:
            print("Object labelled as 'Heterogenous Surfaces: Yes'. Skipping.")
            return False
        else:
            print("Object labelled as 'Heterogenous Surfaces: No'.")
            return True
        
    def filter_feature_key(self):
        
        self.filtered_idx_list = []
        
        for feature_key, feature_key_idx in self.base_feature_key.items():
            if str(feature_key) in self.keep_features:
                self.filtered_feature_key[feature_key] = feature_key_idx
                self.filtered_idx_list.append(feature_key_idx)
        
        print("Base feature key: ", self.base_feature_key)
        print("Filtered feature key (with old indexing) ", self.filtered_feature_key)
        print("Filtered idx list (with old indexing) ", self.filtered_idx_list)
        
    def reindex_feature_key(self):
        
        idx = 0
        for feature_key in self.filtered_feature_key:
            self.filtered_feature_key[feature_key] = idx
            idx += 1
        
    def filter_features(self):
        
        self.formatted_dataset = self.formatted_dataset[: , self.filtered_idx_list, :]
    
    def filter_by_contact_duration(self, contact_instance, contact_duration, filename):
        
        if contact_duration < self.contact_duration_threshold:
            print(f"\033[91mContact duration (duration: {contact_duration}) less than contact duration threshold ({self.contact_duration_threshold}). Skipping.\033[0m")
            return False
        else:
            print(f"\033[92mAdded contact instance (duration: {contact_duration}) to filtered object.\033[0m")
            return True
    
    def filter_labels(self, obj):
        
        print("Object material label: ", obj.material_label)
        # Filter out objects with materials not in the keep_material_labels list
        if obj.material_label not in self.keep_material_labels:
            print("\033[91mObject material label not in keep_material_labels list. Skipping.\033[0m")
            return False
        else: 
            print("\033[92mObject material label in keep_material_labels list.\033[0m")
            return True

    def filter_device_folder(self, device, folder):
        """
        Joint (device, folder) allowlist filter.

        Rules:
        - allowlist is None or empty → allow everything
        - device not in allowlist → reject
        - allowlist[device] == "*" → allow all folders
        - otherwise folder must be explicitly listed
        """

        if not self.device_folder_allowlist:
            return True

        if device not in self.device_folder_allowlist:
            print(f"\033[91mDevice {device} not in allowlist. Skipping.\033[0m")
            return False

        allowed = self.device_folder_allowlist[device]

        if allowed == "*":
            print(f"\033[92mAll folders allowed for device {device}.\033[0m")
            return True

        if folder not in allowed:
            print(f"\033[91mFolder {folder} not allowed for device {device}. Skipping.\033[0m")
            return False

        print(f"\033[92mDevice {device}, folder {folder} passed allowlist.\033[0m")
        return True
            
    def filter_object(self, obj):
        
        print("*" * 120)
        
        if len(obj.filenames) == 0:
            print("Object has no files. Skipping.")
            return obj
        
        parts = os.path.normpath(obj.filenames[0]).split(os.sep)
        device, folder, obj_name, trial = parts[-4:]
        print("Device:", device, "    Folder:", folder, "   Object:", obj_name)

        if not self.filter_device_folder(device, folder):
            return None
            
        # Allow objects heterogenous surfaces based on config rules
        if not self.filter_heterogenous_surfaces(obj):
            return None
            
        # Filter out objects with materials not in the keep_material_labels list
        if not self.filter_labels(obj):
            return None
            
        filtered_obj = deepcopy(obj)
        filtered_obj.contact_instances = []
        filtered_obj.contact_durations = []
        filtered_obj.filenames = []
            
        for contact_instance, contact_duration, filename in zip(obj.contact_instances, obj.contact_durations, obj.filenames):
            print("-" * 100)
            parts = os.path.normpath(filename).split(os.sep)
            _, _, _, trial = parts[-4:]
            print("Trial: ", trial[-5])
            
            if not self.filter_by_contact_duration(contact_instance, contact_duration, filename):
                continue
            
            if np.max(contact_instance[-2]) < 1 and not self.parallel_jaw:              
                print("Ang vel max value less than 1. Skipping.")
                continue
            
            filtered_obj.contact_instances.append(contact_instance)
            filtered_obj.contact_durations.append(contact_duration)
            filtered_obj.filenames.append(filename)
                
        return filtered_obj
            
    def format_dataset(self):
        
        all_contact_instances = []                   # List to accumulate features arrays
        all_material_labels = []                     # List to store repeated labels (one per feature)
        all_gpt_probs = []                           # List to store repeated GPT probs for given image type (one per feature)
        all_filenames = []                           # List to store filenames (one per feature)
        
        all_obj_material_labels = []                 # List to store object-level labels (one per object)
        all_obj_names = []                           # List to store object names (one per object)
        all_obj_gpt_probs = []                       # List to store object-level GPT probs (one per object)
        obj_contact_lookup = []                      # List mapping each object's features to contact indices
        
        contact_counter = 0  # Global counter for contact indices
    
        # Process each object in the dataset
        for obj in self.base_dataset:
            
            # Filter object based on config rules
            obj = self.filter_object(obj)
            if obj is None:
                print("Object filtered out.")
                continue
            
            contact_instances = obj.contact_instances
            if len(contact_instances) == 0:
                print("No contact instances (above duration threshold) for this object. Skipping.")
                continue
            
            obj_name = obj.filenames[0][:-12]
            filenames = obj.filenames
            
            # stack contact_instances
            contact_arr = np.stack(contact_instances, axis=0)
            filenames_arr = np.stack(filenames, axis=0)
            
            material_label = obj.material_label
            if self.img_type == "raw":
                gpt_probs = obj.raw_gpt_probs
            elif self.img_type == "segmented":
                gpt_probs = obj.segmented_gpt_probs
            else: # self.img_type == "cropped"
                gpt_probs = obj.cropped_gpt_probs
                
            if gpt_probs is None:
                print("No GPT probs for this object. Skipping.")
                continue
            
            # But, material label will be used with each instance of contact, so must be repeated
            repeated_material_labels = np.repeat(material_label, contact_arr.shape[0], axis=0)
            repeated_gpt_probs = np.repeat(gpt_probs, contact_arr.shape[0], axis=0)
            
            # Generate contact indices for this object's features
            num_features = contact_arr.shape[0]
            contact_indices = list(range(contact_counter, contact_counter + num_features))
            contact_counter += num_features
            
            # Append data to lists
            all_contact_instances.append(contact_arr)
            all_material_labels.append(repeated_material_labels)
            all_gpt_probs.append(repeated_gpt_probs)
            all_filenames.append(filenames_arr)
            
            all_obj_material_labels.append(material_label)
            all_obj_gpt_probs.append(gpt_probs)
            all_obj_names.append(obj_name)
            obj_contact_lookup.append(contact_indices)
            
        self.formatted_dataset = np.concatenate(all_contact_instances, axis=0)
        self.formatted_material_labels = np.concatenate(all_material_labels, axis=0)
        self.formatted_gpt_probs = np.concatenate(all_gpt_probs, axis=0)
        self.formatted_filenames = np.concatenate(all_filenames, axis=0)
        
        self.formatted_obj_material_labels = np.array(all_obj_material_labels)
        self.formatted_obj_gpt_probs = np.array(all_obj_gpt_probs)
        self.formatted_obj_names = np.array(all_obj_names)
        
        self.obj_contact_lookup = obj_contact_lookup
        
        self.formatted_feature_key = self.filtered_feature_key
            
        print("\033[92mDataset filtered and formatted!\033[0m")
        
    def encode_labels(self):
        
        label_encoder = LabelEncoder()
        label_encoder.fit(self.formatted_material_labels)
        self.label_encoding = label_encoder.classes_
        
    def save_formatted_dataset(self):
        
        save_path = os.path.join(os.getcwd(), "data/datasets", f"{self.save_name}_filtered.npz")
        
        dataset_dict = {
            
            "dataset": np.array(self.formatted_dataset, dtype=object),
            "feature_key": np.array(self.formatted_feature_key, dtype=object),
            "filenames": np.array(self.formatted_filenames, dtype=object),
            
            "material_labels": np.array(self.formatted_material_labels, dtype=object),
            "gpt_probs": np.array(self.formatted_gpt_probs, dtype=object),
            
            "obj_material_labels": np.array(self.formatted_obj_material_labels, dtype=object),
            "obj_gpt_probs": np.array(self.formatted_obj_gpt_probs, dtype=object),
            "obj_names": np.array(self.formatted_obj_names, dtype=object),
            "obj_contact_lookup": np.array(self.obj_contact_lookup, dtype=object),
            
            "img_type": np.array(self.img_type, dtype=object),
            "label_encoding": np.array(self.label_encoding, dtype=object)
        }
        
        print("Saving dataset to:", save_path)
        np.savez(save_path, **dataset_dict)
        print("Formatted dataset saved successfully.")
        
    def main(self):
        
        self.load_base_dataset()
        self.filter_feature_key()
        self.format_dataset()
        self.filter_features()
        self.reindex_feature_key()
        nan_checker(self.formatted_dataset)
        material_distribution(self.formatted_material_labels)
        self.encode_labels()
        self.save_formatted_dataset()
        
        
                
                
                
        
        
    
    
    