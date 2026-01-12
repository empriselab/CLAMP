import base64
import json
import os
import cv2
import re

from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from typing import Any, List, Dict, Optional, Union, Tuple

from dataclasses import *

#Function to encode audio file (if needed)
def read_txt_file(audio_path):
    with open(audio_path, 'r') as file:
        data = file.read().rstrip()
        return data
    
def encode_image(image_input):
    """Encode image to base64 from file path or numpy array."""
    
    # File path
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"File not found: {image_input}")
        
        with open(image_input, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    # Numpy array
    elif isinstance(image_input, np.ndarray):
        image = Image.fromarray(image_input.astype('uint8'), 'RGB')
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    else:
        raise TypeError("Input must be file path (str) or numpy array")

def set_status_value(foldername, key, value):
    json_path = os.path.join(foldername, "status.json")
    with open(json_path, "r") as json_file:
        data = json.load(json_file)
        
    try:
        data[key] = value
    except Exception as e:
        print(f"Error setting status value for {key}: {e}")
        
    with open(json_path, "w") as json_file:
        json.dump(data, json_file, indent=4)
    # print(f"Status value for {key} set to {value}")
    
def get_status_value(foldername, key):
    json_path = os.path.join(foldername, "status.json")
    with open(json_path, "r") as json_file:
        data = json.load(json_file)
    return data[key]
        
def check_status_file(foldername):
	json_path = os.path.join(foldername, "status.json")
	return os.path.isdir(foldername) and os.path.exists(json_path) and os.path.getsize(json_path) > 0

## material and adjective maps

# Function to store object, material in a hashmap
def map_material(input_string, file_path):
	# Define the patterns to match the words in front of "Object:", "Materials:", and "Heterogenous Surfaces:"
	object_pattern = r"Object:\s*([a-zA-Z\s_-]+)"
	materials_pattern = r"Materials:\s*([a-zA-Z\s-]+)"
	heterogenous_surfaces_pattern = r"Heterogenous Surfaces:\s*(\w+)"

	# Find the matches
	object_match = re.search(object_pattern, input_string)
	materials_match = re.search(materials_pattern, input_string)
	heterogenous_surfaces_match = re.search(heterogenous_surfaces_pattern, input_string)

  	# Extract the words
	object_word = object_match.group(1) if object_match else None
	materials_word = materials_match.group(1) if materials_match else None
	heterogenous_surfaces_word = heterogenous_surfaces_match.group(1) if heterogenous_surfaces_match else None

	if object_word is None or materials_word is None or heterogenous_surfaces_word is None:
		return {"Object" : None, "Materials" : None, "Adjectives" : None, "Heterogenous Surfaces" : None}

	return {"Object" : object_word.rstrip(), "Materials" : materials_word.rstrip(), "Heterogenous Surfaces" : heterogenous_surfaces_word.rstrip(), "File Path" : file_path}

# Function to store object, adjective in a hashmap
def map_adjective(input_string, file_path):
		
	object_pattern = r"Object:\s*([a-zA-Z\s_-]+)"
	hardness_adjective_pattern = r"Hardness Adjective:\s*([a-zA-Z\s_-]+)"
	temperature_adjective_pattern = r"Temperature Adjective:\s*([a-zA-Z\s_-]+)"

	# Find the matches
	object_match = re.search(object_pattern, input_string)
	hardness_adjective_match = re.search(hardness_adjective_pattern, input_string)
	temperature_adjective_match = re.search(temperature_adjective_pattern, input_string)

	# Extract the words
	object_word = object_match.group(1) if object_match else None
	hardness_adjective_word = hardness_adjective_match.group(1) if hardness_adjective_match else None
	temperature_adjective_word = temperature_adjective_match.group(1) if temperature_adjective_match else None
	
	if object_word is None or hardness_adjective_word is None or temperature_adjective_word is None:
		return {"Object" : None, "Materials" : None, "Adjectives" : None, "Heterogenous Surfaces" : None}
 
	return {"Object" : object_word.rstrip(), "Hardness Adjective" : hardness_adjective_word.rstrip(), "Temperature Adjective" : temperature_adjective_word.rstrip(), "File Path" : file_path}