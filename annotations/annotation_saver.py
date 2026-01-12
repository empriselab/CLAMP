import os
import json
import glob

# from material_label import MaterialLabel
from annotations.speech2text import Speech2Text
from annotations.material_label import MaterialLabel
from annotations.adjective_label import AdjectiveLabel
from annotations.grounded_SAM_pipeline import PreprocessImages
from annotations.vision import Vision 
from annotations.util import check_status_file, get_status_value

def create_json_file(foldername):
    
    # check if status file exists
    if check_status_file(foldername):
        print(f"Status file already exists.")
        return
    else:
        data = {
            "speech_to_text": "None",
            "material_label": "None",
            "adjective_label":  "None",
            "edited_images": "None",
            "vision_linear_probs": "None",
        }

        json_path = os.path.join(foldername, "status.json")

        with open(json_path, "w") as json_file:
            json.dump(data, json_file, indent=4)
        print(f"Status file created at {json_path}")
        
def run_annotation_pipeline(foldername, speech2text_override=False, material_label_override=False):
    
    speech2text_obj = Speech2Text()
    material_label_obj = MaterialLabel()
    adjective_label_obj = AdjectiveLabel()
    gsam_pipeline_obj = PreprocessImages()
    vision_obj = Vision()
        
    # create status json file
    create_json_file(foldername)
    
    # create speech2text annotation
    if speech2text_obj.save_audio_transcription(foldername) == False:
        print(f"Error in saving audio transcription for {foldername}")
        return
    
    override = speech2text_override
    if material_label_obj.generate_material_label(foldername, override=override) == False:
        print(f"Error in generating material label for {foldername}")
        return
    
    if adjective_label_obj.generate_adjective_label(foldername, override=override) == False:
        print(f"Error in generating adjective label for {foldername}")
        return
    
    override = override or material_label_override
    print(override)
    if gsam_pipeline_obj.save_images(foldername, override=override) == False:
        print(f"Error in saving images for {foldername}")
        return
    
    print(override)
    if vision_obj.save_vision_logits(foldername, override=override) == False:
        print(f"Error in saving vision logits for {foldername}")
        return

def parse_through_directories(device=None, folder=None, object=None):
    
    if device is None:
        device = "device_*"
    else:
        device = "device_" + str(device)
        
    if folder is None:
        folder = "*"
    else:
        folder = folder
        
    if object is None:
        obj = "*"
    else:
        obj = object
        
    directory = f"/share/bhattacharjee/haptic-dataset/robot/widowx_hand/{obj}"
    
    for foldername in sorted(glob.glob(directory), key=os.path.getctime):
        print("-------------------------------------------------------------------------------------------")
        print("")
        print(f"Processing folder: {foldername}")
        
        if os.path.isdir(foldername):
            run_annotation_pipeline(foldername)
        
if __name__ == "__main__":
    
    parse_through_directories()
            
            
            
            
        
        
