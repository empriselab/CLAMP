import io
import os
import re
import glob
import base64
import random
from dataclasses import dataclass
from typing import Any, List, Dict, Optional, Union, Tuple

import cv2
import torch
import requests
import numpy as np
from PIL import Image
import plotly.express as px
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from transformers import AutoModelForMaskGeneration, AutoProcessor, pipeline

from annotations.util_gsam import *
from annotations.util import map_material, set_status_value, read_txt_file, get_status_value

class PreprocessImages:

    def detect(self,
        image: Image.Image,
        labels: List[str],
        threshold: float = 0.3,
        detector_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Use Grounding DINO to detect a set of labels in an image in a zero-shot fashion.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        detector_id = detector_id if detector_id is not None else "IDEA-Research/grounding-dino-tiny"
        object_detector = pipeline(model=detector_id, task="zero-shot-object-detection", device=device)

        labels = [label if label.endswith(".") else label+"." for label in labels]

        results = object_detector(image,  candidate_labels=labels, threshold=threshold)
        results = [DetectionResult.from_dict(result) for result in results]

        return results

    def segment(self,
        image: Image.Image,
        detection_results: List[Dict[str, Any]],
        polygon_refinement: bool = False,
        segmenter_id: Optional[str] = None
    ) -> List[DetectionResult]:
        """
        Use Segment Anything (SAM) to generate masks given an image + a set of bounding boxes.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        segmenter_id = segmenter_id if segmenter_id is not None else "facebook/sam-vit-base"

        segmentator = AutoModelForMaskGeneration.from_pretrained(segmenter_id).to(device)
        processor = AutoProcessor.from_pretrained(segmenter_id)

        try:
            boxes = get_boxes(detection_results)
            inputs = processor(images=image, input_boxes=boxes, return_tensors="pt").to(device)

            outputs = segmentator(**inputs)
            masks = processor.post_process_masks(
                masks=outputs.pred_masks,
                original_sizes=inputs.original_sizes,
                reshaped_input_sizes=inputs.reshaped_input_sizes
            )[0]

            masks = refine_masks(masks, polygon_refinement)

            for detection_result, mask in zip(detection_results, masks):
                detection_result.mask = mask
        except:
            detection_results = None
        return detection_results

    def grounded_segmentation(self,
        image: Union[Image.Image, str],
        labels: List[str],
        threshold: float = 0.3,
        polygon_refinement: bool = False,
        detector_id: Optional[str] = None,
        segmenter_id: Optional[str] = None
    ) -> Tuple[np.ndarray, List[DetectionResult]]:
        if isinstance(image, str):
            image = load_image(image)

        detections = self.detect(image, labels, threshold, detector_id)
        detections = self.segment(image, detections, polygon_refinement, segmenter_id)

        return np.array(image), detections

    def segment_with_black(self,image_array, detections, output_file='segmented_object.png'):
        # Convert image to NumPy array if needed
        if isinstance(image_array, Image.Image):
            image_np = np.array(image_array)
        else:
            image_np = image_array

        # Initialize combined mask
        height, width = image_np.shape[:2]
        combined_mask = np.zeros((height, width), dtype=bool)

        # Create combined mask from detections
        for detection in detections:
            if detection.mask is not None:
                # Ensure the mask is of the correct shape and type
                mask = detection.mask.astype(bool)
                combined_mask = np.logical_or(combined_mask, mask)
            else:
                # Optionally handle detections without a mask
                pass

        # Blacken the background
        output_image = np.zeros_like(image_np)
        output_image[combined_mask] = image_np[combined_mask]

        # Convert to PIL Image and save/show
        output_image_pil = Image.fromarray(output_image)
        #output_image_pil.show()
        #output_image_pil.save(output_file)
        return output_image_pil, output_image
    
    def crop_to_bounding_box(self, image: Union[Image.Image, np.ndarray], detection_results: List[DetectionResult]) -> List[Image.Image]:
        """
        Crop the image to the bounding boxes in the detection results.

        Args:
            image: Input image (PIL.Image or NumPy array).
            detection_results: List of detection results containing bounding box info.

        Returns:
            List of cropped PIL.Image objects.
        """
        # Ensure the image is in PIL format for cropping
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        cropped_images = []

        # Iterate over detection results and crop the image
        for detection in detection_results:
            box = detection.box

            # Ensure box coordinates are integers
            xmin, ymin, xmax, ymax = map(int, [box.xmin, box.ymin, box.xmax, box.ymax])

            # Crop the image
            cropped_image = image.crop((xmin, ymin, xmax, ymax))
            cropped_images.append(cropped_image)

        return cropped_images

    def save_images(self, foldername, override=False):
        
        if override: 
            successful_string = "Updated"
        else:
            successful_string = "Generated"
        
        threshold = 0.3
        detector_id = "IDEA-Research/grounding-dino-base"
        segmenter_id = "facebook/sam-vit-base"
        
        #file_names = glob.glob(files + "/trial_*.txt")
        original_image_path = foldername + "/image.jpg"
        segmented_image_path = foldername + "/segmented_images_v0.jpg"
        cropped_image_path = foldername + "/cropped_images_v0.jpg"
        
        labels_path = foldername + "/labels_v4_corrected.txt"
        labels_str = read_txt_file(labels_path)
        
        labels_dict = map_material(labels_str, foldername)
        labels = [labels_dict['Object']]

        if labels is None or labels[0] is None:
            print("No labels found")
            
            set_status_value(foldername, "edited_images", "No labels found")
            return
      
        # print(original_image_path, ":", labels)

        # generate segmented image

        if os.path.exists(segmented_image_path) and os.path.exists(cropped_image_path) and not override:
            print("Segmented and cropped image already generated!")
            if get_status_value(foldername, "edited_images") == "None" : set_status_value(foldername, "edited_images", successful_string)
            return True
        if original_image_path:
            image_array, detections = self.grounded_segmentation(
            image=original_image_path,
            labels=labels,
            threshold=threshold,
            polygon_refinement=True,
            detector_id=detector_id,
            segmenter_id=segmenter_id
            )
            image = Image.open(original_image_path)
            if detections is None:
                image.save(segmented_image_path)
                image.save(cropped_image_path)
                set_status_value(foldername, "edited_images", successful_string)
                return True
            else:
                segmented_img, _ = self.segment_with_black(image_array, detections)
                segmented_img.save(segmented_image_path)
                
                cropped_imgs = self.crop_to_bounding_box(image, detections)
                cropped_imgs[0].save(cropped_image_path)
                
                set_status_value(foldername, "edited_images", successful_string)
                return True