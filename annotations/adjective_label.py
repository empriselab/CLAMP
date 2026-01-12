import base64
import glob
import os
import numpy as np
import re

from dotenv import load_dotenv
from openai import OpenAI

from annotations.util import read_txt_file, encode_image, set_status_value, get_status_value

class AdjectiveLabel:
	
	def __init__(self):
		load_dotenv(dotenv_path='/share/bhattacharjee/oahd/.env')
		self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

	def prompt_single(self, object_audio, object_img):
	
		context = [
		{"role": "system", 
		 	"content": "You are an oracle that is part of the Haptic Dataset project. Your role \
				  is to inform us what object it is, all the materials that the object is made of, \
				  and adjectives describing the object. A reacher-grabber will grasp this object from the left and the right.",\
		},
		{"role": "user",
   		 "content": "You will be provided with an image and a human-generated audio annotation converted to text as input. \
					Respond in the following manner: \
					1. Object: \
					2. Hardness Adjective: \
					3. Temperature Adjective: \
					Here are some rules : \
					- Under the 'Object' section, specify the object that is being referred to using just the image and the prompt.\
					- Under the 'Hardness Adjectives' section, choose 1 adjective that describes the hardness property.\
					  Choose from: [soft, hard].\
					- Under the 'Temperature Adjectives' section, choose 1 adjective that describes the temperature\
					  Choose from: [hot, cold, neutral]"
			},
		{"role": "user",
   		 "content": "Now, I will include some examples. Please follow the structure of the examples."
			},
	
			# Example 1
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : It's a painted stainless steel cup."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_6/0806-0806/0806-164536/image.jpg')}",
										 "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: cup 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 2
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a cold metal fork taken from the freezer."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_4/0717-0730/0718-205120/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: fork 2. Hardness Adjective: hard 3. Temperature Adjective: cold"},
									 ],
		},
	
			# Example 3
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a cardboard box. I will grab it by its edge. It is made of cardboard."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_14/0716-0723/0709-002759/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: cardboard box 2. Hardness Adjective: soft 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 4
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a bunch of bubble wrap."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_3/0614-0628/0618-174921/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: bubble wrap 2. Hardness Adjective: soft 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 5
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a bottle of ranch, it is made of plastic, it has some condensation on it."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0717-0729/0722-151819/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: bottle 2. Hardness Adjective: hard 3. Temperature Adjective: cold"},
									 ],
		},
	
			# Example 6
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a zucchini."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_9/0614-0702/0705-163940/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: zucchini 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 7
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a laptop screen. I will grasp the thermal sensor on the glass side."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_9/0614-0702/0705-163940/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: laptop screen 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 8
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a can of soup. I'm gonna be grabbing the paper label"},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0717-0729/0722-152017/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: soup can 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 9
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a countertop. It is made of wood but the surface is laminate."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_8/0725-0725/0717-192609/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: countertop 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 10
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is the iPad without the protector."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_2/0614-0805/0617-142817/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: iPad 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 11
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : the table top. I'm grasping the top of the table. I don't know what it's made of."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0717-0729/0722-143940/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: table 2. Hardness Adjective: hard 3. Temperature Adjective: neutral"},
									 ],
		},
	
			# Example 12
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : These are sandals made out of rubber."},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_4/0619-0710/0626-200439/image.jpg')}",
										  "detail":"low"},
					 },
									 ],
		},
		{"role": "assistant",
   		 "content": [{"type": "text", "text": 
					  "1. Object: sandal 2. Hardness Adjective: soft 3. Temperature Adjective: neutral"},
									 ],
		},
	
					
			# Now, the prompt
		{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : " + object_audio},
					 {"type": "image_url",
		  "image_url": {"url" : f"data:image/jpeg;base64,{object_img}",
										  "detail":"low"},
					 },
									 ],
			},  
		]
		
		# Send context to GPT
		completion = self.client.chat.completions.create(
			model="gpt-4o",
			messages=context
		)
	
		return completion.choices[0].message.content

	def generate_adjective_label(self, foldername, override=False):
     
		if override: 
			successful_string = "Updated"
		else:
			successful_string = "Generated" 
	
		img_path = foldername + "/image.jpg"
		object_img = encode_image(img_path)

		audio_path = foldername + "/text_whisper_corrected.txt"
		audio_transcription = read_txt_file(audio_path)
		
		if os.path.exists(foldername + "/labels_adj_v1_corrected.txt") and not override:
			if get_status_value(foldername, "adjective_label") == "None": print("Corrected adjective label exists for ", foldername, ". Skipping prompt.")
			set_status_value(foldername, "adjective_label", successful_string)
			return True		
   
		label_path = foldername + "/labels_adj_v1.txt"
		label_corrected_path = foldername + "/labels_adj_v1_corrected.txt"
		
		label = self.prompt_single(audio_transcription, object_img)	
		print(label)
	
		try:
			with open(label_path, "w") as file:
				file.write(label)
				set_status_value(foldername, "adjective_label", successful_string)
				print("Adjective label saved")
    
		except Exception as e:
			print(f"Error saving adjective label for {foldername}: {e}")
			set_status_value(foldername, "adjective_label", "Error saving label")
			return False
		try:
			annotation_path = label_corrected_path
			with open(label_corrected_path, "w") as file:
				file.write(label)
				set_status_value(foldername, "adjective_label", successful_string)
				print("Corrected adjective label saved")
		except Exception as e:
			print(f"Error saving corrected adjective label for {foldername}: {e}")
			set_status_value(foldername, "adjective_label", "Error saving label")
			return False
		print("")
		return True