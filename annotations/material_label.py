import base64
import glob
import os
import numpy as np
import re

from dotenv import load_dotenv
from openai import OpenAI

from annotations.util import read_txt_file, encode_image, set_status_value, get_status_value

class MaterialLabel:
	
	def __init__(self):
		load_dotenv(dotenv_path='/share/bhattacharjee/oahd/.env')
		self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
  
	# Function to store object, material in a hashmap
	def map_material(self, input_string, file_path):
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

		return {"Object" : object_word.rstrip(), "Materials" : materials_word.rstrip(), "Heterogenous Surfaces" : heterogenous_surfaces_word.rstrip(), "File Path" : file_path}

  	#Function to prompt gpt-4o to generate annotations
	def prompt_multi(self, object_audio, object_img):
	
		context = [
    	{"role": "system", 
    	 	"content": "You are an oracle that is part of the Haptic Dataset project. Your role \
    	          		is to inform us what object it is and all the materials that the object is made of. \
    	          		A reacher-grabber will grasp this object from the left and the right.",
    	},
    	{"role": "user",
   		 "content": "You will be provided with an image and a human-generated audio annotation converted to text as input. \
    	            Respond in the following manner: \
    	            1. Object: \
    	            2. Materials: \
    	            3. Heterogenous Surfaces: \
    	            Here are some rules : \
    	            - Under the 'Object' section, specify the object that is being referred to using just the image and the prompt.\
    	            - Under the 'Materials' section, identify all the materials that the object is in contact with, directly or indirectly.\
    	              Choose a material ONLY the following materials lists: [foam, aluminium, wood, steel, dry_wall, plastic, glass, paper, porcelain, granite, cardboard, rubber, vegetable_matter, fabric, brass].\
    	            - If the material specified by text is 'Unknown', use your the image to recognize the materials.\
    	            - Under the 'Heterogenous Surfaces' section, specify if the object is made up of different materials on the two opposing sides."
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
    	              "1. Object: cup 2. Materials: steel, plastic 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: fork 2. Materials: steel 4. Heterogenous Surfaces: No"},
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
    	              "1. Object: cardboard box 2. Materials: cardboard 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 4
			{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a roll of scotch tape."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_3/0614-0628/0618-153133/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: scotch tape roll 2. Materials: plastic 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 5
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
    	              "1. Object: zucchini 2. Materials: vegetable_matter 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 6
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
    	              "1. Object: laptop screen 2. Materials: glass, aluminium 3. Heterogenous Surfaces: Yes"},
									 ],
			},
	
    		# Example 7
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
    	              "1. Object: soup can 2. Materials: aluminium, paper 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 8
			{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a white foam protector."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_2/0614-0805/0617-115629/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: foam protector 2. Materials: foam 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: countertop 2. Materials: wood, paper 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: iPad 2. Materials: glass, aluminium 3. Heterogenous Surfaces: Yes"},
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
    	              "1. Object: table 2. Materials: wood 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: sandal 2. Materials: rubber 3. Heterogenous Surfaces: No"},
									 ],
			},
	
    		# Example 13
    	{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is an empty plastic bottle of alcohol. It currently has no liquid."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_8/0725-0725/0717-192343/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: plastic bottle 2. Materials: hard_plastic 3. Heterogenous Surfaces: No"},
									 ],
			},
	
    		# Example 14
    	{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a tablet drawing pen. It is made of plastic."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0729-0823/0729-224154/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: pen 2. Materials: hard_plastic 3. Heterogenous Surfaces: No"},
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

	#Function to prompt gpt-4o to generate annotations
	def prompt_single(self, object_audio, object_img):
	
		context = [
    	{"role": "system", 
    	 	"content": "You are an oracle that is part of the Haptic Dataset project. Your role \
    	          is to inform us what object it is, and all the materials that the object is made of. \
    	          A reacher-grabber will grasp this object from the left and the right.",
    	},
    	{"role": "user",
   		 "content": "You will be provided with an image and a human-generated audio annotation converted to text as input. \
    	            Respond in the following manner: \
    	            1. Object: \
    	            2. Materials: \
    	            3. Heterogenous Surfaces: \
    	            Here are some rules : \
    	            - Under the 'Object' section, specify the object that is being referred to using just the image and the prompt.\
    	            - Under the 'Materials' section, identify ONLY ONE material that the object is in contact with, directly or indirectly.\
    	              Choose a material ONLY the following materials lists: [foam, aluminium, wood, steel, dry_wall, soft_plastic, hard_plastic, glass, paper, porcelain, granite, cardboard, rubber, vegetable_matter, fabric, brass].\
    	            - If the material specified by text is 'Unknown', use your the image to recognize the materials.\
    	            - Under the 'Heterogenous Surfaces' section, specify if the object is made up of different materials on the two opposing sides."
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
    	              "1. Object: cup 2. Materials: steel 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: fork 2. Materials: steel 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: cardboard box 2. Materials: cardboard 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: bubble wrap 2. Materials: soft_plastic 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: bottle 2. Materials: hard_plastic 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: zucchini 2. Materials: vegetable_matter 3. Heterogenous Surfaces: No"},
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
    	              "1. Object: laptop screen 2. Materials: aluminium 3. Heterogenous Surfaces: Yes"},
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
    	              "1. Object: soup can 2. Materials: steel 3. Heterogenous Surfaces: No"},
									 ],
			},
     
     
		# Example 9
			{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : It is a can, it is made of aluminium."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_2/0819-0909/0909-184946/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: drink can 2. Materials: aluminium 3. Heterogenous Surfaces: No"},
									 ],
			},
     
		# Example 10
			{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a tin can."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_1/1101-1208/1119-235413/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: can 2. Materials: steel 3. Heterogenous Surfaces: No"},
									 ],
			},
     
		# Example 11
			{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a tin of ointment. It is made of metal."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0802-0803/0729-170211/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: ointment tin 2. Materials: aluminium 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 12
			{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is a white foam protector."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_2/0614-0805/0617-115629/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: foam protector 2. Materials: foam 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 13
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
    	              "1. Object: countertop 2. Materials: wood 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 14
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
    	              "1. Object: iPad 2. Materials: aluminium 3. Heterogenous Surfaces: Yes"},
									 ],
			},
	
			# Example 15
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
    	              "1. Object: table 2. Materials: wood 3. Heterogenous Surfaces: No"},
									 ],
			},
	
			# Example 16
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
    	              "1. Object: sandal 2. Materials: rubber 3. Heterogenous Surfaces: No"},
									 ],
			},
     
		# Example 17
    	{"role": "user",
   		 "content": [{"type": "text", "text": "Input audio transcription : This is an empty plastic bottle of alcohol. It currently has no liquid."},
    	             {"type": "image_url",
    	  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_8/0725-0725/0717-192343/image.jpg')}",
										  "detail":"low"},
    	             },
									 ],
			},
    	{"role": "assistant",
   		 "content": [{"type": "text", "text": 
    	              "1. Object: plastic bottle 2. Materials: hard_plastic 3. Heterogenous Surfaces: No"},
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

	def generate_material_label(self, foldername, override=False):
     
		if override: 
			successful_string = "Updated"
		else:
			successful_string = "Generated"
	
		img_path = foldername + "/image.jpg"
		object_img = encode_image(img_path)

		audio_path = foldername + "/text_whisper_corrected.txt"
		audio_transcription = read_txt_file(audio_path)
		print("audio transcription: ", audio_transcription)

		if os.path.exists(foldername + "/labels_v4_corrected.txt") and not override:
			print("Corrected material label exists for ", foldername, ". Skipping prompt.")
			if get_status_value(foldername=foldername, key="material_label") == "None": set_status_value(foldername, "material_label", successful_string)
			return True
		label_path = foldername + "/labels_v4.txt"
		label_corrected_path = foldername + "/labels_v4_corrected.txt"
		
		label = self.prompt_single(audio_transcription, object_img)	
		print(label)
	
		try:
			with open(label_path, "w") as file:
				file.write(label)
				set_status_value(foldername, "material_label", successful_string)
				print("Material label saved")
		except Exception as e:
			print(f"Error saving material label for {foldername}: {e}")
			set_status_value(foldername, "material_label", "Error saving label")
			return False
		try:
			annotation_path = label_corrected_path
			with open(label_corrected_path, "w") as file:
				file.write(label)
				set_status_value(foldername, "material_label", successful_string)
				print("Corrected material label saved")
		except Exception as e:
			print(f"Error saving corrected material label for {foldername}: {e}")
			set_status_value(foldername, "material_label", "Error saving label")
			return False
		print("")
		return True