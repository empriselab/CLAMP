import os
import numpy as np
import requests

from openai import OpenAI
from dotenv import load_dotenv

from annotations.util import encode_image, set_status_value, get_status_value, read_txt_file, map_material

class Vision():

	def __init__(self, file_path=None, save_path=None, type=None):      
		
		self.file_path = file_path 
		self.save_path = save_path
		self.image_paths = None
		self.labels_list = None
		self.materials_dict = {
			"A": "aluminium", "B": "brass", "C": "cardboard", 
			"D": "fabric", "E": "foam", "F": "glass", "G": "hard plastic",
			"H": "soft plastic", "I": "paper", "J": "porcelain", "K": "rubber",
			"L": "steel", "M": "vegetable matter", "N": "wood"
		}
		self.letters = list(self.materials_dict.keys())
		self.logit_bias = None
		self.token_ids = None

		load_dotenv('/share/bhattacharjee/oahd/.env')
		self.api_key = os.environ.get("OPENAI_API_KEY")
		self.client = OpenAI(api_key=self.api_key)

	def get_materials_dict(self):
		return self.materials_dict
  
	def gpt_prompt_object(self, image_arr):
	
		headers = {
		"Content-Type": "application/json",
		"Authorization": f"Bearer {self.api_key}"
		}
		payload = {
		  	"model":"gpt-4o",
		  		"messages":[
				{"role": "system", "content": "You are an oracle that can tell the object in the image. \
				 A reacher-grabber will grasp this object from the left and the right."},
				{"role": "user", "content": 
				[{"type": "text", "text": "You are provided with an image of a household object that you are interacting with. \
					Use your understanding of the provided image to determine the primary object in this image. \
					Answer with at most 2 words. IGNORE the reacher-grabber, LEDs and any other attachments on the grabber."}]},
				{"role": "user",
					 "content": "Now, I will include some examples. Please follow the structure of the examples."
				},

				# Example 1
				{"role": "user",
				"content": [{"type": "image_url",
				 "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_6/0806-0806/0806-164536/image.jpg')}",
											 "detail":"low"},
						 },
										 ],
				},
				{"role": "assistant",
				"content": [{"type": "text", "text": "cup"},
										 ],
				},

				# Example 2
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_4/0717-0730/0718-205120/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "fork"},
											 ],
				},

				# Example 3
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_14/0716-0723/0709-002759/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "cardboard box"},
											 ],
				},

				# Example 4
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_3/0614-0628/0618-153133/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "tape roll"},
											 ],
				},

				# Example 5
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_9/0614-0702/0705-163940/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "zucchini"},
											 ],
				},

				# Example 6
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0717-0729/0722-152017/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "soup can"},
											 ],
					},

				# Example 7
				{"role": "user",
				   "content": [{"type": "image_url",
				 "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_2/0614-0805/0617-115629/image.jpg')}",
												  "detail":"low"},
							},
											 ],
				},
		   {	"role": "assistant",
				   "content": [{"type": "text", "text": "foam protector"},
											 ],
				},

				# Example 8
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_8/0725-0725/0717-192609/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "countertop"},
											 ],
				},

				# Example 9
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_4/0619-0710/0626-200439/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
				},
				{"role": "assistant",
					"content": [{"type": "text", "text": "sandals"},
											 ],
				},

				# Now, the prompt
				{"role": "user",
					"content": [{"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{image_arr}",
												  "detail":"low"},
							 },
											 ],
				},
			],
		"temperature":0.0,
		}

		response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
		try: 
			response_json = response.json()
		except:
			return None, None
		try:
			content = response_json['choices'][0]['message']['content']
		except:
			if 'choices' not in response_json:
				error_message = response_json.get('error', {}).get('message', 'Unknown error')
				print(f"Error from API: {error_message}")
				return None, None

		return content
  
	def gpt_prompt_material(self, object_label, image_arr):
		headers = {
		"Content-Type": "application/json",
		"Authorization": f"Bearer {self.api_key}"
		}
		payload = {
		  	"model":"gpt-4o",
		  	"messages":[
				{"role": "system", "content": "You are an oracle that can tell the main material that an object is made of, \
					  given its image. A reacher-grabber will grasp this object from the left and the right."},
				{"role": "user", "content": 
					[{"type": "text", "text": "You are provided with an image of a household object that you are interacting with. \
						Use your understanding of the object and the provided image to determine the primary material of this object. Choose from the following materials ONLY: \
					  	A) aluminium  \
					  	B) brass      \
					  	C) cardboard  \
					  	D) fabric     \
					  	E) foam       \
					  	F) glass      \
					  	G) hard plastic    \
					  	H) soft plastic    \
					  	I) paper      \
					  	J) porcelain  \
					  	K) rubber     \
					  	L) steel      \
					  	M) vegetable matter \
					  	N) wood       \
				  	Which option is correct? Answer with a single letter corresponding to the material in the provided list. Do not provide any additional characters."}]},
				{"role": "user",
					"content": "Now, I will include some examples. Please follow the structure of the examples."
				},

				# Example 1
				{"role": "user",
				 "content": [{"type": "text", "text": "cup."},
							 {"type": "image_url", "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_6/0806-0806/0806-164536/image.jpg')}", "detail":"low"},
							 },],
				},
				{"role": "assistant",
				 "content": [{"type": "text", "text": "L"},],
				},

				# Example 2
				{"role": "user",
				 "content": [{"type": "text", "text": "fork"},
							 {"type": "image_url", "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_4/0717-0730/0718-205120/image.jpg')}", "detail":"low"},
							 },],
				},
				{"role": "assistant",
				 "content": [{"type": "text", "text": "L"},
											 ],
					},

				# Example 3
				{"role": "user",
					"content": [{"type": "text", "text": "cardboard box"},
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_14/0716-0723/0709-002759/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
					},
				{"role": "assistant",
					"content": [{"type": "text", "text": "C"},
											 ],
					},

				# Example 4
				{"role": "user",
					"content": [{"type": "text", "text": "scotch tape roll"},
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_3/0614-0628/0618-153133/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
					},
				{"role": "assistant",
					"content": [{"type": "text", "text": "G"},
											 ],
					},

				# Example 5
				{"role": "user",
					"content": [{"type": "text", "text": "zucchini"},
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_9/0614-0702/0705-163940/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
					},
				{"role": "assistant",
					"content": [{"type": "text", "text": "M"},
											 ],
					},

				# Example 6
				{"role": "user",
					"content": [{"type": "text", "text": "soup can"},
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_5/0717-0729/0722-152017/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
					},
				{"role": "assistant",
					"content": [{"type": "text", "text": "A"},
											 ],
					},

				# Example 7
				{"role": "user",
				   "content": [{"type": "text", "text": "foam protector"},
							{"type": "image_url",
				 "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_2/0614-0805/0617-115629/image.jpg')}",
												  "detail":"low"},
							},
											 ],
					},
		    	{"role": "assistant",
				   "content": [{"type": "text", "text": "E"},
											 ],
					},

				# Example 8
				{"role": "user",
				 "content": [{"type": "text", "text": "countertop"},
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_8/0725-0725/0717-192609/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
					},
				{"role": "assistant",
					"content": [{"type": "text", "text": "N"},
											 ],
					},

				# Example 9
				{"role": "user",
				"content": [{"type": "text", "text": "sandals"},
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{encode_image('/share/bhattacharjee/haptic-dataset/device_4/0619-0710/0626-200439/image.jpg')}",
												  "detail":"low"},
							 },
											 ],
					},
				{"role": "assistant",
					"content": [{"type": "text", "text": "K"},
											 ],
					},

				# Now, the prompt
				{"role": "user",
					"content": [{"type": "text", "text": object_label },
							 {"type": "image_url",
				  "image_url": {"url" : f"data:image/jpeg;base64,{image_arr}",
												  "detail":"low"},
							 },
											 ],
					},
			],
		"temperature"  :0.0,
		"max_tokens"   :1,
		"logprobs"     :True,
		"top_logprobs" :14,
		"logit_bias":self.logit_bias
		}

		response = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
		try: 
			response_json = response.json()
		except:
			return None, None

		try:
			content = response_json['choices'][0]['message']['content']
		except:
			if 'choices' not in response_json:
				error_message = response_json.get('error', {}).get('message', 'Unknown error')
				print(f"Error from API: {error_message}")
				return None, None
		toplog_probs = response_json['choices'][0]['logprobs']                             # Get top logprobs for the first token
		#print(toplog_probs)
		log_probs = response_json['choices'][0]['logprobs']['content'][0]['top_logprobs']  # Get top logprobs for the first token

		return content.strip(), log_probs
  
	def process_log_probs(self, log_probs):

		linear_probs = [np.power(np.exp(entry['logprob']), (1/4)) for entry in log_probs]  # Convert logprobs to linear probabilities
		sum = np.sum(linear_probs)
	  
		absent_letters = self.letters.copy()
	  
		linear_probs_dict = {"aluminium" :  0, "brass" : 0, "cardboard" : 0,
						     "fabric" : 0, "foam" : 0, "glass" : 0, "hard" : 0, "paper" : 0, 
						     "porcelain" : 0, "rubber" : 0, "soft" : 0, "steel" : 0, "vegetable" : 0, "wood" : 0}
	  
		for entry in log_probs:
			if entry['token'] in self.letters:
				absent_letters.remove(entry['token'])
				print(f"Option: {self.materials_dict[entry['token']]}\t Log prob: {entry['logprob']}\t softmax: {np.power(np.exp(entry['logprob']), (1/4))/sum}\t Linear prob: {(np.power(np.exp(entry['logprob']), (1/4))/sum * 100):.2f}%")
	  
				truncated_material = self.materials_dict[entry['token']].split()[0].lower()
				linear_probs_dict[truncated_material] = (np.power(np.exp(entry['logprob']), (1/4))/sum)
	  
		for entry in absent_letters:
			print(f"Option: {self.materials_dict[entry]}\t Log prob: 0\t softmax: 0\t Linear prob: 0")
		
		return linear_probs_dict

	def save_vision_logits(self, foldername, override=False):
     
		if override: 
			successful_string = "Updated"
		else:
			successful_string = "Generated"
	 
		if not os.path.exists(os.path.join(foldername, "labels_v4_corrected.txt")): 
			print("Labels file not found. Skipping...")
			set_status_value(foldername, "vision_linear_probs", "No labels found")
			return False

		# Get the labels
		label_path = os.path.join(foldername, "labels_v4_corrected.txt")
		labels_str = read_txt_file(label_path)
        
		labels = map_material(labels_str, foldername)
		print(labels)
				
		if labels is None or labels["Materials"] is None:
			print("No labels found. Skipping...")
			set_status_value(foldername, "vision_linear_probs", "No labels found")
			return False
				
		if labels["Materials"].lower() == "unknown" or labels["Materials"].lower() == "n":
			print("Invalid material: ", foldername)
			print("Materials: ", labels["Materials"])
			set_status_value(foldername, "vision_linear_probs", "Invalid material")
			return False
				
		types = ['raw', 'segmented', 'cropped']
		img_names = ['image.jpg', 'segmented_images_v0.jpg', 'cropped_images_v0.jpg']
		linear_probs_dicts = [None, None, None]
				
		for type, img_name, linear_probs_dict in zip(types, img_names, linear_probs_dicts):
				
			# Run GPT to get log probs from image
			img_path = os.path.join(foldername, img_name)
			img = encode_image(img_path)
			material_label = labels["Materials"]
					
			linear_probs_name = f"linear_probs_{type}_img_v1.npz"
					
			# print(os.path.exists(os.path.join(foldername, linear_probs_name)))
			if not os.path.exists(os.path.join(foldername, linear_probs_name)) or override:
					
				#calculate linear probs
				object_pred = self.gpt_prompt_object(img)
				if object_pred is None or object_pred[0] is None:
					print("No object prediction. Skipping...")
					set_status_value(foldername, "linear_probs", "No object prediction")
					return False
				pred, log_probs = self.gpt_prompt_material(object_pred, img)
 
				try:
					pred = self.materials_dict[pred]
				except:
					pred = None
					print("Material not found in dictionary. Skipping...")
					set_status_value(foldername, "linear_probs", "Material not found in dictionary")
					return False
						
				print("Type: ", type)
				print("Predicted Object: ", object_pred)
				print("Actual Object: ", labels["Object"])
				print("Predicted Material: ", pred)
				print("Actual Material: ", material_label)
				print("")
					
				if pred is not None:
					linear_probs_dict = self.process_log_probs(log_probs)
		
					print("")
					with open(label_path, 'r') as file:
						data = file.read()
						print(data)

					print("")
					print("Linear probs dict: ", linear_probs_dict)
					np.savez(os.path.join(foldername, linear_probs_name), **linear_probs_dict)
					print("Saved at: ", os.path.join(foldername, linear_probs_name))
					print("Saved linear probs dict!")
					set_status_value(foldername, "linear_probs", successful_string)
				else:
					linear_probs_dict = None
					print("No prediction from GPT. Skipping...")
					set_status_value(foldername, "linear_probs", "No prediction from GPT")
					return False
			else:
				linear_probs_dict = dict(np.load(os.path.join(foldername, linear_probs_name), allow_pickle=True))
				if get_status_value(foldername, "vision_linear_probs") : set_status_value(foldername, "vision_linear_probs", successful_string)

		return True
			
            