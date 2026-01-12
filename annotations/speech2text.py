import os
import matplotlib.pyplot as plt
# from data_visualizer import plot_processed_sensor_data
import glob
import time

from openai import OpenAI
import matplotlib.pyplot as plt

# load .env
from dotenv import load_dotenv

from annotations.util import read_txt_file, encode_image, check_status_file, set_status_value, get_status_value

class Speech2Text:
    def __init__(self):
        load_dotenv(dotenv_path='/share/bhattacharjee/oahd/.env')
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        
    # Function to transcribe an audio file using whisper-V2
    def transcribe_audio(self, file_name):
        audio_file = open(file_name, "rb")
        try:
            transcription = self.client.audio.transcriptions.create(model="whisper-1", 
                                                           file=audio_file, 
                                                           )        
            return transcription.text
        except Exception as e:
            print(f"Error transcribing file {file_name}: {e}")
            return None

    def save_audio_transcription(self, foldername):
        
        assert check_status_file(foldername), f"Status file was not found in {foldername}"
    
        matching_files = glob.glob(os.path.join(foldername, "audio.wav"))
        if not (len(matching_files) > 0):
            print("No audio file found. Skipping...")
            set_status_value(foldername, "speech_to_text", "No audio file found")
            return False
        else:
            if os.path.exists(os.path.join(foldername, "text_whisper.txt")) and os.path.getsize(os.path.join(foldername, "text_whisper.txt")) > 0:
                print("Audio transcription already exists. Skipping...")
                if get_status_value(foldername, "speech_to_text") == "None": set_status_value(foldername, "speech_to_text", "Generated")
                return True
            
            audio_file = matching_files[0]
            audio_transcription = self.transcribe_audio(audio_file)
            print("Audio transcription: ", audio_transcription)
            try:
                audio_transcription_path = os.path.join(foldername, "text_whisper.txt")
                with open(audio_transcription_path, "w") as file:
                    file.write(audio_transcription)
                    print("Audio transcription saved")
                    set_status_value(foldername, "speech_to_text", "Generated")
                
            except Exception as e:
                print(f"Error saving audio transcription for {foldername}: {e}")
                set_status_value(foldername, "speech_to_text", "Error saving audio transcription")
                return False
            try:
                audio_transcription_path = os.path.join(foldername, "text_whisper_corrected.txt")
                with open(audio_transcription_path, "w") as file:
                    file.write(audio_transcription)
                    print("Corrected audio transcription saved")
            except Exception as e:
                print(f"Error saving corrected audio transcription for {foldername}: {e}")
                set_status_value(foldername, "speech_to_text", "Error saving audio transcription")
                return False
            return True