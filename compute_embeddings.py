import os
import glob
import pandas as pd
import numpy as np
import re
import pandas as pd
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import pycountry



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load the Whisper model and processor
model_name = "openai/whisper-small"
processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device)
print("Model is on CUDA") if next(model.parameters()).is_cuda else print("Model is on CPU")
# model.eval()
# Get the decoder prompt for Urdu transcription
forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
decoder_input_ids = torch.tensor([x[1] for x in forced_decoder_ids]).unsqueeze(0).to(device)
model.config.forced_decoder_ids = forced_decoder_ids

def extract_file_info(filename):
	try:
		language = filename.split('_')[0]
		speaker = filename.split('_')[1]
		test = int(speaker)
		sentence = ' '.join(filename.split('_')[2:]).lower().replace('.wav', '')
		return language, speaker, sentence
	except:
		return None, None, ' '.join(filename.split('_')).lower().replace('.wav', '')
	


# data = []
# for file in glob.glob('data/original-audios/*.wav'):
# 	filename = os.path.basename(file)
# 	language, speaker, sentence = extract_file_info(filename)
# 	data.append({'accent': language, 'speaker': speaker, 'sentence': sentence, 'path': file})


# df = pd.DataFrame(data)
# american_df = df[df['accent'] == 'american']


all_audio_paths = glob.glob('data/mozilla-common-voice/all-languages/*/clips/*.mp3')

df = pd.DataFrame({'path': all_audio_paths})
df['language-code'] = df['path'].apply(lambda x: x.split('/')[-3])
# Function to get language name from ISO code
def get_language_name(code):
    try:
        # Handle variants and regional codes separately
        if '-' in code:
            base_code = code.split('-')[0]
        else:
            base_code = code
        lang = pycountry.languages.get(alpha_2=base_code) or pycountry.languages.get(alpha_3=base_code)
        return lang.name if lang else None
    except:
        return None    
df['language'] = df['language-code'].apply(get_language_name)

# get a min of (count_of_tries, 50_random_samples) for each language
def get_min_samples_per_language(df, min_samples=50):
    language_counts = df['language'].value_counts()
    languages_to_sample = language_counts[language_counts >= min_samples].index
    
    sampled_df = df[df['language'].isin(languages_to_sample)].groupby('language')[['path','language-code','language']].apply(lambda x: x.sample(n=min(min_samples, len(x)), random_state=42)).reset_index(drop=True)
    
    return sampled_df

sampled_df = get_min_samples_per_language(df, min_samples=50)
l_not_in_whisper = []
# code to whisper dictionary
lang_dict = {}
for l in sampled_df['language'].unique():
    lang = l.lower().split('(')[0].strip().split(' ')[-1]
    code = sampled_df[sampled_df['language'] == l]['language-code'].values[0]
    lang_dict[code] = lang
    try:
        processor.get_decoder_prompt_ids(language=lang, task="transcribe")
    except:
        l_not_in_whisper.append(lang)

print("Languages not supported by Whisper:", l_not_in_whisper)




import librosa
from tqdm import tqdm
from pandarallel import pandarallel
pandarallel.initialize(progress_bar=True, nb_workers=32)

tqdm.pandas()

# Step 2: Function to load and preprocess the audio file
def load_and_preprocess_audio(file_path, processor):
    # Load audio file with librosa
    audio, sr = librosa.load(file_path, sr=16000)  # Whisper expects a 16kHz sampling rate

    # Convert the audio array into input features using the processor
    input_features = processor(audio, sampling_rate=sr, return_tensors="pt", truncation=True, padding="max_length").input_features.to(device)

    return input_features



def generate_embeddings(path):
	input_features = load_and_preprocess_audio(path, processor)

	# Step 3: Generate predictions
	with torch.no_grad():
		outputs = model(input_features=input_features, output_hidden_states=True, decoder_input_ids=decoder_input_ids)
		encoder_embeddings = outputs.encoder_last_hidden_state
		return encoder_embeddings.mean(dim=1)[0]
		# predicted_ids = model.generate(input_features)


# df['embeddings'] = df['path'].progress_apply(lambda x: generate_embeddings(x))
sampled_df['embeddings'] = sampled_df['path'].progress_apply(lambda x: generate_embeddings(x))


sampled_df.to_pickle('data/emb_all_langs.pkl')