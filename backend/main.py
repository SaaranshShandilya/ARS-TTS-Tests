from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.responses import FileResponse, JSONResponse
import io
import torch
from pydantic import BaseModel
import tempfile
import time
import soundfile as sf
import numpy as np
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor,pipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from transformers import AutoModelForTextToWaveform, AutoModel
import scipy
import torch
import os
import librosa
import ffmpeg
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from typing import Annotated
from snac import SNAC
import subprocess
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, AutoModelForTextToSpectrogram
from parler_tts import ParlerTTSForConditionalGeneration



app = FastAPI()

# Load Whisper offline
local_model_path1 = "./local_whisper"




translator_path = "./local_translator"
tokenizer = AutoTokenizer.from_pretrained(translator_path, local_files_only= True)
model_translator = AutoModelForSeq2SeqLM.from_pretrained(translator_path, local_files_only= True)

local_model_path_tts = "./facebook-mms-tts-hin"




origins = [
    "http://localhost.tiangolo.com",
    "https://localhost.tiangolo.com",
    "http://localhost",
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def decode_webm_bytes(data: bytes):
    """
    Decode webm/ogg/mp4 audio to waveform tensor using ffmpeg in memory.
    Output: 16kHz, mono, PCM16 WAV loaded into torchaudio.
    """
    process = subprocess.Popen(
        ["ffmpeg", "-i", "pipe:0", "-f", "wav", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    wav_bytes, _ = process.communicate(input=data)
    return wav_bytes



@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)  ,model_id: str = Form(...),  ):

    start = time.time()
    model_path = ""
    print(model_id)
    if model_id == "wt":
        model_path="./local_whisper"
    elif model_id == "fb-small":
        model_path="./facebook-s2t-small-librispeech-asr"
    elif model_id == "ws":
        model_path="./whisper-small"
    else:
        model_path="./whisper-base"

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    data = await file.read()
    wav_bytes = decode_webm_bytes(data)
    # audio_bytes = await file.read()
    # f = io.BytesIO(audio_bytes)

    # Load audio (torchaudio handles mp3, wav, flac, etc.)
    waveform, sr = torchaudio.load(io.BytesIO(wav_bytes))  # [channels, num_samples]

    # Convert stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # [1, num_samples]

    else:
        waveform = waveform.unsqueeze(0)  # force batch [1, num_samples]

    # Resample if not 16k
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        sr = 16000

    # Convert to 1D numpy array for processor
    waveform_np = waveform.squeeze(0).numpy()  # shape: [num_samples]

    # Whisper processor
    input_features = processor(
        waveform_np, sampling_rate=sr, return_tensors="pt"
    ).input_features.to(device)

    predicted_ids = model.generate(input_features)
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    end = time.time()
    elapsed_time = end-start
    translation = translate_to_hindi(transcription)
    # text_to_speech(translation, "output.wav")
    

    return {
        "transcription": transcription, 
        "translation": translation,
        "time_taken":elapsed_time
        }


class TTSRequest(BaseModel):
    hindi: str
    model_id:str

@app.post("/tts")
async def tts(req: TTSRequest):
    start = time.time()
    model_path = ""
    if req.model_id =="fb":
        model_path = "./facebook-mms-tts-hin"
        tts_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only = True)
        tts_model = AutoModelForTextToWaveform.from_pretrained(model_path, local_files_only = True)

        inputs = tts_tokenizer(req.hindi, return_tensors="pt")

        # Generate speech
        with torch.no_grad():
            speech = tts_model(**inputs).waveform
        
        audio = speech.cpu().numpy().squeeze()

        # Save to wav file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, audio, tts_model.config.sampling_rate, subtype="PCM_16")
            temp_path = tmp.name
        end = time.time()
        elapsed = end-start
        print(elapsed)
        return FileResponse(
            temp_path,
            media_type="audio/wav",
            filename="tts.wav",
            background=lambda: os.remove(temp_path) 
        )

    elif req.model_id == "ai4b":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_path = "./indic-parler-tts"
        model = ParlerTTSForConditionalGeneration.from_pretrained(
            model_path ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

        description = "A clear, female speaker with neutral tone."
        desc_ids = description_tokenizer(description, return_tensors="pt").to(device)
        prompt_ids = tokenizer(req.hindi, return_tensors="pt").to(device)

        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        with torch.no_grad():
            speech = model.generate(input_ids=desc_ids.input_ids, attention_mask=desc_ids.attention_mask, prompt_input_ids=prompt_ids.input_ids, prompt_attention_mask=prompt_ids.attention_mask)
        
        audio = speech.cpu().numpy().squeeze()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, audio, model.config.sampling_rate, subtype="PCM_16")
            temp_path = tmp.name
        end = time.time()
        elapsed = end-start
        print(elapsed)
        return FileResponse(
            temp_path,
            media_type="audio/wav",
            filename="tts.wav",
            background=lambda: os.remove(temp_path) 
        )
    
    elif req.model_id == "indri":
        model_path = "./indri"
        device = 0 if torch.cuda.is_available() else -1  # -1 = CPU

        # Load local model as pipeline
        tts = pipeline(
            'indri-tts',
            model=model_path,
            device=device,
            trust_remote_code=True
        )

        # Hindi text

        # Run inference
        output = tts([req.hindi], speaker = '[spkr_63]')

        end = time.time()
        elapsed = end-start
        print(elapsed)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            torchaudio.save(tmp.name, output[0]['audio'][0], sample_rate=24000,)
            temp_path = tmp.name
        
        return FileResponse(
            temp_path,
            media_type="audio/wav",
            filename="tts.wav",
            background=lambda: os.remove(temp_path) 
        )
    elif req.model_id == "veena":
        model_path="./veena"
        quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        )

    # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().cuda()

        START_OF_SPEECH_TOKEN = 128257
        END_OF_SPEECH_TOKEN = 128258
        START_OF_HUMAN_TOKEN = 128259
        END_OF_HUMAN_TOKEN = 128260
        START_OF_AI_TOKEN = 128261
        END_OF_AI_TOKEN = 128262
        AUDIO_CODE_BASE_OFFSET = 128266
        speakers = ["kavya", "agastya", "maitri", "vinaya"]

        def generate_speech(text, speaker="kavya", temperature=0.4, top_p=0.9):
            """Generate speech from text using specified speaker voice"""

            # Prepare input with speaker token
            prompt = f"<spk_{speaker}> {text}"
            prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

            # Construct full sequence: [HUMAN] <spk_speaker> text [/HUMAN] [AI] [SPEECH]
            input_tokens = [
                START_OF_HUMAN_TOKEN,
                *prompt_tokens,
                END_OF_HUMAN_TOKEN,
                START_OF_AI_TOKEN,
                START_OF_SPEECH_TOKEN
            ]

            input_ids = torch.tensor([input_tokens], device=model.device)

            # Calculate max tokens based on text length
            max_tokens = min(int(len(text) * 1.3) * 7 + 21, 700)

            # Generate audio tokens
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=1.05,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]
                )

            # Extract SNAC tokens
            generated_ids = output[0][len(input_tokens):].tolist()
            snac_tokens = [
                token_id for token_id in generated_ids
                if AUDIO_CODE_BASE_OFFSET <= token_id < (AUDIO_CODE_BASE_OFFSET + 7 * 4096)
            ]

            if not snac_tokens:
                raise ValueError("No audio tokens generated")

            # Decode audio
            audio = decode_snac_tokens(snac_tokens, snac_model)
            return audio

        def decode_snac_tokens(snac_tokens, snac_model):
            """De-interleave and decode SNAC tokens to audio"""
            if not snac_tokens or len(snac_tokens) % 7 != 0:
                return None

            # De-interleave tokens into 3 hierarchical levels
            codes_lvl = [[] for _ in range(3)]
            llm_codebook_offsets = [AUDIO_CODE_BASE_OFFSET + i * 4096 for i in range(7)]

            for i in range(0, len(snac_tokens), 7):
                # Level 0: Coarse (1 token)
                codes_lvl[0].append(snac_tokens[i] - llm_codebook_offsets[0])
                # Level 1: Medium (2 tokens)
                codes_lvl[1].append(snac_tokens[i+1] - llm_codebook_offsets[1])
                codes_lvl[1].append(snac_tokens[i+4] - llm_codebook_offsets[4])
                # Level 2: Fine (4 tokens)
                codes_lvl[2].append(snac_tokens[i+2] - llm_codebook_offsets[2])
                codes_lvl[2].append(snac_tokens[i+3] - llm_codebook_offsets[3])
                codes_lvl[2].append(snac_tokens[i+5] - llm_codebook_offsets[5])
                codes_lvl[2].append(snac_tokens[i+6] - llm_codebook_offsets[6])

            # Convert to tensors for SNAC decoder
            hierarchical_codes = []
            for lvl_codes in codes_lvl:
                tensor = torch.tensor(lvl_codes, dtype=torch.int32, device=snac_model.device).unsqueeze(0)
                if torch.any((tensor < 0) | (tensor > 4095)):
                    raise ValueError("Invalid SNAC token values")
                hierarchical_codes.append(tensor)

            # Decode with SNAC
            with torch.no_grad():
                audio_hat = snac_model.decode(hierarchical_codes)

            return audio_hat.squeeze().clamp(-1, 1).cpu().numpy()

    # --- Example Usage ---

    # Hindi
        audio = generate_speech(req.hindi, speaker="kavya")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, audio, 24000, subtype="PCM_16")
            temp_path = tmp.name
        end = time.time()
        elapsed = end-start
        print(elapsed)
        return FileResponse(
            temp_path,
            media_type="audio/wav",
            filename="tts.wav",
            background=lambda: os.remove(temp_path) 
        )

        

        
        
        




    
    




    
    

def text_to_speech(text: str, output_file="output.wav"):
    # Tokenize input text
    inputs = tts_tokenizer(text, return_tensors="pt")

    # Generate speech
    with torch.no_grad():
        speech = tts_model(**inputs).waveform
    
    audio = speech.cpu().numpy().squeeze()

    # Save to wav file
    sf.write(output_file, audio, tts_model.config.sampling_rate, subtype="PCM_16")
    # return send_file(output_path, mimetype="audio/wav", as_attachment=True)
    print(f"✅ Audio saved to {output_file}")

def translate_to_hindi(sentence: str) -> str:
    # Tokenize the input sentence
    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
    
    # Generate translation
    translated_tokens = model_translator.generate(**inputs, max_length=128)
    
    # Decode back to text
    translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    return translated_text