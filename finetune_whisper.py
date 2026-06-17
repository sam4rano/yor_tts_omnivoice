import torch
from transformers import pipeline
# Load ASR pipeline using the model
pipe = pipeline(
    "automatic-speech-recognition", 
    model="ccibeekeoc42/whisper-small-yoruba-07-17",
    device="cuda" if torch.cuda.is_available() else "cpu",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
# Test on local wav file
audio_file = "test_unfinetuned_yo.wav"
result = pipe(audio_file)
print("\n--- ASR Diacritized output ---")
print(result["text"])