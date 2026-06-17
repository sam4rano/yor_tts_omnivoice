import os
import soundfile as sf
from omnivoice import OmniVoice

def main():
    print("Loading pre-trained base model k2-fsa/OmniVoice from Hugging Face...")
    # This will download and load the model weights
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice")
    print("Model loaded successfully!")

    # Reference audio and text from our Yoruba dataset
    ref_audio = "data/audio_24k/yof_09697_00825605999.wav"
    ref_text = "Ọ̀rúnmìlà nìkan ló gbọ́ ohùn ẹnu Olódùmarè yékéyéke."

    # Test sentence 1 (Yoruba)
    text_yo = "Ẹ kú àárọ̀."
    print(f"\n1. Generating Yoruba speech: \"{text_yo}\"")
    try:
        audio_yo = model.generate(text=text_yo, ref_audio=ref_audio, ref_text=ref_text)
        out_yo = "test_unfinetuned_yo.wav"
        sf.write(out_yo, audio_yo[0], 24000)
        print(f"✅ Saved Yoruba output to {out_yo}")
    except Exception as e:
        print(f"❌ Failed to generate Yoruba: {e}")

    # Test sentence 2 (English, which the base model natively supports well)
    text_en = "Hello, welcome to our speech synthesis testing."
    print(f"\n2. Generating English speech: \"{text_en}\"")
    try:
        audio_en = model.generate(text=text_en, ref_audio=ref_audio, ref_text=ref_text)
        out_en = "test_unfinetuned_en.wav"
        sf.write(out_en, audio_en[0], 24000)
        print(f"✅ Saved English output to {out_en}")
    except Exception as e:
        print(f"❌ Failed to generate English: {e}")

if __name__ == '__main__':
    main()
