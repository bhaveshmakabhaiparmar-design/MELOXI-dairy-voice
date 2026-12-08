import tempfile
import gradio as gr
from omnivoice import OmniVoice
import torch
import torchaudio

device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=device,
    dtype=dtype,
    load_asr=True,
)


def generate_speech(text, ref_audio, instruct):
  if not text or not text.strip():
    return None

  if ref_audio:
    audio = model.generate(text=text.strip(), ref_audio=ref_audio)
  elif instruct and instruct.strip():
    audio = model.generate(text=text.strip(), instruct=instruct.strip())
  else:
    audio = model.generate(text=text.strip())

  audio_tensor = (
      audio[0] if isinstance(audio[0], torch.Tensor) else torch.tensor(audio[0])
  )
  if audio_tensor.dim() == 1:
    audio_tensor = audio_tensor.unsqueeze(0)

  tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
  torchaudio.save(tmp.name, audio_tensor.cpu(), 24000)
  return tmp.name


demo = gr.Interface(
    fn=generate_speech,
    inputs=[
        gr.Textbox(
            label="લખાણ (Text)",
            placeholder="અહીં ગુજરાતી લખાણ લખો...",
            lines=4,
        ),
        gr.Audio(label="રેફરન્સ ઓડિયો", type="filepath"),
        gr.Textbox(label="અવાજની સ્ટાઇલ", placeholder="દા.ત. male"),
    ],
    outputs=gr.Audio(label="તૈયાર થયેલો અવાજ", type="filepath"),
    title="MELOXI Dairy AI - Voice Generator",
)

if __name__ == "__main__":
  demo.launch()
