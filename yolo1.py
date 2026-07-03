import torch

_original_load = torch.load

def patched_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)

torch.load = patched_load

import yolov5
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="keremberke/yolov5m-license-plate",
    filename="best.pt"
)

model = yolov5.load(model_path)

results = model(
    r"C:\Users\JARVIS\OneDrive\Desktop\download.jpg"
)

print(results.pandas().xyxy[0])

results.show()