"""Load a recurrent checkpoint and predict using Franco input only."""

import torch
from tokenizers import Tokenizer

from src.models.rnn import Seq2Seq
from src.preprocessing import normalize_text
from src.tokenization import EOS


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = Seq2Seq(**saved["config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, Tokenizer.from_str(saved["tokenizer"]), saved


def predict_text(text, model, tokenizer, max_steps=4096):
    text = normalize_text(text)
    if not text:
        raise ValueError("Enter a Franco sentence")
    device = next(model.parameters()).device
    ids = tokenizer.encode(text).ids + [EOS]
    source = torch.tensor([ids], dtype=torch.long, device=device)
    generated, capped = model.generate(source, torch.tensor([len(ids)]), max_steps)
    return {"text": tokenizer.decode(generated[0].cpu().tolist()),
            "hit_decode_limit": bool(capped[0].item())}

# TODO (team): batch submission format and the separate demo interface.
