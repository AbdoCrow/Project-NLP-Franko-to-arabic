"""Smoke tests. Run:  python test_transformer.py   (or: pytest -q test_transformer.py)
No dataset needed; uses 20 hard-coded toy pairs."""
import tempfile

import pandas as pd
import torch

from evaluate import cer, edit_distance, exact_match, wer
from tokenization import Tokenizer
from train import get_parser, run
from models.transformer import TransformerSeq2Seq

PAIRS = [("ezayak", "إزيك"), ("ana kwayes", "أنا كويس"), ("shukran", "شكرا"), ("mashi", "ماشي"),
         ("7abibi", "حبيبي"), ("ya3ni", "يعني"), ("3ayez a2ool", "عايز أقول"),
         ("kol sana wenta tayeb", "كل سنة وإنت طيب"), ("sabah el kheir", "صباح الخير"),
         ("masr", "مصر"), ("el 2ahwa", "القهوة"), ("ana gai", "أنا جاي"),
         ("feen el kitab", "فين الكتاب"), ("ana ta3ban", "أنا تعبان"), ("inta fein", "إنت فين"),
         ("bokra", "بكرة"), ("dlw2ty", "دلوقتي"), ("yalla bina", "يلا بينا"),
         ("mesh 3aref", "مش عارف"), ("tamam", "تمام")]


def tiny_model():
    return TransformerSeq2Seq(20, 20, d_model=32, nhead=4, num_encoder_layers=2,
                              num_decoder_layers=2, dim_ff=64, dropout=0.0)


def test_metrics():
    assert edit_distance("kitten", "sitting") == 3
    assert cer(["abcd"], ["abxd"]) == 0.25
    assert wer(["a b c"], ["a x c"]) == 1 / 3
    assert exact_match(["a", "b"], ["a", "c"]) == 0.5


def test_tokenizer_roundtrip():
    for level, text in (("char", "ana 3ayez"), ("word", "ana 3ayez")):
        t = Tokenizer(level).fit([text])
        assert t.decode(t.encode(text, sos=True, eos=True)) == text
    assert Tokenizer("char").fit(["a"]).encode("z") == [Tokenizer.unk_id]


def test_shapes_and_causality():
    torch.manual_seed(0)
    m = tiny_model().eval()
    src = torch.randint(4, 20, (3, 7))
    tgt = torch.randint(4, 20, (3, 5))
    assert m(src, tgt).shape == (3, 5, 20)
    tgt2 = tgt.clone()
    tgt2[:, 3:] = torch.randint(4, 20, (3, 2))          # change only the "future"
    a, b = m(src, tgt), m(src, tgt2)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5), "decoder sees future tokens!"


def test_padding_invariance():
    torch.manual_seed(0)
    m = tiny_model().eval()
    src = torch.randint(4, 20, (1, 6))
    tgt = torch.randint(4, 20, (1, 4))
    padded_src = torch.cat([src, torch.zeros(1, 5, dtype=torch.long)], 1)
    padded_tgt = torch.cat([tgt, torch.zeros(1, 3, dtype=torch.long)], 1)
    assert torch.allclose(m(src, tgt), m(padded_src, padded_tgt)[:, :4], atol=1e-4), "padding leaks"


def test_overfit_toy():
    df = pd.DataFrame({"ID": range(len(PAIRS)), "Franco": [p[0] for p in PAIRS],
                       "Egyptian": [p[1] for p in PAIRS]})
    with tempfile.TemporaryDirectory() as d:
        args = get_parser().parse_args([
            "--epochs", "250", "--batch_size", "20", "--d_model", "128", "--layers", "2",
            "--dim_ff", "256", "--dropout", "0", "--label_smoothing", "0", "--lr", "1e-3",
            "--warmup", "30", "--eval_every", "25", "--patience", "0", "--run_name", "toy",
            "--save_dir", d, "--exp_dir", d])
        best = run(args, df, df)
    assert best["cer"] < 0.05, f"could not overfit toy data (CER={best['cer']:.3f}); check masks/shift"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)