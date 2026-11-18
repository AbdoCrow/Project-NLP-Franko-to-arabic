"""Model registry so train.py / predict.py can build either architecture by name."""


def build_model(model_type: str, **model_args):
    if model_type == "transformer":
        from .transformer import TransformerSeq2Seq
        return TransformerSeq2Seq(**model_args)
    if model_type == "rnn":
        from .rnn import RNNSeq2Seq
        return RNNSeq2Seq(**model_args)
    raise ValueError(f"unknown model_type {model_type!r}")