"""Model registry so train.py / predict.py can rebuild either architecture from a checkpoint config."""


def model_from_config(config):
    """Build the RNN Seq2Seq or the Transformer from a saved `model.config` dict."""
    if config.get("model_type") == "transformer":
        from .transformer import TransformerSeq2Seq
        return TransformerSeq2Seq(**{k: v for k, v in config.items() if k != "model_type"})
    from .rnn import Seq2Seq
    return Seq2Seq(**config)
