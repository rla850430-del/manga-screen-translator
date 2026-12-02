from transformers import PretrainedConfig


class HayaiConfig(PretrainedConfig):
    model_type = "hayai"

    def __init__(
        self,
        vocab_size: int = 16004,
        d_model: int = 512,
        d_vision: int = 768,
        d_ffn: int = 2048,
        n_layers: int = 12,
        n_vision_layers: int = 12,
        downscale_factor: int = 2,
        num_ids_classes: int = 226,
        text_rope_offset: float = 64.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_vision = d_vision
        self.d_ffn = d_ffn
        self.n_layers = n_layers
        self.n_vision_layers = n_vision_layers
        self.downscale_factor = downscale_factor
        self.num_ids_classes = num_ids_classes
        self.text_rope_offset = text_rope_offset
