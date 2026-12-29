"""ESM-C 600M adapters. Keep the head and cached-feature workflow independent of esm."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .model import WINDOW

MAX_LEN = 1022


def _legacy_model(module, location):
    """Support the original 2024 checkpoint with the SDK used for the benchmark."""
    from esm.pretrained import data_root, get_esmc_model_tokenizers, init_empty_weights

    path = location or data_root("esmc-600") / "data/weights/esmc_600m_2024_12_v0.pth"
    if not path.is_file():
        raise ValueError("The older esm SDK expects the ESM-C 600M .pth file.")
    with init_empty_weights():
        model = module.ESMC(1152, 18, 36, get_esmc_model_tokenizers(), use_flash_attn=False)
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    model.load_state_dict(state, strict=True, assign=True)
    return model


class Encoder:
    def __init__(self, device: torch.device, location: Path | None = None):
        try:
            from esm.models import esmc
        except ImportError as exc:
            raise RuntimeError(
                "Cannot import the ESM encoder. Install the embed extra in this environment "
                "or supply --embeddings. Underlying import error: " + str(exc)
            ) from exc
        self.device = device
        self.modern = hasattr(esmc, "EsmcModel")
        if location and not location.exists():
            raise FileNotFoundError(f"No local ESM-C checkpoint at {location}")
        if self.modern:
            if location and not location.is_dir():
                raise ValueError("This esm version expects a local ESM-C 600M model directory.")
            self.tokenizer = esmc.EsmcTokenizer()
            model = esmc.EsmcModel.from_pretrained(
                str(location or "biohub/ESMC-600M"), device="cpu", dtype=torch.float32,
                local_files_only=location is not None, attn_implementation="sdpa",
            )
        else:
            model = _legacy_model(esmc, location)
        self.model = model.eval().to(device, dtype=torch.float32)
        self.use_bf16 = False
        if device.type == "cuda":
            with torch.cuda.device(device):
                # Match the original SDK on supported GPUs. Older cards use float32.
                try:
                    self.use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
                except TypeError:
                    self.use_bf16 = torch.cuda.is_bf16_supported()

    @torch.inference_mode()
    def __call__(self, sequences):
        clipped = [s[:MAX_LEN] for s in sequences]
        precision = torch.autocast("cuda", dtype=torch.bfloat16) if self.use_bf16 else nullcontext()
        with precision:
            if self.modern:
                batch = self.tokenizer(clipped, return_tensors="pt", padding=True)
                tokens = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                features = self.model(input_ids=tokens, attention_mask=mask,
                                      return_dict=True).last_hidden_state
            else:
                tokens = self.model._tokenize(clipped)
                features = self.model(sequence_tokens=tokens).embeddings
        # Remove BOS, EOS and padding. Match the float16 storage of the training features.
        rows = features[:, 1:WINDOW + 1].float().cpu().numpy().astype(np.float16)
        return [row[:len(seq)] for row, seq in zip(rows, clipped, strict=True)]
