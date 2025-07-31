"""Base model handler for loading and managing language models in AZR."""

from typing import Dict, List, Optional, Union, Any
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
    BitsAndBytesConfig,
)
from accelerate import Accelerator
import logging

logger = logging.getLogger(__name__)


class BaseModel:
    """Base class for handling language models in AZR system."""

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        torch_dtype: Optional[torch.dtype] = None,
        trust_remote_code: bool = True,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the base model.

        Args:
            model_name: Name or path of the model to load
            device: Device to load model on (auto-detected if None)
            load_in_8bit: Whether to load model in 8-bit precision
            load_in_4bit: Whether to load model in 4-bit precision
            torch_dtype: PyTorch dtype for model weights
            trust_remote_code: Whether to trust remote code
            cache_dir: Directory to cache downloaded models
        """
        self.model_name = model_name
        self.device = device or self._get_device()
        self.load_in_8bit = load_in_8bit
        self.load_in_4bit = load_in_4bit
        self.torch_dtype = torch_dtype or torch.float16
        self.trust_remote_code = trust_remote_code
        self.cache_dir = cache_dir

        self.tokenizer = None
        self.model = None
        self.accelerator = None

        self._load_model()

    def _get_device(self) -> str:
        """Auto-detect the best available device."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Get quantization configuration if needed."""
        if self.load_in_4bit:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.load_in_8bit:
            return BitsAndBytesConfig(load_in_8bit=True)
        return None

    def _load_model(self):
        """Load the tokenizer and model."""
        logger.info(f"Loading model: {self.model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
            cache_dir=self.cache_dir,
        )

        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Get quantization config
        quantization_config = self._get_quantization_config()

        # Load model
        model_kwargs = {
            "trust_remote_code": self.trust_remote_code,
            "torch_dtype": self.torch_dtype,
            "cache_dir": self.cache_dir,
        }

        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
        else:
            model_kwargs["device_map"] = "auto" if self.device == "cuda" else None

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **model_kwargs
        )

        if not quantization_config and self.device != "cuda":
            self.model = self.model.to(self.device)

        logger.info(f"Model loaded successfully on {self.device}")
        logger.info(f"Model parameters: {self.count_parameters():,}")

    def count_parameters(self) -> int:
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        pad_token_id: Optional[int] = None,
        **kwargs,
    ) -> List[str]:
        """
        Generate text from a prompt.

        Args:
            prompt: Input prompt string
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            num_return_sequences: Number of sequences to return
            pad_token_id: Pad token ID
            **kwargs: Additional generation parameters

        Returns:
            List of generated text strings
        """
        # Tokenize input
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True
        ).to(self.device)

        # Set up generation config
        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            num_return_sequences=num_return_sequences,
            pad_token_id=pad_token_id or self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **kwargs,
        )

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, generation_config=generation_config
            )

        # Decode outputs
        generated_texts = []
        for output in outputs:
            # Remove input tokens from output
            generated_tokens = output[inputs["input_ids"].shape[1] :]
            generated_text = self.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
            generated_texts.append(generated_text.strip())

        return generated_texts

    def batch_generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        batch_size: int = 4,
        **kwargs,
    ) -> List[str]:
        """
        Generate text for a batch of prompts.

        Args:
            prompts: List of input prompts
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            batch_size: Batch size for processing
            **kwargs: Additional generation parameters

        Returns:
            List of generated text strings
        """
        all_outputs = []

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,  # Reasonable max length
            ).to(self.device)

            # Set up generation config
            generation_config = GenerationConfig(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **kwargs,
            )

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, generation_config=generation_config
                )

            # Decode outputs
            for j, output in enumerate(outputs):
                # Remove input tokens from output
                input_length = inputs["input_ids"][j].shape[0]
                generated_tokens = output[input_length:]
                generated_text = self.tokenizer.decode(
                    generated_tokens, skip_special_tokens=True
                )
                all_outputs.append(generated_text.strip())

        return all_outputs

    def get_embeddings(self, texts: List[str]) -> torch.Tensor:
        """
        Get embeddings for a list of texts.

        Args:
            texts: List of input texts

        Returns:
            Tensor of embeddings with shape (batch_size, hidden_size)
        """
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            # Use last hidden state, mean pooled
            embeddings = outputs.hidden_states[-1].mean(dim=1)

        return embeddings

    def prepare_for_training(self, accelerator: Optional[Accelerator] = None):
        """
        Prepare model for training with optional Accelerator.

        Args:
            accelerator: Hugging Face Accelerator instance
        """
        self.model.train()

        if accelerator:
            self.accelerator = accelerator
            self.model = accelerator.prepare(self.model)
            logger.info("Model prepared with Accelerator for distributed training")

    def save_model(self, save_path: str):
        """
        Save the model and tokenizer.

        Args:
            save_path: Path to save the model
        """
        if self.accelerator:
            # Use accelerator's save method for distributed training
            self.accelerator.save_model(self.model, save_path)
        else:
            self.model.save_pretrained(save_path)

        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint
        """
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        logger.info(f"Model loaded from checkpoint: {checkpoint_path}")

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "dtype": str(self.torch_dtype),
            "parameters": self.count_parameters(),
            "vocab_size": self.tokenizer.vocab_size,
            "max_position_embeddings": getattr(
                self.model.config, "max_position_embeddings", "Unknown"
            ),
            "hidden_size": getattr(self.model.config, "hidden_size", "Unknown"),
            "num_attention_heads": getattr(
                self.model.config, "num_attention_heads", "Unknown"
            ),
            "num_hidden_layers": getattr(
                self.model.config, "num_hidden_layers", "Unknown"
            ),
        }