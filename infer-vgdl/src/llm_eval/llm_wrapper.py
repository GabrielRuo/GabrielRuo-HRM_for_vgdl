"""
Clean LLM wrapper for the llm_eval scaffolding.

Provides a focused, minimal interface for LLM generation with vLLM.
Includes W&B Weave tracing for LLM call logging.
"""

import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import weave


class LLMWrapper:
    """Minimal vLLM wrapper for game scaffolding.

    Features:
    - Dynamic context length detection from model config
    - Memory reporting on load
    - Context usage logging per generation
    """

    def __init__(
        self,
        model_path: str,
        max_model_len: int,
        n_gpus: int | None = None,
    ):
        """
        Initialize LLM wrapper.

        Args:
            model_path: Path to the model
            max_model_len: Max context length in tokens
            n_gpus: Number of GPUs for tensor parallelism (auto-detect if None)
        """
        from vllm import LLM, SamplingParams
        import torch

        self.model_path = model_path
        self.max_model_len = max_model_len

        # Auto-detect number of GPUs if not specified
        if n_gpus is None:
            n_gpus = torch.cuda.device_count()
            if n_gpus == 0:
                raise RuntimeError("No CUDA GPUs available")
        self.n_gpus = n_gpus

        print(f"\n=== Loading LLM ===")
        print(f"Model: {model_path}")
        print(f"GPUs: {n_gpus}")
        print(f"Max context length: {self.max_model_len:,} tokens")

        # Load model first
        self.model = LLM(
            model=model_path,
            tensor_parallel_size=n_gpus,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.95,
            max_num_seqs=1,
            trust_remote_code=True,
        )

        # Get tokenizer from vLLM (handles new tokenizer formats)
        self.tokenizer = self.model.get_tokenizer()

        # Sampling parameters - allow model to use remaining context for generation
        # vLLM automatically clips to (max_model_len - input_tokens)
        self.sampling_params = SamplingParams(
            max_tokens=self.max_model_len,
            temperature=0.5,
            top_k=50,
            top_p=0.95,
        )

        # Print memory report
        self._print_memory_report(torch)

    def _print_memory_report(self, torch) -> None:
        """Print GPU memory usage after model load."""
        print("\n=== Memory Report ===")
        device_count = torch.cuda.device_count()

        total_allocated = 0.0
        total_memory = 0.0

        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            allocated = torch.cuda.memory_allocated(i) / (1024 ** 3)
            total = props.total_memory / (1024 ** 3)
            total_allocated += allocated
            total_memory += total

        available = total_memory - total_allocated
        print(f"Model weights: {total_allocated:.2f} GB")
        print(f"Available for KV cache: {available:.2f} GB")
        print(f"Max context capacity: {self.max_model_len:,} tokens")
        print("=" * 30 + "\n")

    def generate(self, messages: list[dict]) -> tuple[str, dict]:
        """
        Generate response from chat messages.

        Args:
            messages: List of {'role': str, 'content': str} dicts

        Returns:
            Tuple of (generated_text, context_info) where context_info has:
            - input_tokens: number of input tokens
            - max_tokens: max context length
            - pct_capacity: percentage of context used
        """
        from vllm.inputs import TokensPrompt

        # Apply chat template with tokenize=True (required for Mistral tokenizers)
        prompt_token_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )

        # Count input tokens
        input_tokens = len(prompt_token_ids)
        pct_capacity = (input_tokens / self.max_model_len) * 100

        print(f"[LLM] Context: {input_tokens:,} / {self.max_model_len:,} tokens ({pct_capacity:.1f}%)")

        context_info = {
            'input_tokens': input_tokens,
            'max_tokens': self.max_model_len,
            'pct_capacity': pct_capacity,
        }

        # Generate using token IDs
        prompt = TokensPrompt(prompt_token_ids=prompt_token_ids)
        outputs = self.model.generate(prompt, self.sampling_params, use_tqdm=False)
        generated_text = outputs[0].outputs[0].text

        # Log to Weave for LLM tracing
        self._log_to_weave(messages, generated_text, context_info)

        return generated_text, context_info

    def _log_to_weave(
        self,
        messages: list[dict],
        generated_text: str,
        context_info: dict
    ) -> None:
        """Log LLM call to Weave for debugging and tracking.

        Args:
            messages: Input messages sent to LLM
            generated_text: Generated response text
            context_info: Token usage information
        """
        # Use weave.op decorator for tracing
        @weave.op(name="vllm_generate")
        def _traced_call(
            model: str,
            messages: list[dict],
            input_tokens: int,
            max_tokens: int,
            pct_capacity: float,
        ) -> dict:
            return {
                "response": generated_text,
                "input_tokens": input_tokens,
                "max_tokens": max_tokens,
                "pct_capacity": pct_capacity,
            }

        # Execute traced call (logs to weave)
        _traced_call(
            model=self.model_path,
            messages=messages,
            input_tokens=context_info['input_tokens'],
            max_tokens=context_info['max_tokens'],
            pct_capacity=context_info['pct_capacity'],
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))
