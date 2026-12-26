import os
import sys
import yaml
import json
import math
import time
import torch
import random
import transformers
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from dataset import DATASET_MAP
from model_loader import CausalLM
from huggingface_hub import login
from preprocess import DataConfig
from train import create_cot_tokens
from peft import PeftModel, PeftConfig
from torch.utils.data import DataLoader
from generator import format_trajectory
from dataclasses import dataclass, field, asdict
from peft_model import PeftModelForCausalLMWrapper
from typing import Optional, Dict, List, Tuple, Any
from config import (
    DEFAULT_EVAL_OUTPUT_DIR, DEFAULT_CHECKPOINT_DIR, MD_PATH, MD_SRC, RESERVED_MODELS, SHOW_EVAL, SHOW_PROMPT, SHOW_TRAJECTORY_ON_FAIL,
    load_config, load_datasets_config, update_dataclass_from_config, setup_directories, dataset_names, logger
)

@dataclass
class ModelArguments:
    model: Optional[str] = field(
        default=None,
        metadata={"help": "Path to trained model checkpoint. Required for evaluation."}
    )
    cache_dir: Optional[str] = field(default=None)
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the output directory."}
    )
    max_length: Optional[int] = field(default=1000)
    save_result: Optional[bool] = field(default=True)
    load_in_8bit: Optional[bool] = field(default=False)
    load_in_4bit: Optional[bool] = field(default=False)
    dtype: Optional[str] = field(
        default=None,
        metadata={"help": "Model dtype: 'auto' (bf16 on CUDA, fp32 otherwise), 'float32', 'bfloat16', 'float16'"}
    )
    use_calculator: Optional[bool] = field(default=False)
    decoding_scheme: Optional[str] = field(default="default")
    generation_config: Optional[str] = field(
        default=None,
        metadata={"help": "Path to generation config file or JSON string"}
    )
    temperature: Optional[float] = field(default=None)
    top_p: Optional[float] = field(default=None)
    top_k: Optional[int] = field(default=None)
    num_beams: Optional[int] = field(default=None)
    do_sample: Optional[bool] = field(default=None)
    parameter_efficient_mode: Optional[str] = field(
        default='none',
        metadata={"choices": ["none", "lora", "lora-cog-frozen", "lora-cog-tuned", "lora-cog-plan", "cog-prompt-tuning"]}
    )
    hf_hub_token: Optional[str] = field(
        default=None,
        metadata={"help": "Hugging Face token required for llama family models."}
    )
    interactive: Optional[bool] = field(
        default=False,
        metadata={"help": "Use interactive environment evaluation for multi‑turn datasets (e.g., ALFWorld)."}
    )
    enable_cpu_offload: Optional[bool] = field(default=False)
    backend: Optional[str] = field(
        default=None,
        metadata={"choices": ["huggingface", "vllm"], "help": "Inference backend for single-turn evaluation"}
    )
    min_accuracy: float = field(
        default=0.0,
        metadata={"help": "Process exit code is 1 when accuracy falls below this threshold"}
    )
    num_samples: int = field(
        default=1,
        metadata={"help": "Completions per prompt (pass@k; sampling is enabled automatically when > 1)"}
    )
    resume_from: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a previous results.json; already-scored inputs are skipped"}
    )
    reference_results: Optional[str] = field(
        default=None,
        metadata={"help": "Path to a previous results.json for a paired McNemar comparison"}
    )
    config: Optional[str] = field(
        default=None,
        metadata={"help": "Path to config file"}
    )
    ckpt_path: Optional[str] = field(
        default=None,
        metadata={"help": "MD checkpoint path override (reserved models); overrides md_cfg.ckpt_path"}
    )
    md_settings: Optional[str] = field(
        default=None,
        metadata={"help": "MD settings override (reserved models): module name (conf/X.py) or absolute .py path; sets MD_SETTINGS"}
    )
    repetition_penalty: Optional[float] = field(
        default=None,
        metadata={"help": "Repetition penalty for generation (forwarded to MD.generate; 1.0 = off)"}
    )

@dataclass
class DataArguments:
    dataset: str = field(
        default=None,
        metadata={
            "help": "Dataset name.",
            "choices": dataset_names
        }
    )
    seed: Optional[int] = field(default=42)
    batch_size: Optional[int] = field(default=None)
    num_test: Optional[int] = field(default=None)

class TokenizerFactory:
    @staticmethod
    def create(model_name: str, cache_dir: Optional[str]) -> transformers.PreTrainedTokenizer:
        model_name_lower = model_name.lower()
        if 'llama' in model_name_lower or 'alpaca' in model_name_lower:
            tokenizer_class = transformers.LlamaTokenizer
        else:
            tokenizer_class = transformers.AutoTokenizer
        
        if os.path.isdir(model_name):
            try:
                logger.info(f"Attempting to load tokenizer from local directory: {model_name}")
                tokenizer = tokenizer_class.from_pretrained(
                    model_name,
                    cache_dir=cache_dir,
                    trust_remote_code=True,
                    local_files_only=True
                )
                logger.info("Successfully loaded tokenizer from local directory")
                TokenizerFactory._post_process_tokenizer(tokenizer)
                return tokenizer
            except Exception as e:
                logger.warning(f"Failed to load tokenizer from local directory: {e}")
                logger.info("Attempting to load original model name from training config...")
                
                config_path = os.path.join(model_name, "training_config.yaml")
                if os.path.isfile(config_path):
                    with open(config_path, "r") as f:
                        training_config = yaml.safe_load(f)
                    original_model = training_config.get("common", {}).get("model")
                    if original_model:
                        logger.info(f"Found original model name: {original_model}")
                        tokenizer = tokenizer_class.from_pretrained(
                            original_model,
                            cache_dir=cache_dir,
                            trust_remote_code=True
                        )
                        TokenizerFactory._post_process_tokenizer(tokenizer)
                        return tokenizer
                    else:
                        logger.error("No model name found in training_config.yaml")
                else:
                    logger.error(f"training_config.yaml not found in {model_name}")
                
                raise ValueError(f"Could not load tokenizer from '{model_name}'")
        else:
            logger.info(f"Loading tokenizer from Hugging Face hub: {model_name}")
            tokenizer = tokenizer_class.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                trust_remote_code=True
            )
            TokenizerFactory._post_process_tokenizer(tokenizer)
            return tokenizer

    @staticmethod
    def _post_process_tokenizer(tokenizer: transformers.PreTrainedTokenizer):
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.debug(f"Set pad_token to eos_token: {tokenizer.pad_token}")
        tokenizer.padding_side = "left"
        logger.debug(f"Set padding_side to: {tokenizer.padding_side}")

class ModelPathResolver:
    @staticmethod
    def resolve(model_args: ModelArguments) -> Tuple[str, Optional[Path], Optional[Path], Optional[Path]]:
        model_path = Path(model_args.model)
        
        if model_path.exists() and model_path.is_dir():
            logger.info(f"Model path is a directory: {model_path}")
            
            base_model_name = None
            checkpoint_dir = model_path
            
            base_info_path = model_path / "base_model_info.json"
            if base_info_path.exists():
                try:
                    with open(base_info_path, "r") as f:
                        base_info = json.load(f)
                    base_model_name = base_info.get("base_model_name_or_path")
                    if base_model_name:
                        logger.info(f"Found base model in checkpoint: {base_model_name}")
                        return base_model_name, None, None, checkpoint_dir
                except Exception as e:
                    logger.warning(f"Failed to read base_model_info.json: {e}")
            
            adapter_config_path = model_path / "adapter_config.json"
            if adapter_config_path.exists():
                try:
                    config = PeftConfig.from_pretrained(str(model_path))
                    base_model_name = config.base_model_name_or_path
                    logger.info(f"Base model from adapter config: {base_model_name}")
                    return base_model_name, None, None, checkpoint_dir
                except Exception as e:
                    logger.warning(f"Could not get base model from adapter config: {e}")
            
            training_args_path = model_path / "training_args.json"
            if training_args_path.exists():
                try:
                    with open(training_args_path, "r") as f:
                        training_args = json.load(f)
                    
                    if 'model_name_or_path' in training_args:
                        base_model_name = training_args['model_name_or_path']
                    elif 'model' in training_args:
                        base_model_name = training_args['model']
                    
                    if base_model_name:
                        logger.info(f"Base model from training args: {base_model_name}")
                        return base_model_name, None, None, checkpoint_dir
                except Exception as e:
                    logger.warning(f"Failed to read training_args.json: {e}")
            
            return str(model_path), None, None, None
        
        logger.info(f"Model path appears to be a model identifier: {model_path}")
        
        checkpoint_dir = Path(DEFAULT_CHECKPOINT_DIR)
        if checkpoint_dir.exists():
            input_embedding_file = checkpoint_dir / "input_embeddings.pt"
            output_embedding_file = checkpoint_dir / "output_embeddings.pt"
            
            if input_embedding_file.exists() and output_embedding_file.exists():
                logger.info(f"Found custom embedding files in {checkpoint_dir}")
                return str(model_path), input_embedding_file, output_embedding_file, checkpoint_dir
        
        return str(model_path), None, None, None

class ModelLoader:
    @staticmethod
    def load(
        model_args: ModelArguments,
        model_name: str,
        input_embedding_file: Optional[Path] = None,
        output_embedding_file: Optional[Path] = None,
        num_new_tokens: Optional[int] = None,
        checkpoint_dir: Optional[Path] = None,
        orig_vocab_size: Optional[int] = None
    ) -> torch.nn.Module:
        logger.info(f"Loading model from: {model_name}")
        
        if model_name in RESERVED_MODELS:
            logger.info(f"Loading reserved model: {model_name}")
            if model_name == MD_PATH:
                if not MD_SRC.exists():
                    logger.error(f"Failed to find {MD_SRC}")
                sys.path.append(str(MD_SRC))
                if getattr(model_args, 'md_settings', None):
                    os.environ['MD_SETTINGS'] = model_args.md_settings
                    logger.info(f"MD settings override: {model_args.md_settings}")
                from md import MD
                from utils import md_cfg
                ckpt = getattr(model_args, 'ckpt_path', None) or md_cfg.ckpt_path
                logger.info(f"Loading MD checkpoint: {ckpt}")
                model = MD.from_pretrained(ckpt_path=ckpt)
                return model
            else:
                raise ValueError(f"Unknown reserved model: {model_name}")
        
        model_type = ModelLoader._detect_model_type(
            model_args, model_name, checkpoint_dir,
            input_embedding_file, output_embedding_file
        )
        
        logger.info(f"Detected model type: {model_type}")
        
        if model_type == "rl_peft":
            return ModelLoader._load_rl_peft_model(
                model_args=model_args,
                base_model_name=model_name,
                checkpoint_dir=checkpoint_dir,
                merge_lora=getattr(model_args, 'merge_lora', False)
            )
        elif model_type == "custom_peft":
            return ModelLoader._load_custom_peft_model(
                model_args=model_args,
                base_model_name=model_name,
                checkpoint_dir=checkpoint_dir,
                input_embedding_file=input_embedding_file,
                output_embedding_file=output_embedding_file,
                num_new_tokens=num_new_tokens,
                orig_vocab_size=orig_vocab_size
            )
        elif model_type == "base_model_with_lora":
            return ModelLoader._load_base_model_with_lora(
                model_args=model_args,
                model_name=model_name,
                checkpoint_dir=checkpoint_dir,
                num_new_tokens=num_new_tokens
            )
        elif model_type == "standalone_model":
            return ModelLoader._load_standalone_model(
                model_args=model_args,
                model_name=model_name
            )
        else:
            logger.error(f"Unknown model type: {model_type}")
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def _detect_model_type(
        model_args: ModelArguments,
        model_name: str,
        checkpoint_dir: Optional[Path],
        input_embedding_file: Optional[Path],
        output_embedding_file: Optional[Path]
    ) -> str:
        if checkpoint_dir and checkpoint_dir.exists():
            has_training_args = (checkpoint_dir / "training_args.json").exists()
            has_adapter_config = (checkpoint_dir / "adapter_config.json").exists()
            has_adapter_model = (
                (checkpoint_dir / "adapter_model.safetensors").exists() or
                (checkpoint_dir / "adapter_model.bin").exists()
            )
            
            has_custom_embeddings = (
                (checkpoint_dir / "input_embeddings.pt").exists() and
                (checkpoint_dir / "output_embeddings.pt").exists()
            )
            
            if has_training_args and has_adapter_config and has_adapter_model:
                return "rl_peft"
            elif has_adapter_config and has_custom_embeddings:
                return "custom_peft"
            elif has_adapter_config and has_adapter_model:
                logger.info("Detected standard PEFT model (not RL-trained)")
                return "base_model_with_lora"
        
        if input_embedding_file and output_embedding_file:
            if input_embedding_file.exists() and output_embedding_file.exists():
                return "custom_peft"
        
        if os.path.isdir(model_name) and model_args.parameter_efficient_mode and 'lora' in model_args.parameter_efficient_mode:
            return "base_model_with_lora"
        
        return "standalone_model"
    
    @staticmethod
    def _load_rl_peft_model(
        model_args: ModelArguments,
        base_model_name: str,
        checkpoint_dir: Path,
        merge_lora: bool = False
    ) -> torch.nn.Module:
        logger.info("Loading RL-trained PEFT model")
        logger.info(f"Base model: {base_model_name}")
        logger.info(f"Checkpoint: {checkpoint_dir}")
        logger.info(f"Merge LoRA: {merge_lora}")
        
        try:
            base_model = ModelLoader._load_base_model_with_kwargs(
                model_name=base_model_name,
                model_args=model_args
            )
            
            model = PeftModel.from_pretrained(base_model, str(checkpoint_dir))
            logger.info("Loaded PEFT adapters")
            
            if merge_lora:
                logger.info("Merging LoRA adapters into base model...")
                model = model.merge_and_unload()
                logger.info("LoRA adapters merged successfully")
            
            return model
        except Exception as e:
            logger.error(f"Failed to load RL-trained PEFT model: {e}")
            raise
    
    @staticmethod
    def _load_custom_peft_model(
        model_args: ModelArguments,
        base_model_name: str,
        checkpoint_dir: Optional[Path] = None,
        input_embedding_file: Optional[Path] = None,
        output_embedding_file: Optional[Path] = None,
        num_new_tokens: Optional[int] = None,
        orig_vocab_size: Optional[int] = None
    ) -> torch.nn.Module:
        logger.info("Loading custom PEFT model")
        
        try:
            load_kwargs = {
                "pretrained_model_name_or_path": base_model_name,
                "parameter_efficient_mode": model_args.parameter_efficient_mode,
                "cache_dir": model_args.cache_dir,
                "n_tokens": num_new_tokens or 0,
                "input_embedding_file": str(input_embedding_file) if input_embedding_file else None,
                "output_embedding_file": str(output_embedding_file) if output_embedding_file else None,
                "tokenizer_vocab_size": orig_vocab_size
            }
            
            device_map = "auto" if torch.cuda.is_available() else None
            load_kwargs["device_map"] = device_map
            
            if model_args.load_in_8bit:
                load_kwargs["load_in_8bit"] = True
                load_kwargs["torch_dtype"] = torch.float16
                logger.info("Loading base model in 8-bit precision")
            elif model_args.load_in_4bit:
                load_kwargs["load_in_4bit"] = True
                load_kwargs["torch_dtype"] = torch.float16
                logger.info("Loading base model in 4-bit precision")
            else:
                load_kwargs["torch_dtype"] = torch.float32
                logger.info("Loading base model with float32 precision")
            
            model = CausalLM.from_pretrained(**load_kwargs)
            logger.info("Base model loaded successfully")
            
            if checkpoint_dir and checkpoint_dir.exists():
                try:
                    model = PeftModelForCausalLMWrapper.from_pretrained(
                        model,
                        checkpoint_dir,
                        load_embeddings=False,
                        n_tokens=num_new_tokens or 0
                    )
                    logger.info("Loaded custom PEFT adapters")
                except Exception as e:
                    logger.warning(f"Failed to load custom PEFT adapters: {e}")
                    logger.info("Trying to load as standard PEFT model...")
                    
                    try:
                        model = PeftModel.from_pretrained(model, str(checkpoint_dir))
                        logger.info("Loaded as standard PEFT model (fallback)")
                    except Exception as e2:
                        logger.warning(f"Failed to load as standard PEFT: {e2}")
                        logger.info("Returning model without adapters")
            
            return model
        except Exception as e:
            logger.error(f"Failed to load custom PEFT model: {e}")
            raise
    
    @staticmethod
    def _load_base_model_with_lora(
        model_args: ModelArguments,
        model_name: str,
        checkpoint_dir: Path,
        num_new_tokens: Optional[int] = None
    ) -> torch.nn.Module:
        logger.info("Loading base model with LoRA adapters")
        
        try:
            base_model = ModelLoader._load_base_model_with_kwargs(
                model_name=model_name,
                model_args=model_args
            )
            
            model = PeftModel.from_pretrained(base_model, str(checkpoint_dir))
            logger.info("Loaded LoRA adapters as standard PEFT")
            
            if getattr(model_args, 'merge_lora', False):
                logger.info("Merging LoRA adapters...")
                model = model.merge_and_unload()
            
            return model
        except Exception as e:
            logger.error(f"Failed to load base model with LoRA: {e}")
            
            try:
                logger.info("Trying custom PEFT wrapper as fallback...")
                
                base_model = ModelLoader._load_base_model_with_kwargs(
                    model_name=model_name,
                    model_args=model_args
                )
                
                model = PeftModelForCausalLMWrapper.from_pretrained(
                    base_model,
                    checkpoint_dir,
                    load_embeddings=True,
                    n_tokens=num_new_tokens or 0
                )
                logger.info("Loaded with custom PEFT wrapper (fallback)")
                
                return model
            except Exception as e2:
                logger.error(f"Failed to load with custom wrapper: {e2}")
                raise
    
    @staticmethod
    def _load_standalone_model(
        model_args: ModelArguments,
        model_name: str
    ) -> torch.nn.Module:
        logger.info(f"Loading standalone model: {model_name}")
        
        return ModelLoader._load_base_model_with_kwargs(
            model_name=model_name,
            model_args=model_args
        )
    
    @staticmethod
    def _load_base_model_with_kwargs(
        model_name: str,
        model_args: ModelArguments
    ) -> torch.nn.Module:
        load_kwargs = {
            "pretrained_model_name_or_path": model_name,
            "device_map": "auto" if torch.cuda.is_available() else None,
            "trust_remote_code": True
        }
        
        if model_args.load_in_8bit:
            load_kwargs["load_in_8bit"] = True
            load_kwargs["torch_dtype"] = torch.float16
            logger.info("Loading model in 8-bit precision")
        elif model_args.load_in_4bit:
            load_kwargs["load_in_4bit"] = True
            load_kwargs["torch_dtype"] = torch.float16
            logger.info("Loading model in 4-bit precision")
        else:
            dtype_arg = (getattr(model_args, "dtype", None) or "auto").lower()
            if dtype_arg in ("float32", "fp32"):
                load_kwargs["torch_dtype"] = torch.float32
                logger.info("Loading model with float32 precision")
            elif dtype_arg in ("bfloat16", "bf16", "bf16-true"):
                load_kwargs["torch_dtype"] = torch.bfloat16
                logger.info("Loading model with bfloat16 precision")
            elif dtype_arg in ("float16", "fp16"):
                load_kwargs["torch_dtype"] = torch.float16
                logger.info("Loading model with float16 precision")
            elif torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.bfloat16
                logger.info("Loading model with bfloat16 precision (auto)")
            else:
                load_kwargs["torch_dtype"] = torch.float32
                logger.info("Loading model with float32 precision (auto)")
        
        if model_args.cache_dir:
            load_kwargs["cache_dir"] = model_args.cache_dir
        
        if getattr(model_args, 'enable_cpu_offload', False):
            load_kwargs["offload_folder"] = "offload"
            load_kwargs["offload_state_dict"] = True
            logger.info("CPU offloading enabled")
        
        try:
            try:
                model = CausalLM.from_pretrained(**load_kwargs)
            except:
                logger.info("CausalLM not available, using AutoModelForCausalLM")
                model = transformers.AutoModelForCausalLM.from_pretrained(**load_kwargs)
            
            logger.info(f"Base model loaded successfully: {model_name}")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load base model {model_name}: {e}")
            raise
    
    @staticmethod
    def _prepare_load_kwargs(
        model_args: ModelArguments,
        model_name: str,
        input_embedding_file: Optional[Path],
        output_embedding_file: Optional[Path],
        num_new_tokens: int
    ) -> Dict[str, Any]:
        logger.warning("Using legacy _prepare_load_kwargs method")
        
        load_kwargs = {
            "n_tokens": num_new_tokens,
            "input_embedding_file": str(input_embedding_file) if input_embedding_file else None,
            "output_embedding_file": str(output_embedding_file) if output_embedding_file else None,
            "pretrained_model_name_or_path": model_name,
            "parameter_efficient_mode": model_args.parameter_efficient_mode,
            "cache_dir": model_args.cache_dir,
            "offload_folder": "offload",
            "offload_state_dict": True
        }
        
        device_map = "auto"

        if model_args.load_in_8bit:
            load_kwargs.update({
                "dtype": torch.float16,
                "device_map": device_map,
                "load_in_8bit": True
            })
            logger.info("Loading model in 8-bit precision")
        elif model_args.load_in_4bit:
            load_kwargs.update({
                "dtype": torch.float16,
                "device_map": device_map,
                "load_in_4bit": True
            })
            logger.info("Loading model in 4-bit precision")
        else:
            load_kwargs.update({
                "dtype": torch.float32,
                "device_map": device_map
            })
            logger.info("Loading model with float32 precision")
        
        return load_kwargs
    
    @staticmethod
    def _load_base_model(load_kwargs: Dict[str, Any]) -> torch.nn.Module:
        logger.warning("Using legacy _load_base_model method")
        
        try:
            model = CausalLM.from_pretrained(**load_kwargs)
            logger.info("Base model loaded successfully")
            return model
        except Exception as e:
            logger.error(f"Failed to load base model: {e}")
            raise
    
    @staticmethod
    def _place_model_on_device(model: torch.nn.Module, model_args: ModelArguments) -> torch.nn.Module:
        try:
            if hasattr(model, 'device'):
                logger.info(f"Model device attribute: {model.device}")
            
            if model_args.load_in_8bit or model_args.load_in_4bit:
                logger.info("Using quantized model with auto device mapping")
                return model
            
            if torch.cuda.is_available():
                first_param = next(model.parameters())
                if first_param.device.type != 'cuda':
                    logger.info("Moving model to GPU...")
                    model = model.to('cuda')
                
                all_on_gpu = True
                for name, param in model.named_parameters():
                    if param.device.type != 'cuda':
                        logger.warning(f"Parameter {name} is NOT on GPU: {param.device}")
                        all_on_gpu = False
                
                if all_on_gpu:
                    logger.info("All model parameters are on GPU")
                else:
                    logger.warning("Some parameters are NOT on GPU!")
            else:
                logger.info("Model on CPU")
        except Exception as e:
            logger.warning(f"Could not check model device: {e}")
        
        return model

class DatasetManager:
    @classmethod
    def get_data_class(cls, dataset_name: str) -> Any:
        if dataset_name not in DATASET_MAP:
            available = list(DATASET_MAP.keys())
            raise ValueError(f"Dataset '{dataset_name}' not implemented. Available: {available}")
        
        return DATASET_MAP[dataset_name]
    
    @staticmethod
    def create_dataset(
        data_class: Any,
        name: str,
        split: str,
        data_config: DataConfig
    ) -> torch.utils.data.Dataset:
        try:
            dataset = data_class(name, split, config=data_config)
            logger.info(f"Dataset created: {split} split with {len(dataset)} examples")
            return dataset
        except Exception as e:
            logger.error(f"Failed to create dataset: {e}")
            raise
    
    @staticmethod
    def sample_dataset(
        dataset: torch.utils.data.Dataset,
        num_samples: int,
        seed: int = 42
    ) -> torch.utils.data.Dataset:
        if len(dataset) <= num_samples:
            logger.debug(f"Dataset size {len(dataset)} <= requested samples {num_samples}, skipping sampling")
            return dataset
        
        random.seed(seed)
        indices = random.sample(range(len(dataset)), num_samples)
        
        class SampledDataset(torch.utils.data.Dataset):
            def __init__(self, original_dataset, indices):
                self.original_dataset = original_dataset
                self.indices = indices
                
            def __len__(self):
                return len(self.indices)
                
            def __getitem__(self, idx):
                return self.original_dataset[self.indices[idx]]
                
            def __getattr__(self, name):
                return getattr(self.original_dataset, name)
        
        return SampledDataset(dataset, indices)

class BatchEvaluator:
    @staticmethod
    def evaluate(
        model: torch.nn.Module,
        model_name: str,
        tokenizer: transformers.PreTrainedTokenizer,
        x_text: List[str],
        y_text: List[str],
        dataset: Any,
        max_length: int,
        decoding_scheme: str,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        use_chat_prompt: bool = False
    ) -> Tuple[int, int, List[Dict], Dict[str, Any]]:
        use_quantization = hasattr(model, 'is_quantized') or (
            hasattr(model, 'config') and
            hasattr(model.config, 'quantization_config')
        )

        start_time = time.perf_counter()
        reserved = model_name in RESERVED_MODELS
        x_text = BatchEvaluator._format_prompt_texts(x_text, tokenizer, use_chat_prompt, reserved=reserved)

        if use_quantization:
            logger.debug("Using quantization-aware device handling")
            encoding = BatchEvaluator._encode_inputs_no_device(
                tokenizer,
                x_text,
                max_length,
                add_special_tokens=not reserved
            )
        else:
            try:
                model_device = next(model.parameters()).device
                logger.debug(f"Model device: {model_device}")
                encoding = BatchEvaluator._encode_inputs(
                    tokenizer,
                    x_text,
                    max_length,
                    model_device,
                    add_special_tokens=not reserved
                )
            except StopIteration:
                logger.warning("Could not get model device, using default")
                encoding = BatchEvaluator._encode_inputs_no_device(
                    tokenizer,
                    x_text,
                    max_length,
                    add_special_tokens=not reserved
                )
        
        generated_ids = BatchEvaluator._generate_text(
            model,
            model_name,
            encoding,
            max_length,
            decoding_scheme,
            generation_kwargs
        )
        
        generated_texts = BatchEvaluator._decode_generated_text(
            tokenizer,
            generated_ids,
            encoding
        )
        
        cleaned_texts = BatchEvaluator._clean_generated_texts(
            generated_texts,
            dataset
        )
        
        stats = BatchEvaluator._generation_stats(
            generated_ids, encoding, tokenizer,
            wall_seconds=time.perf_counter() - start_time
        )
        
        batch_correct, batch_size, batch_outputs = BatchEvaluator._process_results(
            cleaned_texts,
            generated_texts,
            x_text,
            y_text,
            dataset
        )
        return batch_correct, batch_size, batch_outputs, stats
    
    @staticmethod
    def _format_prompt_texts(
        x_text: List[str],
        tokenizer: transformers.PreTrainedTokenizer,
        use_chat_prompt: bool,
        reserved: bool = False
    ) -> List[str]:
        """Wrap prompts in the tokenizer's chat template for TRL-trained models.

        TRL RL trainers format single-turn conversations through the chat
        template; plain-text prompts would be out-of-distribution for those
        checkpoints.

        Reserved (MD) models instead use MD's own prompt surface
        (``Instruction: {question}\\n\\nResponse:``), so reformat the benchmark
        prompt into that form before tokenization.
        """
        if reserved:
            return [BatchEvaluator._md_prompt(x) for x in x_text]
        if not use_chat_prompt or not getattr(tokenizer, "chat_template", None):
            return x_text
        try:
            return [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": x}],
                    tokenize=False,
                    add_generation_prompt=True
                )
                for x in x_text
            ]
        except Exception as e:
            logger.warning(f"Chat-template prompt formatting failed ({e}); using plain prompts.")
            return x_text

    @staticmethod
    def _md_prompt(x: str) -> str:
        """Convert an LLMReasonBench prompt into MD's ``Instruction: … Response:`` form.

        LLMReasonBench numeric prompts are ``f"{instruction}\\n\\n{question}\\n\\n"``;
        MD trains on ``f"Instruction: {question}\\n\\nResponse:"``. Split on the first
        blank line to recover the question and re-wrap it.
        """
        parts = x.split("\n\n", 1)
        question = parts[1].strip() if len(parts) > 1 else x.strip()
        return f"Instruction: {question}\n\nResponse:"

    @staticmethod
    def _error_records(x_text: List[str], y_text: List[str], error: Exception) -> List[Dict[str, str]]:
        """Per-sample failure records so failed batches stay in the denominator."""
        message = str(error)[:200]
        return [
            {
                "input": str(x),
                "target": str(y),
                "generated_text": "",
                "result": "error",
                "error": message,
            }
            for x, y in zip(x_text, y_text)
        ]

    @staticmethod
    def _clean_generated_texts(
        generated_texts: List[str],
        dataset: Any
    ) -> List[str]:
        """Extract the answer with the dataset's own extractor
        (EnhancedNumericExtractor etc.), which is more accurate than
        scoring.clean_for_scoring for markdown/math outputs."""
        return [dataset.extract_answer(text) for text in generated_texts]

    @staticmethod
    def _encode_inputs_no_device(
        tokenizer: transformers.PreTrainedTokenizer,
        x_text: List[str],
        max_length: int,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        return tokenizer(
            x_text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
            add_special_tokens=add_special_tokens,
        )
    
    @staticmethod
    def _encode_inputs(
        tokenizer: transformers.PreTrainedTokenizer,
        x_text: List[str],
        max_length: int,
        device: torch.device,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        encoding = tokenizer(
            x_text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
            add_special_tokens=add_special_tokens,
        )
        return {k: v.to(device) for k, v in encoding.items()}
    
    @staticmethod
    def _generate_text(
        model: torch.nn.Module,
        model_name: str,
        encoding: Dict[str, Any],
        max_length: int,
        decoding_scheme: str,
        generation_kwargs: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        max_new_tokens = max_length - encoding['input_ids'].shape[1]
        
        default_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": model.config.pad_token_id if hasattr(model.config, 'pad_token_id') else None,
            "eos_token_id": model.config.eos_token_id if hasattr(model.config, 'eos_token_id') else None
        }
        
        if hasattr(model, 'generation_config') and model.generation_config is not None:
            model_config_dict = model.generation_config.to_dict()
            model_config_dict.pop('max_length', None)
            model_config_dict.pop('max_new_tokens', None)
            default_kwargs.update(model_config_dict)
        
        if generation_kwargs:
            default_kwargs.update(generation_kwargs)
        
        # Reproducibility: with the "default" scheme and no explicit sampling
        # request, decode greedily instead of inheriting the checkpoint's
        # generation_config sampling settings (which vary across models).
        explicit_sampling = any(
            k in (generation_kwargs or {})
            for k in ("do_sample", "temperature", "top_p", "top_k", "num_beams")
        )
        if decoding_scheme == "default" and not explicit_sampling:
            default_kwargs["do_sample"] = False
            default_kwargs.pop("temperature", None)
            default_kwargs.pop("top_p", None)
            default_kwargs.pop("top_k", None)
        
        if decoding_scheme != "default":
            if decoding_scheme == "greedy":
                default_kwargs.update({
                    "do_sample": False,
                    "temperature": 1.0,
                    "num_beams": 1
                })
            elif decoding_scheme == "beam":
                default_kwargs.update({
                    "num_beams": 4,
                    "early_stopping": True,
                    "do_sample": False
                })
            elif decoding_scheme == "sampling":
                default_kwargs.update({
                    "do_sample": True,
                    "temperature": 0.7,
                    "top_p": 0.9
                })
        
        generation_kwargs = {k: v for k, v in default_kwargs.items() if v is not None}
        
        if model_name not in RESERVED_MODELS:
            with torch.no_grad():
                return model.generate(
                    **encoding,
                    **generation_kwargs
                )
        else:
            with torch.no_grad():
                return model.generate(**_reserved_generate_kwargs(encoding, generation_kwargs))
    
    @staticmethod
    def _decode_generated_text(
        tokenizer: transformers.PreTrainedTokenizer,
        generated_ids: torch.Tensor,
        encoding: Dict[str, torch.Tensor]
    ) -> List[str]:
        try:
            return tokenizer.batch_decode(
                generated_ids[:, encoding['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
        except Exception as e:
            logger.warning(f"Error decoding generated IDs: {e}")
            return [""] * len(generated_ids)
    
    @staticmethod
    def _generation_stats(
        generated_ids: torch.Tensor,
        encoding: Dict[str, torch.Tensor],
        tokenizer: transformers.PreTrainedTokenizer,
        wall_seconds: float
    ) -> Dict[str, Any]:
        input_len = encoding['input_ids'].shape[1]
        new_ids = generated_ids[:, input_len:]
        eos = getattr(tokenizer, "eos_token_id", None)
        pad = getattr(tokenizer, "pad_token_id", None)
        lengths = []
        stopped = 0
        for row in new_ids.tolist():
            n = 0
            for t in row:
                if eos is not None and t == eos:
                    stopped += 1
                    break
                if pad is not None and t == pad:
                    break
                n += 1
            lengths.append(n)
        return {
            "gen_lens": lengths,
            "n_stopped": stopped,
            "total_tokens": sum(lengths),
            "wall_time_seconds": round(wall_seconds, 2),
        }

    @staticmethod
    def _aggregate_stats(stats_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not stats_list:
            return {}
        lengths = [l for s in stats_list for l in s.get("gen_lens", [])]
        stopped = sum(s.get("n_stopped", 0) for s in stats_list)
        total_tokens = sum(s.get("total_tokens", 0) for s in stats_list)
        wall = sum(s.get("wall_time_seconds", 0.0) for s in stats_list)
        if not lengths:
            return {
                "gen_len_min": 0,
                "gen_len_mean": 0.0,
                "gen_len_p95": 0,
                "gen_len_max": 0,
                "eos_rate": 0.0,
                "tokens_per_second": 0.0,
                "wall_time_seconds": round(wall, 2),
                "n_samples": 0,
            }
        n = len(lengths)
        sl = sorted(lengths)
        return {
            "gen_len_min": sl[0],
            "gen_len_mean": round(sum(sl) / n, 1),
            "gen_len_p95": sl[min(n - 1, int(0.95 * n))],
            "gen_len_max": sl[-1],
            "eos_rate": round(stopped / n, 4),
            "tokens_per_second": round(total_tokens / max(wall, 1e-6), 2),
            "wall_time_seconds": round(wall, 2),
            "n_samples": n,
        }

    @staticmethod
    def _process_results(
        generated_texts: List[str],
        raw_texts: List[str],
        x_text: List[str],
        y_text: List[str],
        dataset: Any
    ) -> Tuple[int, int, List[Dict]]:
        batch_correct = 0
        batch_outputs = []
        
        for i, (text, x, y) in enumerate(zip(generated_texts, x_text, y_text)):
            text, x, y = str(text), str(x), str(y)
            
            try:
                if dataset.is_correct(text, y):
                    batch_correct += 1
                    result = 'correct'
                else:
                    result = 'wrong'
            except Exception as e:
                logger.warning(f"Error checking correctness: {e}")
                result = 'error'

            # Raw-text score (no cleaning) for pipeline-transparency: quantifies
            # the difference between the raw and cleaned scoring paths.
            result_raw = 'error'
            try:
                raw_text = str(raw_texts[i]) if i < len(raw_texts) else ""
                result_raw = 'correct' if dataset.is_correct(raw_text, y) else 'wrong'
            except Exception:
                pass
            
            batch_outputs.append({
                'input': x,
                'target': y,
                'generated_text': text,
                'raw_generated_text': str(raw_texts[i]) if i < len(raw_texts) else "",
                'result': result,
                'result_raw': result_raw,
            })
        
        return batch_correct, len(x_text), batch_outputs

class ResultSaver:
    @staticmethod
    def save(
        model_args: ModelArguments,
        data_args: DataArguments,
        all_outputs: List[Dict],
        total_correct: int,
        total_examples: int,
        config: Dict[str, Any]
    ) -> Tuple[Path, Path]:
        accuracy = total_correct / total_examples if total_examples > 0 else 0
        
        results_dir = ResultSaver._create_results_dir(model_args, data_args)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_identifier = ResultSaver._get_model_identifier(model_args)
        
        json_path = ResultSaver._save_json_results(
            results_dir, timestamp, model_identifier,
            model_args, data_args, all_outputs,
            total_correct, total_examples, accuracy, config
        )
        
        csv_path = ResultSaver._save_csv_summary(
            results_dir, timestamp, model_identifier, all_outputs
        )
        
        ResultSaver._print_summary(
            model_args, data_args, accuracy,
            total_correct, total_examples, json_path, csv_path
        )
        
        return json_path, csv_path
    
    @staticmethod
    def _create_results_dir(
        model_args: ModelArguments,
        data_args: DataArguments
    ) -> Path:
        results_dir = Path(model_args.output_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_dir = results_dir / data_args.dataset
        dataset_dir.mkdir(exist_ok=True)
        
        if model_args.model:
            model_name = Path(model_args.model).name
            model_dir = dataset_dir / model_name
            model_dir.mkdir(exist_ok=True)
            return model_dir
        
        return dataset_dir
    
    @staticmethod
    def _get_model_identifier(model_args: ModelArguments) -> str:
        if not model_args.model:
            return "unknown_model"
        
        model_path = Path(model_args.model)
        
        if model_path.exists() and model_path.is_dir():
            if (model_path / "training_args.json").exists():
                try:
                    with open(model_path / "training_args.json", "r") as f:
                        training_args = json.load(f)
                    
                    if "run_name" in training_args:
                        return training_args["run_name"]
                    
                    if "dataset_name" in training_args:
                        dataset_name = training_args["dataset_name"]
                        return f"{model_path.name}_{dataset_name}"
                except Exception as e:
                    logger.debug(f"Could not extract identifier from training args: {e}")
            
            return model_path.name
        else:
            return str(model_args.model).replace('/', '_')
    
    @staticmethod
    def _save_json_results(
        results_dir: Path,
        timestamp: str,
        model_identifier: str,
        model_args: ModelArguments,
        data_args: DataArguments,
        all_outputs: List[Dict],
        total_correct: int,
        total_examples: int,
        accuracy: float,
        config: Dict[str, Any]
    ) -> Path:
        filename = f"{model_identifier}_{timestamp}_results.json"
        json_path = results_dir / filename
        model_info = config.pop('model_info', {}) if isinstance(config, dict) else {}
        
        results = {
            "model": model_args.model,
            "dataset": data_args.dataset,
            "accuracy": accuracy,
            "total_examples": total_examples,
            "correct_predictions": total_correct,
            "timestamp": timestamp,
            "model_info": {
                **model_info,
                "model_args": ResultSaver._clean_dataclass_for_json(asdict(model_args)),
                "data_args": ResultSaver._clean_dataclass_for_json(asdict(data_args)),
            },
            "config": config,
            "predictions": all_outputs
        }
        
        results = ResultSaver._convert_paths_to_strings(results)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=4, default=str)
        
        logger.debug(f"Saved detailed results to: {json_path}")
        return json_path
    
    @staticmethod
    def _clean_dataclass_for_json(obj: Any) -> Any:
        if hasattr(obj, '__dict__'):
            obj = vars(obj)
        elif hasattr(obj, '_asdict'):
            obj = obj._asdict()
        
        if isinstance(obj, dict):
            result = {}
            for key, value in obj.items():
                if not key.startswith('_'):
                    result[key] = ResultSaver._clean_dataclass_for_json(value)
            return result
        elif isinstance(obj, list):
            return [ResultSaver._clean_dataclass_for_json(item) for item in obj]
        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        else:
            return str(obj)
    
    @staticmethod
    def _convert_paths_to_strings(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: ResultSaver._convert_paths_to_strings(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [ResultSaver._convert_paths_to_strings(item) for item in obj]
        elif isinstance(obj, Path):
            return str(obj)
        else:
            return obj
    
    @staticmethod
    def _save_csv_summary(
        results_dir: Path,
        timestamp: str,
        model_identifier: str,
        all_outputs: List[Dict]
    ) -> Optional[Path]:
        try:
            if not all_outputs:
                logger.warning("No outputs to save to CSV")
                return None
            
            csv_path = results_dir / f"{model_identifier}_{timestamp}_summary.csv"
            
            csv_data = []
            for i, item in enumerate(all_outputs):
                csv_data.append({
                    'index': i,
                    'input': str(item.get('input', ''))[:500],
                    'target': str(item.get('target', '')),
                    'generated_text': str(item.get('generated_text', '')),
                    'result': item.get('result', 'unknown'),
                    'is_correct': 1 if item.get('result') == 'correct' else 0
                })
            
            summary_df = pd.DataFrame(csv_data)
            summary_df.to_csv(csv_path, index=False)
            
            logger.debug(f"Saved summary to: {csv_path}")
            return csv_path
            
        except Exception as e:
            logger.warning(f"Could not save CSV summary: {e}")
            return None
    
    @staticmethod
    def _print_summary(
        model_args: ModelArguments,
        data_args: DataArguments,
        accuracy: float,
        total_correct: int,
        total_examples: int,
        json_path: Path,
        csv_path: Optional[Path]
    ):
        logger.info("=" * 60)
        logger.info("EVALUATION RESULTS SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Model: {model_args.model}")
        logger.info(f"Dataset: {data_args.dataset}")
        logger.info(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"Total examples: {total_examples}")
        logger.info(f"Correct predictions: {total_correct}")
        logger.info(f"Incorrect predictions: {total_examples - total_correct}")
        logger.info(f"Results saved to: {json_path}")
        
        if csv_path:
            logger.info(f"Summary saved to: {csv_path}")
        
        if hasattr(model_args, 'parameter_efficient_mode'):
            logger.info(f"Parameter efficient mode: {model_args.parameter_efficient_mode}")
        
        logger.info("=" * 60)
    
    @staticmethod
    def save_rl_specific_info(
        checkpoint_dir: Path,
        output_dir: Path,
        results: Dict[str, Any]
    ) -> Path:
        rl_info_path = output_dir / "rl_training_info.json"
        
        try:
            training_args_path = checkpoint_dir / "training_args.json"
            if training_args_path.exists():
                with open(training_args_path, "r") as f:
                    training_args = json.load(f)
                
                rl_info = {
                    "checkpoint_dir": str(checkpoint_dir),
                    "training_args": training_args,
                    "evaluation_results": {
                        "timestamp": datetime.now().isoformat(),
                        **results
                    }
                }
                
                with open(rl_info_path, "w") as f:
                    json.dump(rl_info, f, indent=4, default=str)
                
                logger.info(f"Saved RL-specific info to: {rl_info_path}")
            
            return rl_info_path
            
        except Exception as e:
            logger.warning(f"Could not save RL-specific info: {e}")
            return None

def is_multiturn_dataset(dataset) -> bool:
    if hasattr(dataset, 'output_format') and dataset.output_format == 'messages':
        return True

    if len(dataset) > 0:
        sample = dataset[0]
        if isinstance(sample, dict) and 'messages' in sample:
            return True
    return False

def evaluate_multiturn(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizer,
    dataset: torch.utils.data.Dataset,
    model_args: ModelArguments,
    generation_kwargs: Dict[str, Any]
) -> Tuple[int, int, List[Dict]]:
    total_correct = 0
    total_examples = len(dataset)
    all_outputs = []

    generation_kwargs.setdefault('max_new_tokens', 128)

    for idx in tqdm(range(total_examples), desc="Evaluating multi‑turn"):
        sample = dataset[idx]
        messages = sample["messages"]

        context_messages = messages[:-1]
        ground_truth = messages[-1]["content"]

        try:
            input_text = tokenizer.apply_chat_template(
                context_messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception as e:
            logger.warning(f"Failed to apply chat template for sample {idx}: {e}")
            input_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in context_messages])
            input_text += "\nassistant: "

        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=model_args.max_length
        ).to(model.device)

        with torch.no_grad():
            outputs = _safe_generate(model, inputs, generation_kwargs)

        generated = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        cleaned = BatchEvaluator._clean_generated_texts([generated], dataset)[0]

        if SHOW_EVAL:
            logger.info(f"Sample {idx}:\n  Target: {ground_truth[:200]}\n  Generated: {cleaned[:200]}")

        if hasattr(dataset, 'is_correct'):
            is_correct = dataset.is_correct(cleaned, ground_truth)
        else:
            is_correct = cleaned.strip() == ground_truth.strip()

        if is_correct:
            total_correct += 1
        else:
            if SHOW_EVAL:
                logger.info(f"Mismatch at sample {idx}: target and generated differ.")

        all_outputs.append({
            'input': input_text,
            'target': ground_truth,
            'generated_text': cleaned,
            'result': 'correct' if is_correct else 'wrong'
        })

    return total_correct, total_examples, all_outputs

def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a proportion, clamped to [0, 1]."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo = max(0.0, (centre - margin) / denom)
    hi = min(1.0, (centre + margin) / denom)
    return lo, hi


def mcnemar_test(
    a_correct: List[bool],
    b_correct: List[bool],
    continuity: bool = True
) -> Tuple[float, float]:
    """McNemar's test on two correctness vectors; returns (statistic, p_value)."""
    if len(a_correct) != len(b_correct):
        raise ValueError("Correctness vectors must have equal length")
    a_only = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    b_only = sum(1 for x, y in zip(a_correct, b_correct) if not x and y)
    discordant = a_only + b_only
    if discordant == 0:
        return 0.0, 1.0
    diff = max(abs(a_only - b_only) - (1 if continuity else 0), 0)
    statistic = (diff ** 2) / discordant
    p = 2 * (1 - 0.5 * (1 + math.erf(math.sqrt(statistic) / math.sqrt(2))))
    return statistic, min(1.0, max(0.0, p))


def evaluate_single_turn_vllm(
    model_name: str,
    tokenizer: transformers.PreTrainedTokenizer,
    dataset: Any,
    model_args: ModelArguments,
    generation_kwargs: Dict[str, Any],
    use_chat_prompt: bool = False,
    seed: int = 42,
    num_samples: int = 1,
    resume_records: Optional[Dict[str, Dict[str, Any]]] = None
) -> Tuple[int, int, List[Dict], Dict[str, Any]]:
    """Single-turn evaluation through the vLLM backend (fast batched decoding).

    Supports standard HF/PEFT checkpoints; reserved (md) models and multi-turn
    datasets are not supported on this backend. Supports pass@k via n=num_samples
    and resume via resume_records.
    """
    from vllm import LLM, SamplingParams

    resume_records = resume_records or {}
    logger.info("Loading model with vLLM backend...")
    dtype = "bfloat16" if torch.cuda.is_available() else "float32"
    llm = LLM(
        model=model_name,
        trust_remote_code=True,
        dtype=dtype,
        gpu_memory_utilization=0.9,
    )

    # Respect dataset sampling: fetch x/y through the dataset interface instead
    # of the raw .x/.y attributes (SampledDataset has no such attributes).
    if hasattr(dataset, "x") and hasattr(dataset, "y") and len(dataset) == len(dataset.x):
        all_xs = [str(x) for x in dataset.x]
        all_ys = [str(y) for y in dataset.y]
    else:
        all_xs, all_ys = [], []
        for i in range(len(dataset)):
            item = dataset[i]
            all_xs.append(str(item.get("x", "")))
            all_ys.append(str(item.get("y", "")))

    # Resume: skip already-scored inputs.
    xs, ys = [], []
    for x, y in zip(all_xs, all_ys):
        if str(x) not in resume_records:
            xs.append(x)
            ys.append(y)

    prompts = BatchEvaluator._format_prompt_texts(xs, tokenizer, use_chat_prompt)
    max_tokens = int(generation_kwargs.get("max_new_tokens") or model_args.max_length or 512)
    temperature = float(generation_kwargs.get("temperature", 0.0))
    if num_samples > 1 and temperature <= 0.0:
        temperature = 0.7
        logger.info(f"pass@{num_samples}: enabling sampling (temperature 0.7) for diversity")
    sampling = SamplingParams(
        n=num_samples,
        temperature=temperature,
        top_p=float(generation_kwargs.get("top_p", 1.0)),
        top_k=int(generation_kwargs.get("top_k", -1)),
        max_tokens=max_tokens,
        seed=seed,
    )

    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling) if prompts else []
    wall = time.perf_counter() - start

    correct = 0
    size = 0
    records = []
    lengths = []
    stopped = 0

    def _score_record(x, y, raw, clean, sample_idx):
        nonlocal correct, size
        try:
            ok = dataset.is_correct(clean, str(y))
            result = "correct" if ok else "wrong"
        except Exception as e:
            logger.warning(f"Error checking correctness: {e}")
            result = "error"
            ok = False
        result_raw = "error"
        try:
            result_raw = "correct" if dataset.is_correct(raw, str(y)) else "wrong"
        except Exception:
            pass
        if sample_idx == 0:  # accuracy@1 denominator only counts the first sample
            if result == "correct":
                correct += 1
            size += 1
        return result, result_raw

    for x, y, o in zip(xs, ys, outputs):
        completions = list(getattr(o, "outputs", None) or [])
        for sample_idx, completion in enumerate(completions):
            raw = str(getattr(completion, "text", "") or "")
            clean = scoring_clean_for(raw, dataset)
            result, result_raw = _score_record(x, y, raw, clean, sample_idx)
            token_ids = getattr(completion, "token_ids", None)
            if not token_ids:
                try:
                    token_ids = tokenizer(raw).input_ids
                except Exception:
                    token_ids = []
            lengths.append(len(token_ids))
            if getattr(completion, "finish_reason", None) == "stop":
                stopped += 1
            records.append({
                "input": str(x),
                "target": str(y),
                "generated_text": clean,
                "raw_generated_text": raw,
                "result": result,
                "result_raw": result_raw,
                "sample_index": sample_idx,
            })

    # Merge resumed records (counted for the pass-0 accuracy).
    if resume_records:
        for rec in resume_records.values():
            rec.setdefault("sample_index", 0)
            if rec.get("result") == "correct":
                correct += 1
            size += 1
        records = list(resume_records.values()) + records

    stats = BatchEvaluator._aggregate_stats([{
        "gen_lens": lengths,
        "n_stopped": stopped,
        "total_tokens": sum(lengths),
        "wall_time_seconds": round(wall, 2),
    }])
    stats["backend"] = "vllm"
    return correct, size, records, stats


def scoring_clean_for(text: str, dataset: Any) -> str:
    import scoring
    dataset_type = dataset.__class__.__name__ if hasattr(dataset, '__class__') else 'unknown'
    return scoring.clean_for_scoring(text, dataset_type)


def compute_pass_at_k(records: List[Dict[str, Any]], k: int) -> float:
    """Fraction of prompts with at least one correct completion among k samples."""
    from collections import defaultdict
    by_input = defaultdict(list)
    for r in records:
        ok = r.get("result") == "correct"
        by_input[str(r.get("input"))].append(ok)
    if not by_input:
        return 0.0
    return sum(1 for v in by_input.values() if any(v[:k])) / len(by_input)


def _normalize_env_reset(reset_result: Any) -> Tuple[Any, float, bool, Dict[str, Any], bool]:
    """Normalize interactive-env reset results across dataset families.

    Returns ``(obs, reward, done, info, list_style)`` where ``list_style`` is
    True for ALFWorld-style envs (reset → (obs_list, info_dict)) and False for
    ARC3-style envs (reset → (obs_text, reward, done, info)).
    """
    if isinstance(reset_result, tuple) and len(reset_result) == 4 and isinstance(reset_result[0], str):
        obs, reward, done, info = reset_result
        info = dict(info or {})
        if "available_commands" in info:
            info.setdefault("admissible_commands", info["available_commands"])
        return obs, float(reward), bool(done), info, False
    if isinstance(reset_result, tuple) and len(reset_result) == 2:
        obs_list, info_dict = reset_result
        obs = obs_list[0]
        info = {k: v[0] for k, v in info_dict.items()} if info_dict else {}
        return obs, 0.0, False, info, True
    return str(reset_result), 0.0, False, {}, False


def _normalize_env_step(step_result: Any, list_style: bool) -> Tuple[Any, float, bool, Dict[str, Any]]:
    """Normalize interactive-env step results across dataset families."""
    if list_style:
        obs_list, reward_list, done_list, info_dict = step_result
        obs = obs_list[0]
        reward = reward_list[0]
        done = done_list[0]
        info = {k: v[0] for k, v in info_dict.items()} if info_dict else {}
        return obs, float(reward), bool(done), info
    if isinstance(step_result, tuple) and len(step_result) == 4:
        obs, reward, done, info = step_result
        info = dict(info or {})
        if "available_commands" in info:
            info.setdefault("admissible_commands", info["available_commands"])
        return obs, float(reward), bool(done), info
    return str(step_result), 0.0, False, {}


def _reserved_generate_kwargs(inputs, generation_kwargs):
    """Build the kwargs a reserved (MD) model accepts.

    ``MD.generate`` supports only ``input_ids``, ``max_new_tokens``, and
    ``repetition_penalty``. Everything else (attention_mask, temperature,
    top_p, do_sample, num_beams, ...) is dropped so reserved models can be
    evaluated without a TypeError.
    """
    kwargs = {"input_ids": inputs["input_ids"]}
    for key in ("max_new_tokens", "repetition_penalty"):
        if key in generation_kwargs:
            kwargs[key] = generation_kwargs[key]
    return kwargs


def _safe_generate(model, inputs, generation_kwargs):
    """Generate with the full kwargs, falling back to the reserved-model call.

    MD-style reserved models accept only ``generate(input_ids=...)``; a TypeError
    on the full call therefore retries with the supported reserved signature
    (input_ids + max_new_tokens + repetition_penalty).
    """
    try:
        return model.generate(**inputs, **generation_kwargs)
    except TypeError as e:
        try:
            out = model.generate(**_reserved_generate_kwargs(inputs, generation_kwargs))
        except TypeError:
            raise e
        logger.warning(
            f"model.generate rejected extra kwargs ({e}); used reserved-model call."
        )
        return out


def evaluate_interactive(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizer,
    dataset: torch.utils.data.Dataset,
    model_args: ModelArguments,
    generation_kwargs: Dict[str, Any]
) -> Tuple[int, int, List[Dict]]:
    total_success = 0
    total_episodes = len(dataset)
    all_outputs = []

    max_steps = getattr(dataset, 'max_steps', 50)
    generation_kwargs.setdefault('max_new_tokens', 128)

    completion_prefixes = dataset.get_completion_action_prefixes()
    logger.info(f"Using completion action prefixes: {completion_prefixes}")

    for idx in tqdm(range(total_episodes), desc="Interactive evaluation"):
        sample = dataset[idx]
        task_id = sample.get("task_id", f"task_{idx}")
        goal = sample.get("goal", "")
        split = getattr(dataset, 'split', 'test')

        try:
            env = dataset.create_interactive_env(sample, split)
            reset_result = env.reset()
            obs, _init_reward, _init_done, info, list_style = _normalize_env_reset(reset_result)
        except Exception as e:
            logger.error(f"Failed to initialize environment for task {task_id}: {e}")
            all_outputs.append({
                'task_id': task_id,
                'success': False,
                'error': str(e),
                'steps': 0,
                'history': [],
                'input': f"Task {task_id}: {goal}",
                'target': 'SUCCESS',
                'generated_text': f"Environment initialization failed: {str(e)[:100]}",
                'result': 'failure'
            })
            continue

        done = False
        step_count = 0
        history = []
        reward = 0

        target_obj, target_rec = dataset.get_goal_components(goal)

        while not done and step_count < max_steps:
            raw_admissible = info.get("admissible_commands", [])
            flat_commands = dataset.flatten_commands(raw_admissible)

            if not flat_commands:
                logger.warning(f"No admissible commands at step {step_count}. Breaking episode.")
                break

            if target_obj and target_rec and completion_prefixes:
                placement_commands = [
                    cmd for cmd in flat_commands
                    if any(cmd.startswith(prefix) for prefix in completion_prefixes)
                ]
                for cmd in placement_commands:
                    if target_obj.lower() in cmd.lower() and target_rec.lower() in cmd.lower():
                        action = cmd
                        logger.info(f"Auto-selected placement action: {action}")
                        try:
                            obs_list, reward_list, done_list, info_dict = env.step([action])
                            obs = obs_list[0]
                            reward = reward_list[0]
                            done = done_list[0]
                            info = {k: v[0] for k, v in info_dict.items()} if info_dict else {}
                        except Exception as e:
                            logger.error(f"Placement shortcut failed for task {task_id}: {e}")
                            done = True
                            break
                        step_count += 1
                        history.append({
                            'observation': obs,
                            'action': action,
                            'admissible_commands': flat_commands.copy()
                        })
                        break
                if done:
                    break

            prompt = dataset.build_prompt(obs, goal, flat_commands, history)

            if SHOW_PROMPT:
                logger.info(f"Prompt:\n{prompt}")

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=model_args.max_length
            ).to(model.device)

            with torch.no_grad():
                outputs = _safe_generate(model, inputs, generation_kwargs)

            generated_text = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            )

            action = dataset.parse_action(generated_text, flat_commands)
            if action is None:
                # One retry with an explicit format reminder; no random fallback.
                retry_suffix = (
                    f"\n\nREMINDER: respond with exactly two lines:\n"
                    f"Think: <your reasoning>\n"
                    f"Act: <one of: {', '.join(flat_commands)}>"
                )
                try:
                    retry_inputs = tokenizer(
                        prompt + retry_suffix,
                        return_tensors="pt",
                        truncation=True,
                        max_length=model_args.max_length
                    ).to(model.device)
                    with torch.no_grad():
                        retry_outputs = _safe_generate(model, retry_inputs, generation_kwargs)
                    retry_text = tokenizer.decode(
                        retry_outputs[0][retry_inputs.input_ids.shape[1]:],
                        skip_special_tokens=True
                    )
                    action = dataset.parse_action(retry_text, flat_commands)
                except Exception as e:
                    logger.debug(f"Retry generation failed: {e}")
                if action is None:
                    logger.warning(
                        f"Failed to parse an action twice for task {task_id}; "
                        f"ending episode (no random fallback is taken)."
                    )
                    break

            try:
                step_arg = action if list_style else dataset.string_to_action(env, action)
                step_result = env.step([step_arg]) if list_style else env.step(step_arg)
                obs, reward, done, info = _normalize_env_step(step_result, list_style)
            except Exception as e:
                logger.error(f"Environment step failed for task {task_id}: {e}")
                break

            # Compact history: capped observation + change summary.
            hist_obs = obs
            obs_cap = getattr(dataset, "history_obs_limit", 1200)
            if len(obs) > obs_cap:
                hist_obs = obs[:obs_cap] + f"\n... (observation truncated, {len(obs)} chars total)"
            changes = info.get("changed_cells") or []
            if changes:
                hist_obs += "\nChanges: " + " ".join(
                    f"({r},{c}):{old}->{new}" for r, c, old, new in changes
                )

            history.append({
                'observation': hist_obs,
                'action': action,
                'admissible_commands': flat_commands.copy()
            })
            step_count += 1

        success = bool(info.get("success")) or (reward == 1)

        if not success and hasattr(dataset, 'infer_success_from_obs'):
            if dataset.infer_success_from_obs(obs):
                success = True
                logger.info(f"Task {task_id} inferred as successful from observation.")

        if success:
            total_success += 1
        elif SHOW_TRAJECTORY_ON_FAIL:
            logger.info(f"Failed trajectory for task {task_id}:\n{format_trajectory(history, goal)}")

        all_outputs.append({
            'task_id': task_id,
            'goal': goal,
            'success': success,
            'steps': step_count,
            'history': history,
            'max_steps_reached': step_count >= max_steps and not done,
            'input': goal,
            'target': 'SUCCESS' if success else 'FAILURE',
            'generated_text': f"Episode completed in {step_count} steps",
            'result': 'success' if success else 'failure'
        })

        if hasattr(env, 'close'):
            env.close()

    return total_success, total_episodes, all_outputs

def evaluate() -> float:
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments))
    model_args, data_args = parser.parse_args_into_dataclasses()

    if model_args.model is None:
        logger.error("--model is required for evaluation")
        raise ValueError("model is required")

    if data_args.dataset is None:
        logger.error("--dataset is required for evaluation")
        raise ValueError("dataset is required")

    try:
        config = load_config(model_args.config if hasattr(model_args, 'config') else None)
        logger.info("Configuration loaded successfully")
    except FileNotFoundError as e:
        logger.warning(f"Configuration file not found: {e}")
        config = {'eval': {}}
        logger.info("Using default configuration")

    model_args = update_dataclass_from_config(model_args, config, ['common', 'eval'])
    data_args = update_dataclass_from_config(data_args, config, ['common', 'eval'])

    # Propagate the CLI parameter_efficient_mode into the config so that
    # create_cot_tokens (which reads config['common']) adds the correct tokens.
    if model_args.parameter_efficient_mode and model_args.parameter_efficient_mode != "none":
        config.setdefault('common', {})['parameter_efficient_mode'] = model_args.parameter_efficient_mode

    if not data_args.batch_size:
        data_args.batch_size = config['common']['batch_size']

    setup_directories(config)

    if model_args.output_dir is None:
        model_args.output_dir = str(DEFAULT_EVAL_OUTPUT_DIR)
        logger.info(f"Using default output directory: {model_args.output_dir}")

    if model_args.hf_hub_token:
        try:
            login(token=model_args.hf_hub_token)
            logger.info("Logged in to Hugging Face Hub")
        except Exception as e:
            logger.warning(f"Failed to login to Hugging Face Hub: {e}")

    model_name, input_embedding_file, output_embedding_file, checkpoint_dir = ModelPathResolver.resolve(model_args)

    logger.info(f"Resolved model name: {model_name}")

    is_trl_trained_model = False

    if model_name in RESERVED_MODELS:
        logger.info(f"Loading reserved model: {model_name}")
        model = ModelLoader.load(model_args, model_name)
        tokenizer = model.tokenizer
    else:
        if checkpoint_dir and checkpoint_dir.exists():
            has_training_args = (checkpoint_dir / "training_args.json").exists()
            has_adapter_config = (checkpoint_dir / "adapter_config.json").exists()
            has_adapter_model = (
                (checkpoint_dir / "adapter_model.safetensors").exists() or
                (checkpoint_dir / "adapter_model.bin").exists()
            )
            if has_training_args and has_adapter_config and has_adapter_model:
                is_trl_trained_model = True
                logger.info("Detected RL-trained model (standard PEFT format)")

        tokenizer_path = str(checkpoint_dir) if checkpoint_dir and checkpoint_dir.exists() else model_name
        logger.info(f"Loading tokenizer from: {tokenizer_path}")
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            padding_side="left"
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info(f"Set pad_token to eos_token: {tokenizer.pad_token}")

        cot_tokens = []
        num_new_tokens = 0
        if not is_trl_trained_model:
            try:
                cot_tokens = create_cot_tokens(config, tokenizer)
                if cot_tokens:
                    logger.info(f"Created {len(cot_tokens)} CoT delimiters")
                from transformers import AutoConfig
                orig_config = AutoConfig.from_pretrained(model_name)
                orig_vocab_size = getattr(orig_config, "vocab_size", None)
                if orig_vocab_size is None:
                    orig_vocab_size = len(tokenizer) - len(cot_tokens)
                num_new_tokens = max(len(cot_tokens), len(tokenizer) - orig_vocab_size)
                logger.info(f"Model base vocab size: {orig_vocab_size}, tokenizer final size: {len(tokenizer)} -> need {num_new_tokens} new tokens")
            except Exception as e:
                logger.warning(f"Failed to create CoT delimiters: {e}")
                cot_tokens = []
        else:
            # TRL training saves the tokenizer with CoT delimiters already added
            # (train.py create_cot_tokens runs for the shared tokenizer). Re-run
            # the (idempotent) creation defensively and warn on vocab mismatch.
            try:
                cot_tokens = create_cot_tokens(config, tokenizer)
                if cot_tokens:
                    logger.info(f"Verified {len(cot_tokens)} CoT delimiters present for TRL checkpoint")
                from transformers import AutoConfig
                orig_config = AutoConfig.from_pretrained(model_name)
                orig_vocab_size = getattr(orig_config, "vocab_size", None)
                if orig_vocab_size is None:
                    orig_vocab_size = len(tokenizer) - len(cot_tokens)
                if len(tokenizer) != orig_vocab_size and len(tokenizer) - orig_vocab_size != len(cot_tokens):
                    logger.warning(
                        f"Tokenizer/model vocab mismatch for TRL checkpoint: "
                        f"tokenizer={len(tokenizer)}, base model={orig_vocab_size}, "
                        f"cot_tokens={len(cot_tokens)}. Delimiter tokens may be out-of-vocabulary."
                    )
            except Exception as e:
                logger.warning(f"Failed to verify CoT delimiters for TRL checkpoint: {e}")

        if getattr(model_args, "backend", None) == "vllm":
            logger.info("Skipping HuggingFace model load (vLLM backend handles inference)")
            model = None
        else:
            logger.info("Loading model...")
            model = ModelLoader.load(
                model_args=model_args,
                model_name=model_name,
                input_embedding_file=input_embedding_file,
                output_embedding_file=output_embedding_file,
                num_new_tokens=num_new_tokens,
                checkpoint_dir=checkpoint_dir,
                orig_vocab_size=orig_vocab_size
            )

        if model is not None:
            logger.info("=" * 60)
            logger.info("MODEL CONFIGURATION SUMMARY")
            logger.info("=" * 60)
            logger.info(f"PEFT Model Class: {type(model).__name__}")
            logger.info(f"TRL Fine-tuning Status: {is_trl_trained_model}")
            logger.info(f"Chain-of-Thought Delimiters: {num_new_tokens}")
            logger.info(f"Active Device: {next(model.parameters()).device}")
            logger.info("=" * 60)

    if model is not None:
        model.eval()
        logger.info("Model set to evaluation mode")

    # Reproducible generation: seed torch before any decoding.
    torch.manual_seed(data_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(data_args.seed)
    logger.info(f"Generation seed set: {data_args.seed}")

    # TRL RL checkpoints were trained on chat-template conversations; format
    # their eval prompts the same way.
    use_chat_prompt = bool(
        is_trl_trained_model and getattr(tokenizer, "chat_template", None)
    )
    if use_chat_prompt:
        logger.info("Using chat-template prompt format for TRL-trained checkpoint")

    try:
        data_class = DatasetManager.get_data_class(data_args.dataset)
        logger.info(f"Using dataset class: {data_class.__name__}")
    except ValueError as e:
        logger.error(f"Dataset error: {e}")
        raise

    data_config = DataConfig()
    try:
        datasets_config = load_datasets_config()
        data_config.dataset = datasets_config.get(data_args.dataset, {})
    except Exception as e:
        logger.warning(f"Failed to load dataset config: {e}")
        data_config.dataset = {}

    logger.info(f"Loading dataset: {data_args.dataset}")
    try:
        dataset = DatasetManager.create_dataset(
            data_class,
            data_args.dataset,
            "test",
            data_config
        )
        logger.info(f"Dataset loaded with {len(dataset)} examples")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

    if data_args.num_test and len(dataset) > data_args.num_test:
        logger.info(f"Sampling {data_args.num_test} examples from dataset")
        dataset = DatasetManager.sample_dataset(
            dataset, data_args.num_test, data_args.seed
        )
        logger.info(f"Sampled dataset has {len(dataset)} examples")

    generation_kwargs = {}
    if model_args.temperature is not None:
        generation_kwargs["temperature"] = model_args.temperature
    if model_args.top_p is not None:
        generation_kwargs["top_p"] = model_args.top_p
    if model_args.top_k is not None:
        generation_kwargs["top_k"] = model_args.top_k
    if model_args.num_beams is not None:
        generation_kwargs["num_beams"] = model_args.num_beams
    if model_args.do_sample is not None:
        generation_kwargs["do_sample"] = model_args.do_sample
    if getattr(model_args, "repetition_penalty", None) is not None:
        generation_kwargs["repetition_penalty"] = model_args.repetition_penalty

    if model_args.generation_config:
        try:
            if Path(model_args.generation_config).exists():
                with open(model_args.generation_config, 'r') as f:
                    file_config = json.load(f)
                    generation_kwargs.update(file_config)
                logger.info(f"Loaded generation config from file: {model_args.generation_config}")
            else:
                file_config = json.loads(model_args.generation_config)
                generation_kwargs.update(file_config)
                logger.info("Loaded generation config from JSON string")
        except Exception as e:
            logger.warning(f"Failed to load generation config: {e}")

    if generation_kwargs:
        logger.info("Generation configuration:")
        for key, value in generation_kwargs.items():
            logger.info(f"  {key}: {value}")

    num_samples = max(1, int(getattr(model_args, "num_samples", 1) or 1))
    resume_records = {}
    if getattr(model_args, "resume_from", None):
        try:
            with open(model_args.resume_from, "r", encoding="utf-8") as f:
                resume_records = {str(pred.get("input")): pred
                                  for pred in json.load(f).get("predictions", [])}
            logger.info(f"Resume: loaded {len(resume_records)} already-scored inputs")
        except Exception as e:
            logger.warning(f"Resume file not loaded ({e}); starting fresh")
            resume_records = {}

    all_stats: List[Dict[str, Any]] = []

    if getattr(model_args, "backend", None) == "vllm":
        if is_multiturn_dataset(dataset):
            logger.error("--backend vllm supports single-turn datasets only")
            raise SystemExit(1)
        if model_name in RESERVED_MODELS:
            logger.error("--backend vllm does not support reserved models")
            raise SystemExit(1)
        total_correct, total_examples, all_outputs, vllm_stats = evaluate_single_turn_vllm(
            model_name=model_name,
            tokenizer=tokenizer,
            dataset=dataset,
            model_args=model_args,
            generation_kwargs=generation_kwargs,
            use_chat_prompt=use_chat_prompt,
            seed=data_args.seed,
            num_samples=num_samples,
            resume_records=resume_records,
        )
        all_stats = [vllm_stats] if vllm_stats else []
    elif is_multiturn_dataset(dataset):
        if model_args.interactive:
            logger.info("Using interactive environment evaluation (multi‑turn)")
            total_correct, total_examples, all_outputs = evaluate_interactive(
                model=model,
                tokenizer=tokenizer,
                dataset=dataset,
                model_args=model_args,
                generation_kwargs=generation_kwargs,
            )
        else:
            logger.info("Using offline multi‑turn evaluation")
            total_correct, total_examples, all_outputs = evaluate_multiturn(
                model=model,
                tokenizer=tokenizer,
                dataset=dataset,
                model_args=model_args,
                generation_kwargs=generation_kwargs,
            )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=data_args.batch_size,
            shuffle=False,
            num_workers=0
        )
        logger.info(f"Created dataloader with batch size {data_args.batch_size}")

        total_correct = 0
        total_examples = 0
        all_outputs = []

        for sample_idx in range(num_samples):
            pass_kwargs = dict(generation_kwargs)
            if num_samples > 1 and not any(
                k in pass_kwargs for k in ("do_sample", "temperature", "top_p", "top_k")
            ):
                pass_kwargs["do_sample"] = True
                pass_kwargs["temperature"] = 0.7
                logger.info(f"pass@{num_samples}: enabling sampling (temperature 0.7) for diversity")
            if num_samples > 1:
                pass_seed = data_args.seed + sample_idx
                torch.manual_seed(pass_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(pass_seed)
                logger.info(f"pass@{num_samples}: sample {sample_idx + 1}/{num_samples}, seed {pass_seed}")

            skip_inputs = set(resume_records.keys()) if sample_idx == 0 else set()

            with tqdm(dataloader, desc=f"Evaluation pass {sample_idx + 1}/{num_samples}", unit="batch") as progress_bar:
                for batch_idx, batch in enumerate(progress_bar):
                    x_text, y_text = batch['x'], batch['y']
                    if skip_inputs:
                        keep = [i for i, x in enumerate(x_text) if str(x) not in skip_inputs]
                        if not keep:
                            continue
                        x_text = [x_text[i] for i in keep]
                        y_text = [y_text[i] for i in keep]

                    batch_stats = None
                    try:
                        (batch_correct, batch_size, batch_outputs,
                         batch_stats) = BatchEvaluator.evaluate(
                            model=model,
                            model_name=model_name,
                            tokenizer=tokenizer,
                            x_text=x_text,
                            y_text=y_text,
                            dataset=dataset,
                            max_length=model_args.max_length,
                            decoding_scheme=model_args.decoding_scheme,
                            generation_kwargs=pass_kwargs,
                            use_chat_prompt=use_chat_prompt
                        )
                    except Exception as e:
                        # Batch failures are recorded per-sample and stay in the
                        # denominator; the run continues and results are still saved.
                        logger.warning(f"Error evaluating batch {batch_idx}: {e}")
                        try:
                            batch_outputs = BatchEvaluator._error_records(x_text, y_text, e)
                            batch_size = len(batch_outputs)
                            batch_correct = 0
                        except Exception as e2:
                            logger.warning(f"Could not record batch {batch_idx} failure: {e2}")
                            continue

                    for rec in batch_outputs:
                        rec["sample_index"] = sample_idx
                    if sample_idx == 0:
                        total_correct += batch_correct
                        total_examples += batch_size
                    all_outputs.extend(batch_outputs)
                    if batch_stats:
                        all_stats.append(batch_stats)

            if sample_idx == 0:
                current_accuracy = total_correct / total_examples if total_examples > 0 else 0
                logger.info(f"Pass 1 accuracy: {current_accuracy:.4f} ({total_correct}/{total_examples})")

        if resume_records:
            for rec in resume_records.values():
                rec.setdefault("sample_index", 0)
                if rec.get("result") == "correct":
                    total_correct += 1
                total_examples += 1
            all_outputs = list(resume_records.values()) + all_outputs
            logger.info(f"Merged {len(resume_records)} resumed records; total outputs {len(all_outputs)}")

    final_accuracy = total_correct / total_examples if total_examples > 0 else 0

    stats = BatchEvaluator._aggregate_stats(all_stats)
    ci_lo, ci_hi = wilson_interval(total_correct, total_examples)
    stats["wilson_ci_95"] = [round(ci_lo, 4), round(ci_hi, 4)]

    if num_samples > 1 or resume_records:
        stats["pass_at_k"] = {
            "k": num_samples,
            "value": round(compute_pass_at_k(all_outputs, num_samples), 4),
        }

    paired = None
    if getattr(model_args, "reference_results", None):
        try:
            with open(model_args.reference_results, "r", encoding="utf-8") as f:
                ref_results = json.load(f)
            ref_preds = {
                str(p.get("input")): p.get("result") == "correct"
                for p in ref_results.get("predictions", [])
            }
            cur_preds = {
                str(p.get("input")): p.get("result") == "correct"
                for p in all_outputs
            }
            common = [k for k in cur_preds if k in ref_preds]
            if len(common) >= 2:
                a_correct = [cur_preds[k] for k in common]
                b_correct = [ref_preds[k] for k in common]
                stat, p_value = mcnemar_test(a_correct, b_correct)
                paired = {
                    "reference": model_args.reference_results,
                    "n_matched": len(common),
                    "accuracy_current": round(sum(a_correct) / len(common), 4),
                    "accuracy_reference": round(sum(b_correct) / len(common), 4),
                    "mcnemar_statistic": round(stat, 4),
                    "p_value": round(p_value, 6),
                    "significant": p_value < 0.05,
                }
                logger.info(
                    f"Paired comparison vs reference: n={len(common)}, "
                    f"acc={paired['accuracy_current']:.3f} vs {paired['accuracy_reference']:.3f}, "
                    f"p={p_value:.4f}"
                )
            else:
                logger.warning(
                    f"Paired comparison skipped: fewer than 2 samples matched "
                    f"({len(common)} of {len(cur_preds)}) against {model_args.reference_results}"
                )
        except Exception as e:
            logger.warning(f"Paired comparison failed: {e}")
    stats["paired_vs_reference"] = paired
    config["stats"] = stats

    logger.info(f"Model type: {'TRL-trained PEFT' if is_trl_trained_model else 'Standard model'}")
    logger.info(f"Total examples evaluated: {total_examples}")
    logger.info(f"Correct predictions / Successes: {total_correct}")
    logger.info(f"Incorrect predictions / Failures: {total_examples - total_correct}")
    logger.info(f"Final accuracy / Success rate: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")

    if model_args.save_result:
        try:
            config['model_info'] = {
                'is_trl_trained': is_trl_trained_model,
                'model_type': type(model).__name__ if model is not None else 'vllm',
                'checkpoint_dir': str(checkpoint_dir) if checkpoint_dir else None
            }
            config['generation'] = {
                'seed': data_args.seed,
                'decoding_scheme': model_args.decoding_scheme,
                'kwargs': generation_kwargs,
                'eval_prompt_format': 'chat' if use_chat_prompt else 'plain',
                'dtype': getattr(model_args, 'dtype', None) or 'auto',
                'backend': getattr(model_args, 'backend', None) or 'huggingface',
            }
            ResultSaver.save(
                model_args, data_args, all_outputs,
                total_correct, total_examples,
                config
            )
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    else:
        logger.info("Results saving disabled (save_result=False)")

    global _LAST_MIN_ACCURACY, _LAST_TOTAL_EXAMPLES
    _LAST_MIN_ACCURACY = float(getattr(model_args, "min_accuracy", 0.0) or 0.0)
    _LAST_TOTAL_EXAMPLES = int(total_examples or 0)

    return final_accuracy

def evaluate_rl_checkpoint(checkpoint_path: str, dataset_name: str, **kwargs) -> float:
    logger.info(f"Evaluating RL checkpoint: {checkpoint_path}")
    
    original_argv = sys.argv
    
    try:
        args = ['--model', checkpoint_path, '--dataset', dataset_name]
        
        if 'batch_size' in kwargs:
            args.extend(['--batch_size', str(kwargs['batch_size'])])
        if 'num_test' in kwargs:
            args.extend(['--num_test', str(kwargs['num_test'])])
        if 'temperature' in kwargs:
            args.extend(['--temperature', str(kwargs['temperature'])])
        if 'output_dir' in kwargs:
            args.extend(['--output_dir', kwargs['output_dir']])
        
        sys.argv = ['evaluate.py'] + args
        
        return evaluate()
    finally:
        sys.argv = original_argv

if __name__ == "__main__":
    try:
        accuracy = evaluate()
        min_acc = getattr(sys.modules[__name__], "_LAST_MIN_ACCURACY", 0.0)
        total = getattr(sys.modules[__name__], "_LAST_TOTAL_EXAMPLES", 0)
        if total == 0:
            logger.error("Evaluation produced no examples; exiting with failure")
            sys.exit(1)
        sys.exit(0 if accuracy >= min_acc else 1)
    except SystemExit:
        raise
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
