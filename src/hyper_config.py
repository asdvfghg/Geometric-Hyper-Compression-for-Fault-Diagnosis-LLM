"""Local paths and the signal-token layout of Qwen2.5-1.5B-Instruct."""
import os
from dotenv import dotenv_values

env = dotenv_values()
MBHM_DATASET = os.getenv("MBHM_DATASET", env.get("MBHM_DATASET", "data/mbhm_dataset"))
QWEN_WEIGHTS = os.getenv("QWEN_WEIGHTS", env.get("QWEN_WEIGHTS", "data/qwen_weights"))
