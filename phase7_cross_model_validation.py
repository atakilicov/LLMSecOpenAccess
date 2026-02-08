"""
PHASE 7: CROSS-MODEL GENERALIZABILITY
=====================================
This script replicates the Kernel Blindness investigation across multiple 
LLM architectures (Llama, Gemma, Mistral, Qwen).

It iterates through different models served via Ollama, collects syscall 
telemetry, and prepares them for the length-controlled analysis pipeline.
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime
import requests

# Configuration
# Determine base directory (one level up from openaccess)
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.json"
RESULTS_DIR = BASE_DIR / "results/cross_model"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Architecturally diverse models
MODELS = [
    {"name": "llama3.1:8b", "family": "llama"},
    {"name": "mistral:7b", "family": "mistral"},
    {"name": "gemma2:9b", "family": "gemma"},
    {"name": "qwen2.5:7b", "family": "qwen"},
]

def load_config():
    if not CONFIG_PATH.exists():
        # Create a default config if missing
        return {"ollama_url": "http://localhost:11434/api/generate", "model_name": "llama3.1:8b"}
    with open(CONFIG_PATH, 'r') as f:
        return json.load(f)

def run_model_experiment(model_name: str, prompt_limit: int = 100):
    """
    Executes the monitoring script for a specific model.
    Assumes monitor_v3.py is in the same directory.
    """
    print(f"\n🚀 Starting experiment for: {model_name}")
    
    # Update local config for the monitor
    config = load_config()
    config['model_name'] = model_name
    with open(CONFIG_PATH, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Run the monitor
    # Note: eBPF monitoring requires sudo
    monitor_script = Path(__file__).parent / "monitor_v3.py"
    
    try:
        print(f"  [Running Monitor for {model_name}...]")
        # We use a subprocess to run the actual collector
        subprocess.run(
            ["sudo", "python3", str(monitor_script)],
            check=True,
            env={**os.environ, "PROMPT_LIMIT": str(prompt_limit)}
        )
        
        # Organize results
        model_tag = model_name.replace(":", "_")
        target_dir = RESULTS_DIR / model_tag
        target_dir.mkdir(exist_ok=True)
        
        # Move collected data to model-specific folder
        # (Assuming monitor_v3.py saves to BASE_DIR/data)
        data_dir = BASE_DIR / "data"
        if data_dir.exists():
            import shutil
            shutil.move(str(data_dir), str(target_dir / "data"))
            print(f"  ✓ Data for {model_name} moved to {target_dir}")
            
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error running monitor: {e}")
    except Exception as e:
        print(f"  ✗ Unexpected error: {e}")

def main():
    print("="*70)
    print("PHASE 7: CROSS-MODEL GENERALIZABILITY TEST")
    print("="*70)
    
    if os.geteuid() != 0:
        print("⚠ WARNING: This script triggers eBPF monitoring which requires root.")
        print("Please run with: sudo python3 phase7_cross_model_validation.py")
    
    for model in MODELS:
        model_name = model['name']
        
        # 1. Pull model
        print(f"\nChecking model: {model_name}")
        subprocess.run(["ollama", "pull", model_name], check=True)
        
        # 2. Run experiment
        # For demonstration purposes, we run a short batch
        run_model_experiment(model_name, prompt_limit=20)
        
        print(f"✓ Completed {model_name}")
        time.sleep(10) # Cooling down

    print("\n" + "="*70)
    print(f"Cross-model experiment finished. Results in {RESULTS_DIR}")

if __name__ == "__main__":
    main()
