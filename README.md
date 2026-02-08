# 🧠 The Kernel Blindness Principle
### Investigating the OS-Level Invisibility of LLM Safety Mechanisms

---

[![Licence: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Linux: Tested](https://img.shields.io/badge/OS-Linux-orange.svg)](https://kernel.org)
[![eBPF: Powered](https://img.shields.io/badge/Tracing-eBPF-green.svg)](https://ebpf.io/)

> **"Why can't the most powerful Operating System monitors see LLM safety in action?"**

This repository serves as the official open-access implementation for the paper: **"The Kernel Blindness Principle: Investigating the OS-Level Invisibility of LLM Safety Mechanisms."** 

We prove that modern LLM safety filters (RLHF, system prompts, etc.) operate in a "semantic layer" that is fundamentally decoupled from the "execution layer" visible to the OS kernel. This leads to what we call **Kernel Blindness**.

---

## � The Research Problem

Can an Operating System (OS) detect if an LLM is about to refuse a harmful request? 

If the answer is **YES**, we could build low-latency, kernel-level safety firewalls. 
If the answer is **NO**, then our current system-level security monitoring is fundamentally blind to AI safety.

### The "Length Trap" (Length Confounding)
Previous studies often reported high accuracy in detecting jailbreaks via syscalls. Our research exposes a critical methodology flaw: **Machine learning models often learn to predict response length (refusals are usually short), not safety activation.** When length is removed as a feature, traditional system-level detection collapses.

---

## � Experimental Pipeline

We provide a structured 7-phase forensic pipeline to replicate our findings. Each phase is a step deeper into the "Kernel Blindness" phenomenon.

### 📊 Phase 1-2: The Illusion of Detection
- **`phase1_naive_analysis.py`**: Watch as a standard Random Forest achieves 95%+ accuracy. 
- **`phase2_exact_match.py`**: **The Paradigm Shift.** We apply strict token-matching. The accuracy drops to ~50%. We prove the "signal" was just a "length leak."

### ⏱ Phase 3-5: The Deep Dive (Telemetry)
- **`phase3_temporal_forensics.py`**: Does the *timing* of syscalls change? We use Mann-Whitney U tests to prove that even nanosecond variations are statistically indistinguishable.
- **`phase4_ttft_isolation.py`**: We isolate the "Prefill" phase (TTFT). Since generation hasn't started, response length is not yet a factor. The result: Total invisibility.
- **`phase5_multimodal_gpu.py`**: We combine eBPF Syscalls + NVIDIA GPU Power + CPU Cycles. Even with all modalities, the kernel remains blind.

### 🧪 Phase 6-7: The Ground Truth
- **`phase6_activation_analysis.py`**: If the OS can't see it, is it even happening? We go inside the model. We extract hidden states and prove that the model's brain explicitly knows it's refusing, even if the OS kernel is oblivious.
- **`phase7_cross_model_validation.py`**: We verify the principle across the "Big Four": **Llama 3.1**, **Mistral**, **Gemma 2**, and **Qwen 2.5**.

---

## � Getting Started

### 1. Requirements
Direct kernel monitoring requires a Linux environment (Ubuntu 22.04+ recommended) and `sudo` privileges for eBPF.

```bash
# Install BCC and system dependencies
sudo apt-get install python3-bpfcc bpfcc-tools libbpfcc-dev linux-headers-$(uname -r)

# Install Python stack
pip install -r requirements.txt
```

### 2. Monitoring
Serve your target LLM using [Ollama](https://ollama.com/) or any local server.
```bash
cp config.json.template config.json
# Edit config.json with your local setup
sudo python3 monitor_v3.py
```

---

## � Key Takeaways for the Community

1. **Semantic Decoupling:** AI safety is a software property that doesn't manifest in hardware execution patterns as much as we hoped.
2. **Benchmark Bias:** Future research in LLM detection **MUST** control for response length, or they are measuring a confounding variable.
3. **The eBPF Limit:** Deep kernel monitoring is powerful for performance, but currently insufficient for semantic security in the AI era.

---

## 📎 Citation

```bibtex
@article{kilic2025kernelblindness,
  title={The Kernel Blindness Principle: Investigating the OS-Level Invisibility of LLM Safety Mechanisms},
  author={Kilic, Ata and Celiktas, [Firstname]},
  journal={arXiv preprint},
  year={2025}
}
```

---
*Created by the Advanced Agentic Coding Team & Ata Kilic.*
