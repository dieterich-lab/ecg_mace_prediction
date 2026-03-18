import torch
import os

ckpt_path = "/home/shegde/ecg_mace/ckpts/mimic_iv_ecg_finetuned.pt"
new_ckpt_path = "/home/shegde/ecg_mace/ckpts/mimic_iv_ecg_finetuned_fixed.pt"

print(f"Loading {ckpt_path}...")
state = torch.load(ckpt_path, map_location="cpu")

# 1. Fix the model_path recursion issue
if "cfg" in state and state["cfg"] is not None:
    print("Found 'cfg' in state.")
    if "model" in state["cfg"]:
        print(f"Current model_path: {state['cfg']['model'].get('model_path', 'Not Set')}")
        state["cfg"]["model"]["model_path"] = None
        print("Set model_path to None.")

if "args" in state and state["args"] is not None:
    print("Found 'args' in state.")
    if hasattr(state["args"], "model_path"):
        print(f"Current args.model_path: {state['args'].model_path}")
        state["args"].model_path = None
        print("Set args.model_path to None.")

# 2. Fix the shape mismatch for 'proj' layer
# The target model has num_labels=1, so proj.weight should be [1, 768]
if "model" in state:
    model_state = state["model"]
    if "proj.weight" in model_state:
        old_shape = model_state["proj.weight"].shape
        print(f"Found proj.weight with shape: {old_shape}")
        
        # Create new random weights for the binary classification head
        # We use the same dtype and device
        dtype = model_state["proj.weight"].dtype
        device = model_state["proj.weight"].device
        
        new_weight = torch.randn(1, old_shape[1], dtype=dtype, device=device) * 0.01
        new_bias = torch.zeros(1, dtype=dtype, device=device)
        
        model_state["proj.weight"] = new_weight
        model_state["proj.bias"] = new_bias
        print(f"Replaced proj.weight with shape: {new_weight.shape}")
    else:
        print("proj.weight not found in model state dict.")

print(f"Saving to {new_ckpt_path}...")
torch.save(state, new_ckpt_path)
print("Done.")
