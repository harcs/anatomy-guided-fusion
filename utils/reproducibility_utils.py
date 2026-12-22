"""Explicit random seeding and reproducible DataLoader generators."""
import random
import numpy as np
import torch

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def make_loader_generator(seed, fold_idx, split_name, validation_offset=10_000):
    generator = torch.Generator()
    split_offset = 0 if split_name == "train" else validation_offset if split_name == "val" else 10_000
    generator.manual_seed(seed + split_offset + fold_idx)
    return generator

def reproduce_rng_state(initialisation_dir, fold_idx, train_loader, val_loader, test_loader, seed, *, model=None, weights_suffix="standard_initial", ignored_weight_prefixes=(), training_device=None):
    """
    The RNG by this function overrides the RNG set by the seed_everything() function. This is done because after refactoring the code,
    the change in RNG caused some fluctuations in the results, so this is done to exactly reproduce the reported results in the paper
    """

    # Validate the saved RNG state before restoring weights and random generators.
    rng_state = torch.load(initialisation_dir / f"fold_{fold_idx}_rng_state.pth", map_location="cpu", weights_only=False)
    if rng_state["fold_idx"] != fold_idx or rng_state["seed"] != seed:
        raise ValueError("Initialization RNG checkpoint does not match this fold/seed.")
    
    cuda_states = rng_state["cuda"]

    if len(cuda_states) != torch.cuda.device_count():
        raise ValueError("Use the same visible CUDA devices as the backup run.")

    target_device = torch.device(training_device) if training_device is not None else None
    if target_device is not None and target_device.type == "cuda" and not cuda_states:
        raise ValueError("The checkpoint has no saved GPU 0 RNG state to restore.")

    # ===
    # Load in the init states to reproduce the RNG for the reported runs
    # ===
    if model is not None:
        initial_weights_path = initialisation_dir / f"fold_{fold_idx}_{weights_suffix}.pth"
        initial_state = torch.load(initial_weights_path, map_location="cpu", weights_only=True)

        initial_state = {
            key: value for key, value in initial_state.items()
            if not key.startswith(ignored_weight_prefixes)
        }

        # Check that all keys are valid
        expected_keys = {key for key in model.state_dict() if not key.startswith("backbone.")}
        if set(initial_state) != expected_keys:
            raise ValueError(f"Initialization checkpoint must contain exactly the non-backbone weights: {initial_weights_path}")
        model.load_state_dict(initial_state, strict=False)
        print(f"Loaded fold {fold_idx} new-module weights from {initial_weights_path}")

    # Set the RNG state for all dataloaders
    for name, loader in (("train", train_loader), ("test", test_loader), ("val", val_loader)):
        if loader is not None:
            loader.generator.set_state(rng_state["loader_generators"][name])

    # Set the RNGs for the packages
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)
        if target_device is not None and target_device.type == "cuda":
            torch.cuda.set_rng_state(cuda_states[0], device=target_device)
            print(f"Restored saved GPU 0 RNG state onto training device {target_device}")
