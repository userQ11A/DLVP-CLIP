"""Versioned adapter checkpoints with explicit legacy-key migration."""
from pathlib import Path
import inspect
import torch

FORMAT_VERSION = 1


def load_checkpoint_file(path):
    """Read local checkpoints across old and new PyTorch versions."""
    kwargs = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only'] = True
    return torch.load(path, **kwargs)

def migrate_state_dict(state, expected_keys=None):
    converted, removed = {}, []
    for key, tensor in state.items():
        new_key = key.replace('clip_model.cossf.', 'clip_model.hfd.')
        new_key = new_key.replace('clip_model.linear.', 'clip_model.local_aggregation.')
        new_key = new_key.replace('clip_model.hfd.projf.', 'clip_model.hfd.input_projection.')
        new_key = new_key.replace('clip_model.hfd.fused.', 'clip_model.hfd.frequency_processor.')
        if new_key.startswith('clip_model.hfd.high_low_blocks.') and (expected_keys is None or new_key not in expected_keys):
            removed.append(key)
            continue
        if new_key in converted:
            raise ValueError(f'Duplicate checkpoint key after migration: {new_key}')
        converted[new_key] = tensor
    return converted, removed

def adapter_keys(model):
    prefixes = tuple('clip_model.' + name + '.' for name in model.learnable_parameter_list)
    return {key for key in model.state_dict() if key.startswith(prefixes)}

def load_checkpoint(model, path):
    checkpoint = load_checkpoint_file(path)
    if 'state_dict' in checkpoint:
        if checkpoint.get('format_version') != FORMAT_VERSION:
            raise ValueError('Unsupported checkpoint format version')
        state = checkpoint['state_dict']
        config = checkpoint.get('config', {})
        for name, value in config.items():
            actual = getattr(model.clip_model, name, None)
            if actual != value:
                raise ValueError(f'Checkpoint config mismatch for {name}: expected {value}, got {actual}')
    else:
        state = checkpoint
    expected = adapter_keys(model)
    state, removed = migrate_state_dict(state, expected_keys=expected)
    # These registered legacy blocks are not called by HFD.forward().
    # Earlier release checkpoints intentionally omitted them.
    optional_unused = {key for key in expected if key.startswith('clip_model.hfd.high_low_blocks.')}
    missing, unexpected = expected - state.keys(), state.keys() - expected
    required_missing = missing - optional_unused
    if required_missing or unexpected:
        raise ValueError(f'Adapter checkpoint mismatch. Missing: {sorted(required_missing)}; unexpected: {sorted(unexpected)}')
    target = model.state_dict()
    mismatches = [key for key in expected.intersection(state) if state[key].shape != target[key].shape]
    if mismatches:
        raise ValueError(f'Checkpoint tensor shape mismatch: {mismatches}')
    # Frozen CLIP weights come from OpenAI and are intentionally absent.
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or (expected - optional_unused).intersection(result.missing_keys):
        raise RuntimeError(f'Failed to load adapter weights: {result}')
    return {'loaded_tensors': len(state), 'removed_unused_tensors': removed,
            'missing_unused_tensors': sorted(missing.intersection(optional_unused))}

def save_checkpoint(model, path):
    keys = adapter_keys(model)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items() if key in keys}
    config = {name: getattr(model.clip_model, name) for name in
              ('prompting_length', 'prompting_depth', 'prompting_branch', 'prompting_type', 'image_size', 'use_hsf')}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'format_version': FORMAT_VERSION, 'config': config, 'state_dict': state}, path)
