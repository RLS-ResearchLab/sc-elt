"""YAML configuration loading: a base file deep-merged with a stage file."""

import copy

import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_configs(default_cfg, stage_cfg):
    merged = copy.deepcopy(default_cfg)

    for key, value in stage_cfg.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged


def load_config(default_path, stage_path):
    default_cfg = load_yaml(default_path)
    stage_cfg = load_yaml(stage_path)
    return merge_configs(default_cfg, stage_cfg)
