import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
from easydict import EasyDict as edict

from genrecon import datasets, trainers
from genrecon.utils.dist_utils import setup_dist
from genrecon.utils.model_wrapper_utils import build_single_model


MAX_UINT32_SEED = 2**32 - 1
_MISC_CHECKPOINT_RE = re.compile(r"^misc_step([0-9]+)\.pt$")


def _config_value(config, key, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _ema_rates(config):
    trainer = _config_value(config, "trainer", {})
    trainer_args = _config_value(trainer, "args", {})
    value = _config_value(trainer_args, "ema_rate", 0.9999)
    if value is None:
        return ()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (value,)
    return tuple(value)


def checkpoint_required_files(config, step):
    models = _config_value(config, "models", {})
    paths = [f"misc_step{step:07d}.pt"]
    for name in models.keys():
        paths.append(f"{name}_step{step:07d}.pt")
        for ema_rate in _ema_rates(config):
            paths.append(f"{name}_ema{ema_rate}_step{step:07d}.pt")
    return tuple(paths)


def checkpoint_artifact_patterns(config):
    models = _config_value(config, "models", {})
    patterns = [_MISC_CHECKPOINT_RE]
    for name in models.keys():
        escaped_name = re.escape(name)
        patterns.append(re.compile(rf"^{escaped_name}_step([0-9]+)\.pt$"))
        for ema_rate in _ema_rates(config):
            patterns.append(re.compile(rf"^{escaped_name}_ema{re.escape(str(ema_rate))}_step([0-9]+)\.pt$"))
    return tuple(patterns)


def checkpoint_inventory(config, load_dir):
    """Return recognized artifact steps and steps with every BasicTrainer artifact."""
    ckpt_dir = Path(load_dir) / "ckpts"
    if not ckpt_dir.is_dir():
        return {"all_steps": (), "complete_steps": (), "has_any": False}
    patterns = checkpoint_artifact_patterns(config)
    recognized_steps = set()
    for entry in ckpt_dir.iterdir():
        if not entry.is_file():
            continue
        if any((match := pattern.fullmatch(entry.name)) for pattern in patterns):
            recognized_steps.add(int(match.group(1)))
    all_steps = sorted(recognized_steps)
    complete_steps = tuple(
        step
        for step in all_steps
        if all((ckpt_dir / name).is_file() for name in checkpoint_required_files(config, step))
    )
    return {"all_steps": tuple(all_steps), "complete_steps": complete_steps, "has_any": bool(all_steps)}


def find_complete_checkpoint_step(config, load_dir=None):
    if load_dir is None:
        load_dir = _config_value(config, "load_dir", "")
    inventory = checkpoint_inventory(config, load_dir)
    return max(inventory["complete_steps"]) if inventory["complete_steps"] else None


def find_ckpt(cfg):
    # Load only a complete checkpoint matching BasicTrainer.save().
    cfg["load_ckpt"] = None
    if cfg.load_dir != "":
        if cfg.ckpt == "latest":
            cfg.load_ckpt = find_complete_checkpoint_step(cfg)
        elif cfg.ckpt == "none":
            cfg.load_ckpt = None
        else:
            step = int(cfg.ckpt)
            if step not in checkpoint_inventory(cfg, cfg.load_dir)["complete_steps"]:
                raise ValueError(f"checkpoint step {step} is incomplete or missing required artifacts")
            cfg.load_ckpt = step
    return cfg


def _validate_seed(value):
    if type(value) is not int or not 0 <= value <= MAX_UINT32_SEED:
        raise ValueError(f"seed must be an integer in [0, {MAX_UINT32_SEED}]")
    return value


def validate_seed_range(base_seed, max_rank):
    base_seed = _validate_seed(base_seed)
    if type(max_rank) is not int or max_rank < 0:
        raise ValueError("max rank must be a non-negative integer")
    if base_seed + max_rank > MAX_UINT32_SEED:
        raise ValueError("seed plus rank exceeds uint32 range")
    return base_seed


def setup_rng(rank, base_seed=0):
    base_seed = validate_seed_range(base_seed, rank)
    seed = base_seed + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_model_summary(model):
    model_summary = "Parameters:\n"
    model_summary += "=" * 128 + "\n"
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f"{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n"
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += "\n"
    model_summary += f"Number of parameters: {num_params}\n"
    model_summary += f"Number of trainable parameters: {num_trainable_params}\n"
    return model_summary


def main(local_rank, cfg):
    # Set up distributed training
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    # Seed rngs
    validate_seed_range(getattr(cfg, "seed", 0), max(world_size - 1, 0))
    setup_rng(rank, base_seed=getattr(cfg, "seed", 0))

    # Load data
    train_dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **cfg.dataset.args)
    val_dataset = None
    if cfg.val_data_dir is not None:
        val_dataset = getattr(datasets, cfg.dataset.name)(cfg.val_data_dir, **cfg.dataset.args)

    # Build model
    model_dict = {name: build_single_model(model_cfg).cuda() for name, model_cfg in cfg.models.items()}

    # Model summary
    if rank == 0:
        for name, backbone in model_dict.items():
            model_summary = get_model_summary(backbone)
            print(f"\n\nBackbone: {name}\n" + model_summary)
            with open(os.path.join(cfg.output_dir, f"{name}_model_summary.txt"), "w") as fp:
                print(model_summary, file=fp)

    # Build trainer
    trainer = getattr(trainers, cfg.trainer.name)(
        model_dict,
        train_dataset,
        val_dataset=val_dataset,
        **cfg.trainer.args,
        output_dir=cfg.output_dir,
        load_dir=cfg.load_dir,
        step=cfg.load_ckpt,
    )

    # Train
    if not cfg.tryrun:
        if cfg.profile:
            trainer.profile()
        else:
            trainer.run()


if __name__ == "__main__":
    # Arguments and config
    parser = argparse.ArgumentParser()
    ## config
    parser.add_argument("--config", type=str, required=True, help="Experiment config file")
    ## io and resume
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--load_dir", type=str, default="", help="Load directory, default to output_dir")
    parser.add_argument(
        "--ckpt", type=str, default="latest", help="Checkpoint step to resume training, default to latest"
    )
    parser.add_argument("--data_dir", type=str, default="./data/", help="Data directory")
    parser.add_argument("--val_data_dir", type=str, default=None, help="Validation data directory")
    parser.add_argument("--auto_retry", type=int, default=3, help="Number of retries on error")
    parser.add_argument("--max_steps", type=int, default=None, help="Override trainer.args.max_steps from the config")
    ## dubug
    parser.add_argument("--tryrun", action="store_true", help="Try run without training")
    parser.add_argument("--profile", action="store_true", help="Profile training")
    ## multi-node and multi-gpu
    parser.add_argument("--num_nodes", type=int, default=1, help="Number of nodes")
    parser.add_argument("--node_rank", type=int, default=0, help="Node rank")
    parser.add_argument("--num_gpus", type=int, default=-1, help="Number of GPUs per node, default to all")
    parser.add_argument("--master_addr", type=str, default="localhost", help="Master address for distributed training")
    parser.add_argument("--master_port", type=str, default="12345", help="Port for distributed training")
    opt = parser.parse_args()
    opt.load_dir = opt.load_dir if opt.load_dir != "" else opt.output_dir
    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus
    ## Load config
    config = json.load(open(opt.config, "r"))
    ## Apply CLI overrides to config
    if opt.max_steps is not None:
        print(f"[override] trainer.args.max_steps: {config['trainer']['args'].get('max_steps')} -> {opt.max_steps}")
        config["trainer"]["args"]["max_steps"] = opt.max_steps
    ## Combine arguments and config
    cfg = edict()
    cfg.update(opt.__dict__)
    cfg.update(config)
    print("\n\nConfig:")
    print("=" * 80)
    print(json.dumps(cfg.__dict__, indent=4))

    # Prepare output directory
    if cfg.node_rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)
        ## Save command and config
        with open(os.path.join(cfg.output_dir, "command.txt"), "w") as fp:
            print(" ".join(["python"] + sys.argv), file=fp)
        with open(os.path.join(cfg.output_dir, "config.json"), "w") as fp:
            json.dump(config, fp, indent=4)

    # Run
    if cfg.auto_retry == 0:
        cfg = find_ckpt(cfg)
        if cfg.num_gpus > 1:
            mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
        else:
            main(0, cfg)
    else:
        for rty in range(cfg.auto_retry):
            try:
                cfg = find_ckpt(cfg)
                if cfg.num_gpus > 1:
                    mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
                else:
                    main(0, cfg)
                break
            except Exception as e:
                print(f"Error: {e}")
                print(f"Retrying ({rty + 1}/{cfg.auto_retry})...")
