# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preserve loaded MTP modules in checkpoints without training or executing them."""

import inspect
from typing import Any

import torch


def validate_frozen_mtp_config(config: Any) -> None:
    """Validate the preservation mode while retaining the original MTP architecture."""
    if not getattr(config.train, "freeze_mtp", False):
        return
    if (getattr(config.model, "mtp_num_layers", 0) or 0) <= 0:
        raise ValueError("train.freeze_mtp=True requires model.mtp_num_layers > 0 to preserve its weights.")
    if getattr(config.model, "freeze_base_model_for_mtp", False):
        raise ValueError("train.freeze_mtp cannot be combined with model.freeze_base_model_for_mtp.")
    if getattr(config.model, "overlap_moe_expert_parallel_comm", False):
        raise ValueError("train.freeze_mtp does not support expert-parallel overlap schedule plans.")
    # The forward branch is bypassed too. Zero scaling alone would still execute MTP.
    config.model.mtp_loss_scaling_factor = 0.0


def freeze_mtp_parameters(model: list[torch.nn.Module]) -> list[torch.nn.Module]:
    """Freeze dedicated MTP parameters before DDP/optimizer construction.

    Modules remain registered for checkpoint save/load. Parameters shared with the
    main model (e.g. embeddings or the LM output head) retain their trainability.
    Pipeline stages without an MTP block are valid and need no parameter changes.
    """
    for chunk in model:
        core = chunk
        while isinstance(getattr(core, "module", None), torch.nn.Module):
            core = core.module
        if "compute_mtp_loss" not in inspect.signature(core.forward).parameters:
            raise ValueError(
                "train.freeze_mtp requires a model forward with compute_mtp_loss support; "
                "use the HybridModel version bundled with this repository."
            )
        mtp = getattr(core, "mtp", None)
        if mtp is None:
            continue
        if not isinstance(mtp, torch.nn.Module):
            raise ValueError("Expected model.mtp to be a registered torch module.")

        # remove_duplicate=False also exposes aliases shared across the two trees.
        main_parameter_ids = {
            id(parameter)
            for name, parameter in core.named_parameters(remove_duplicate=False)
            if not name.startswith("mtp.")
        }
        for parameter in mtp.parameters():
            if id(parameter) not in main_parameter_ids:
                parameter.requires_grad_(False)

        main_module_ids = {
            id(module)
            for name, module in core.named_modules(remove_duplicate=False)
            if name != "mtp" and not name.startswith("mtp.")
        }
        for module in mtp.modules():
            if id(module) not in main_module_ids and getattr(module, "expert_bias", None) is not None:
                # Auxiliary-loss-free router bias updates happen outside the optimizer.
                module.frozen_expert_bias = True
    return model
