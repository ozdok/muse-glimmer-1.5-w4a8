# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Derived from vLLM's humming quantization layer and lulakien/muse-glimmer-1.5-30b-rtx3090
# (commit e3e26fd8eae6a920f77ea10eb5de5157c9ed8edf, Apache-2.0).
# Modified: clones raw source_tensors before in-place humming transform, adds shape assertions,
# precomputes contiguous FP32 correction matrix (v8), and adds MUSE_W4A8_BACKEND=et/v8 support.
from collections.abc import Callable
from math import gcd
from typing import TYPE_CHECKING, Any

import regex as re
import torch

import vllm.utils.humming as _hm
from vllm import envs
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    check_and_fallback_input_schema,
    convert_to_humming_moe_kernel_format,
    get_humming_linear_compute_config,
    get_humming_moe_quant_config,
    humming_update_schema_hadamard_block_size,
    input_schema_to_quant_key,
    make_humming_moe_kernel,
    resolve_humming_layer_config,
    select_humming_moe_experts,
    weight_schema_to_quant_key,
)
from vllm.model_executor.layers.quantization.utils.humming.linear import (
    get_live_param,
    kernel_parameters,
    replace_layer_parameters,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from vllm.model_executor.utils import set_weight_attrs

# [w4a8] opt-in INT8-activation prefill (Meta's trained W4A8 semantics) for large eager batches; see
# patches/w4a8/muse_w4a8.py. MUSE_W4A8_PREFILL=1 enables it, MUSE_W4A8_MIN_M is the smallest row count per GEMM
# call, MUSE_W4A8_ZP=int|none selects the in-kernel integer zero point (or uint4 offset 8 + larger correction).
import os as _os  # noqa: E402

from vllm.logger import init_logger  # noqa: E402

_w4a8_logger = init_logger(__name__)
_W4A8 = _os.environ.get("MUSE_W4A8_PREFILL", "0") == "1"
_W4A8_BACKEND = _os.environ.get("MUSE_W4A8_BACKEND", "et")  # "et" (ExecuTorch Triton, fastest) | "v8" (zero extra copy, precomputed corr)
_W4A8_FUSED_GATE_UP = _os.environ.get("MUSE_W4A8_FUSED_GATE_UP", "1") == "1"
_W4A8_PRECOMP_CORR = _os.environ.get("MUSE_W4A8_PRECOMP_CORR", "1") == "1"
_W4A8_MIN_M = int(_os.environ.get("MUSE_W4A8_MIN_M", "512"))
_W4A8_INT_ZP = _os.environ.get("MUSE_W4A8_ZP", "int") == "int"
# row-parallel inputs (o_proj, down_proj) are TP-sharded along K: "shard" = per-token scale over the local shard
# (finer than Meta's), "global" = all-reduce(max) of the row maxima across TP ranks (Meta's per-token scale exactly)
_W4A8_ROWPAR = _os.environ.get("MUSE_W4A8_ROWPAR_SCALE", "shard")
_W4A8_SKIP = tuple(x for x in _os.environ.get("MUSE_W4A8_SKIP", "").split(",") if x)  # prefix substrings
_W4A8_STATS = {"layers": 0, "calls": 0, "rows": 0}

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper
    from vllm.utils.humming import (
        BaseInputSchema,
        BaseWeightSchema,
        HummingInputSchema,
        HummingWeightSchema,
    )


def prepare_param(tensor, name, extra_attrs):
    extra_attrs = extra_attrs.copy()
    scale_type = extra_attrs.pop("scale_type", None)
    param_cls_name_map = {
        "block": BlockQuantScaleParameter,
        "tensor": PerTensorScaleParameter,
        "group": GroupQuantScaleParameter,
        "channel": ChannelQuantScaleParameter,
        "input_scale": PerTensorScaleParameter,
    }

    param_cls: type[BasevLLMParameter]
    if "packed_dim" in extra_attrs:
        param_cls = PackedvLLMParameter
    elif scale_type in param_cls_name_map:
        param_cls = param_cls_name_map[scale_type]
    elif "output_dim" in extra_attrs and "input_dim" in extra_attrs:
        param_cls = ModelWeightParameter
    elif "input_dim" in extra_attrs:
        param_cls = RowvLLMParameter
    elif "output_dim" in extra_attrs:
        param_cls = ChannelQuantScaleParameter
    else:
        param_cls = BasevLLMParameter

    kwargs_keys = [
        "input_dim",
        "output_dim",
        "packed_dim",
        "packed_factor",
        "weight_loader",
    ]
    cls_kwargs = {}
    for key in extra_attrs.copy():
        if key in kwargs_keys:
            cls_kwargs[key] = extra_attrs.pop(key)

    param = param_cls(data=tensor, **cls_kwargs)
    set_weight_attrs(param, extra_attrs)

    param.param_name = name
    param.ignore_warning = True
    if scale_type in ["tensor", "input_scale"]:
        param.needs_scalar_to_array = True

    return param


def prepare_moe_param(tensor: torch.Tensor, name: str, extra_attrs: dict[str, Any]):
    param = torch.nn.Parameter(tensor, requires_grad=False)
    if "scale_type" in extra_attrs:
        extra_attrs["quant_method"] = extra_attrs["scale_type"]

    if "input_dim" in extra_attrs and "output_dim" in extra_attrs:
        input_dim = extra_attrs["input_dim"]
        output_dim = extra_attrs["output_dim"]
        extra_attrs["is_transposed"] = input_dim < output_dim

    set_weight_attrs(param, extra_attrs)
    param.param_name = name
    return param


def compressed_tensors_get_config(config: dict[str, Any], key: str):
    assert key in ["weights", "input_activations"]
    target_group_config = None
    for group_config in config["config_groups"].values():
        if "Linear" in group_config["targets"]:
            if "weights" not in group_config:
                return None
            if key not in group_config or group_config[key] is None:
                return None
            target_group_config = group_config[key].copy()
            break

    if target_group_config is None:
        return None
    target_group_config["quant_method"] = config["quant_method"]
    if config["quant_method"] == "compressed-tensors":
        target_group_config["format"] = config["format"]
    elif config["quant_method"] == "modelopt":
        target_group_config["quant_algo"] = config["quant_algo"]
    return target_group_config


class HummingConfig(QuantizationConfig):
    packed_modules_mapping: dict[str, list[str]] = {}

    def __init__(self, full_config: dict[str, Any] | None = None):
        self.full_config: dict[str, Any] = full_config or {}

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "humming"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HummingConfig":
        return cls(full_config=config)

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ) -> QuantizationMethods | None:
        if user_quant == "humming" and hf_config is not None:
            model_type = hf_config.model_type
            quant_method = hf_quant_cfg.get("quant_method", None)
            if model_type == "gpt_oss" and quant_method == "mxfp4":
                msg = (
                    "For gpt-oss model, use '--moe-backend humming' "
                    "instead of '--quantization humming'."
                )
                raise ValueError(msg)
        return "humming" if user_quant == "humming" else None

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        self.hf_to_vllm_mapper = hf_to_vllm_mapper

    def is_layer_skipped(self, config: dict[str, Any], prefix: str):
        keys = ["ignored_layers", "ignore", "modules_to_not_convert"]
        ignored_layers = self.get_from_keys_or(config, keys, []) or []
        if hasattr(self, "hf_to_vllm_mapper"):
            ignored_layers = self.hf_to_vllm_mapper.apply_list(ignored_layers)

        for module_name in ignored_layers:
            # compressed-tensors style entries may be regex patterns prefixed
            # with "re:" (e.g. "re:vision_tower.*"). These must be regex-matched;
            # plain substring matching never matches the literal "re:..." string,
            # so ignored layers get silently quantized. Non-"re:" entries keep the
            # existing substring behavior (e.g. bitsandbytes modules_to_not_convert).
            if module_name.startswith("re:"):
                if re.match(module_name[3:], prefix):
                    return True
            elif module_name in prefix:
                return True
        if "lm_head" in prefix and not config.get("lm_head_quantized", False):
            return True  # [lmhead4] a checkpoint with lm_head_quantized=true keeps its packed lm_head

        for regex in config.get("dynamic", {}):
            if regex[:1] != "-":
                continue
            if re.match(regex[2:], prefix):
                return True

        return False

    def get_layer_weight_schema(self, config: dict[str, Any], prefix: str):
        if self.is_layer_skipped(config, prefix):
            return None

        if config["quant_method"] in ["compressed-tensors", "modelopt"]:
            group_config = compressed_tensors_get_config(config, "weights")
            if group_config is None:
                return None
            config = group_config

        layer_config = resolve_humming_layer_config(config, prefix)

        if "quant_method" in layer_config:
            return _hm.BaseWeightSchema.from_config(layer_config)
        return None

    def get_layer_input_config(self, config: dict[str, Any], prefix: str):
        if self.is_layer_skipped(config, prefix):
            return None
        if config["quant_method"] in ["compressed-tensors", "modelopt"]:
            group_config = compressed_tensors_get_config(config, "input_activations")
            if group_config is None:
                return None
            config = group_config

        config = resolve_humming_layer_config(config, prefix)
        if config.get("quant_method", None) in _hm.BaseInputSchema.INPUT_SCHEMA_MAP:
            return config
        return None

    def get_quant_config_for_layer(
        self, prefix: str, layer_type: str
    ) -> "HummingLayerQuantizationConfig | None":
        weight_schema: BaseWeightSchema | None = None
        force_weight_schema: HummingWeightSchema | None = None

        if self.full_config:
            weight_schema = self.get_layer_weight_schema(self.full_config, prefix)

        is_online_quant = False
        online_quant_config = envs.VLLM_HUMMING_ONLINE_QUANT_CONFIG or {}
        if not self.full_config or online_quant_config.get("force_requant", False):
            online_quant_config["quant_method"] = "humming"
            schema = self.get_layer_weight_schema(online_quant_config, prefix)
            if not self.full_config:
                weight_schema = schema
                is_online_quant = True
            else:
                force_weight_schema = schema

        if weight_schema is not None:
            input_schema = None
            force_input_schema = None
            allow_input_schema_fallback = True

            if self.full_config:
                input_config = self.get_layer_input_config(self.full_config, prefix)
                if input_config is not None:
                    allow_input_schema_fallback = input_config.pop(
                        "allow_fallback", True
                    )
                    input_schema = _hm.BaseInputSchema.from_config(input_config)

            if envs.VLLM_HUMMING_INPUT_QUANT_CONFIG:
                quant_config = envs.VLLM_HUMMING_INPUT_QUANT_CONFIG.copy()
                quant_config["quant_method"] = "humming"
                input_config = self.get_layer_input_config(quant_config, prefix)
                if input_config is not None:
                    allow_input_schema_fallback = input_config.pop(
                        "allow_fallback", False
                    )
                    force_input_schema = _hm.BaseInputSchema.from_config(input_config)
                if input_schema is None:
                    input_schema = force_input_schema

            if force_weight_schema is not None and force_input_schema is None:
                force_input_schema = _hm.HummingInputSchema()

            return HummingLayerQuantizationConfig(
                weight_schema=weight_schema,
                input_schema=input_schema,
                force_weight_schema=force_weight_schema,
                force_input_schema=force_input_schema,
                is_online_quant=is_online_quant,
                allow_input_schema_fallback=allow_input_schema_fallback,
            )
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        layer_type = "other"
        if isinstance(layer, RoutedExperts):
            layer_type = "moe"
        elif isinstance(layer, LinearBase):
            layer_type = "linear"

        quant_config = self.get_quant_config_for_layer(prefix, layer_type)
        if quant_config is None:
            if isinstance(layer, RoutedExperts):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            elif isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
        elif isinstance(layer, LinearBase):
            input_size = layer.input_size
            partition_size = getattr(layer, "input_size_per_partition", input_size)
            is_online_quant = quant_config.is_online_quant
            if is_online_quant and (input_size % 32 != 0 or partition_size % 32 != 0):
                return UnquantizedLinearMethod()
            method = HummingLinearMethod(quant_config)
            # [w4a8] only the target model's decoder linears (Meta trained its INT4 for INT8 activations; the
            # DFlash-2 assistant was trained W4A16 and keeps it)
            method._w4a8_prefix = prefix
            method._w4a8_ok = (_W4A8 and "assistant" not in str(self.full_config.get("source", ""))
                               and not any(x in prefix for x in _W4A8_SKIP))
            return method
        elif isinstance(layer, RoutedExperts):
            return HummingMoEMethod(quant_config, layer.moe_config)
        else:
            # [lmhead4] quantized lm_head: ParallelLMHead is not a LinearBase; the logits processor calls
            # lm_head.quant_method.apply(lm_head, hidden_states)
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead, VocabParallelEmbedding)
            if isinstance(layer, ParallelLMHead):
                return HummingLinearMethod(quant_config)
            # [embed4] INT4 embedding table (Meta's trained codes), dequantized per looked-up row
            if isinstance(layer, VocabParallelEmbedding) and self.full_config.get("embed_quantized", False):
                return Int4EmbeddingMethod(int(self.full_config.get("group_size", 256)))
        return None


class HummingLayerQuantizationConfig(HummingConfig):
    def __init__(
        self,
        weight_schema: "BaseWeightSchema",
        input_schema: "BaseInputSchema | None" = None,
        force_weight_schema: "HummingWeightSchema | None" = None,
        force_input_schema: "HummingInputSchema | None" = None,
        is_online_quant: bool = False,
        allow_input_schema_fallback: bool = True,
    ):
        self.weight_schema = weight_schema
        if input_schema is None:
            input_schema = _hm.HummingInputSchema()
        self.input_schema = input_schema
        self.force_weight_schema = force_weight_schema
        self.force_input_schema = force_input_schema
        self.is_online_quant = is_online_quant
        self.allow_input_schema_fallback = allow_input_schema_fallback

    @classmethod
    def from_config(cls, config):
        weight_schema = _hm.BaseWeightSchema.from_config(config)
        return cls(weight_schema)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        raise NotImplementedError


class HummingLinearMethod(LinearMethodBase):
    def __init__(self, quant_config: HummingLayerQuantizationConfig):
        self.quant_config = quant_config
        self.weight_schema = quant_config.weight_schema
        self.input_schema = quant_config.input_schema
        self.force_weight_schema = quant_config.force_weight_schema
        self.force_input_schema = quant_config.force_input_schema
        self.is_online_quant = self.quant_config.is_online_quant

    def prepare_weight_loader(self, layer: torch.nn.Module, weight_loader: Callable):
        def new_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            shard_id: str | int | None = None,
        ):
            name = param.param_name
            float_dtypes = [torch.float16, torch.bfloat16, torch.float32]
            is_unquantized = name == "weight" and loaded_weight.dtype in float_dtypes
            if is_unquantized and self.is_online_quant:
                # online quant (fp16/bf16 -> quant_type)
                assert isinstance(self.weight_schema, _hm.HummingWeightSchema)
                tensors = self.weight_schema.quant_tensor(
                    loaded_weight.to(param.device),
                    self.weight_schema,
                    layer.param_dtype,
                )

                for key, tensor in tensors.items():
                    if tensor is None or tensor.nelement() == 0:
                        continue
                    param = getattr(layer, key)
                    param.weight_loader(param, tensor, shard_id)

                return None
            elif is_unquantized and not self.is_online_quant:
                # fallback to unquantized linear
                # some model skip some layer when quantizing model, but
                # don't mark the layer as unquantized.
                if not layer.is_fallback:
                    layer.is_fallback = True
                    for name, _ in list(layer.named_parameters()):
                        if name != "bias":
                            delattr(layer, name)
                    self.__class__ = UnquantizedLinearMethod  # type: ignore
                    tensor = torch.empty(
                        (
                            layer.output_partition_sizes_sum,
                            layer.input_size_per_partition,
                        ),
                        dtype=layer.param_dtype,
                        device=param.device,
                    )
                    extra_weight_attrs = layer.extra_weight_attrs.copy()
                    orig_weight_loader = extra_weight_attrs.pop("weight_loader")
                    layer.weight = ModelWeightParameter(
                        data=tensor,
                        input_dim=1,
                        output_dim=0,
                        weight_loader=orig_weight_loader,
                    )
                    layer.weight.tp_size = layer.tp_size
                    layer.weight.tp_rank = layer.tp_rank
                    set_weight_attrs(layer.weight, extra_weight_attrs)

                param = layer.weight
                if shard_id is not None:
                    return layer.weight.weight_loader(param, loaded_weight, shard_id)
                return layer.weight.weight_loader(param, loaded_weight)

            # weight processing logic for specific quantization schema
            loaded_weight = self.weight_schema.process_loaded_weight(
                tensor=loaded_weight,
                name=name,
            )
            if shard_id is not None:
                return weight_loader(param, loaded_weight, shard_id)
            return weight_loader(param, loaded_weight)

        return new_weight_loader

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.is_fallback = False
        layer.param_dtype = params_dtype
        layer.input_size = input_size
        layer.output_size = output_size
        layer.input_size_per_partition = input_size_per_partition
        layer.output_partition_sizes_sum = sum(output_partition_sizes)
        layer.output_partition_sizes = output_partition_sizes
        layer.extra_weight_attrs = extra_weight_attrs.copy()

        input_schema = self.force_input_schema or self.input_schema
        input_schema = input_schema.to_humming_schema(params_dtype)
        for name in ("weight_schema", "force_weight_schema"):
            schema = getattr(self, name)
            if getattr(schema, "hadamard_block_size", None) == -1:
                schema = humming_update_schema_hadamard_block_size(
                    weight_schema=schema,
                    input_schema=input_schema,
                    shape_k=input_size_per_partition,
                )
                setattr(self, name, schema)

        weight_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        new_weight_loader = self.prepare_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = new_weight_loader

        for key in ["weight_block_size", "block_structure"]:
            block_size = getattr(self.weight_schema, key, None)
            if block_size is not None:
                layer.weight_block_size = block_size

        weight_tensor_attrs = self.weight_schema.get_tensors_attrs(
            shape_n=layer.output_partition_sizes_sum,
            shape_k=layer.input_size_per_partition,
            param_dtype=params_dtype,
            stack_size=len(layer.output_partition_sizes),
        )

        input_tensor_attrs = self.input_schema.get_tensors_attrs(
            shape_k=layer.input_size_per_partition,
            param_dtype=params_dtype,
            stack_size=len(layer.output_partition_sizes),
        )

        tensors_attrs = weight_tensor_attrs | input_tensor_attrs

        for name, attrs in tensors_attrs.items():
            tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
            extra_attrs = attrs.get("extra_attrs", {}).copy()
            extra_attrs.update(extra_weight_attrs)
            param = prepare_param(tensor, name, extra_attrs)
            setattr(layer, name, param)

        if self.force_input_schema is not None:
            self.input_schema = self.force_input_schema

        if not hasattr(layer, "weight"):
            param = prepare_param(torch.tensor(0), "weight", extra_weight_attrs)
            layer.weight = param

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.is_fallback:
            return None

        # convert from checkpoint format to humming format
        is_humming_weight = isinstance(self.weight_schema, _hm.HummingWeightSchema)
        is_humming_input = isinstance(self.input_schema, _hm.HummingInputSchema)

        if not is_humming_weight or not is_humming_input:
            self.weight_schema, tensors = self.weight_schema.convert_humming(
                tensors=layer.state_dict(),
                shape_n_stacks=layer.output_partition_sizes,
                shape_k_stacks=[layer.input_size_per_partition],
                param_dtype=layer.param_dtype,
            )

            self.input_schema, input_tensors = self.input_schema.convert_humming(
                tensors=layer.state_dict(),
                shape_n_stacks=layer.output_partition_sizes,
                shape_k_stacks=[layer.input_size_per_partition],
                param_dtype=layer.param_dtype,
            )
            tensors.update(input_tensors)
            replace_layer_parameters(layer, tensors, list(layer._parameters))
            del tensors

        # force requant (origin quant setting -> fp16/bf16 -> new_quant setting)
        assert isinstance(self.weight_schema, _hm.HummingWeightSchema)
        force_requant = self.force_weight_schema is not None
        if force_requant and self.weight_schema != self.force_weight_schema:
            source_tensors = kernel_parameters(layer)
            tensors = self.weight_schema.requant_tensors(
                tensors=source_tensors,
                target_weight_schema=self.force_weight_schema,
                param_dtype=layer.param_dtype,
            )
            name = self.input_schema.static_tensor_scale_name
            if name is not None:
                tensors[name] = source_tensors[name]

            self.weight_schema = self.force_weight_schema

            names = [name for name in layer._parameters if name != "bias"]
            replace_layer_parameters(layer, tensors, names)
            del tensors

        self.input_schema = check_and_fallback_input_schema(
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            param_dtype=layer.param_dtype,
            allow_fallback=self.quant_config.allow_input_schema_fallback,
        )
        source_tensors = kernel_parameters(layer)
        et_raw = None
        if getattr(self, "_w4a8_ok", False) and _W4A8_BACKEND == "et":
            et_raw = {
                "weight": source_tensors["weight"].clone(),
                "weight_scale": source_tensors["weight_scale"].clone(),
                "zero_point": source_tensors["zero_point"].clone(),
            }
        self.layer_config, tensors = _hm.prepare_and_transform_humming_tensors(
            tensors=source_tensors,
            shape_n=layer.output_partition_sizes_sum,
            shape_k=layer.input_size_per_partition,
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=layer.has_bias,
            torch_dtype=layer.param_dtype,
            device=layer.weight.device,
        )
        name = self.input_schema.static_tensor_scale_name
        if name is not None:
            tensors[name] = source_tensors[name]
        if "bias" in tensors:
            zero_bias = torch.zeros_like(tensors["bias"])
            layer.register_buffer("zero_bias", zero_bias)
        replace_layer_parameters(layer, tensors, list(layer._parameters))

        self.compute_config = get_humming_linear_compute_config()
        self.locks = _hm.create_humming_locks(layer.weight.device)
        self.w4a8 = None
        if getattr(self, "_w4a8_ok", False):
            self.w4a8 = _W4A8Linear.build(self, layer, et_raw if et_raw is not None else source_tensors)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flatten_inputs = x.reshape(-1, x.size(-1))
        # [w4a8] eager large batches only (pov prefill); is_compiling() first so that a traced graph never sees
        # (or guards on) the row-count test: compiled graphs and CUDA graphs keep the stock path
        w4a8 = getattr(self, "w4a8", None)
        if (w4a8 is not None and not torch.compiler.is_compiling() and bias is None
                and flatten_inputs.shape[0] >= _W4A8_MIN_M and not torch.cuda.is_current_stream_capturing()):
            output = w4a8.forward(layer, x, flatten_inputs)
            return output.view(*x.shape[:-1], output.size(-1))
        output = _hm.humming_forward(
            self.layer_config,
            inputs=flatten_inputs,
            weight=layer.weight,
            weight_scale=get_live_param(layer, "weight_scale"),
            zero_point=get_live_param(layer, "zero_point"),
            bias=get_live_param(layer, "bias" if bias is not None else "zero_bias"),
            weight_scale_2=get_live_param(layer, "weight_scale_2"),
            input_scale=get_live_param(layer, "input_scale"),
            input_scale_2=get_live_param(layer, "input_scale_2"),
            hadamard_block_size=self.weight_schema.hadamard_block_size,
            locks=self.locks,
            compute_config=self.compute_config,
        )
        output = output.view(*x.shape[:-1], output.size(-1))
        return output


class HummingMoEMethod(FusedMoEMethodBase):
    def __init__(
        self, quant_config: HummingLayerQuantizationConfig, moe: "FusedMoEConfig"
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.weight_schema = quant_config.weight_schema
        self.input_schema = quant_config.input_schema
        self.force_weight_schema = quant_config.force_weight_schema
        self.force_input_schema = quant_config.force_input_schema

        # Derive QuantKeys from humming schemas.
        # Prefer force schemas (the final format after requant) over base.
        weight_key = weight_schema_to_quant_key(
            self.force_weight_schema or self.weight_schema, moe.in_dtype
        )
        runtime_input_schema = check_and_fallback_input_schema(
            weight_schema=self.force_weight_schema or self.weight_schema,
            input_schema=self.force_input_schema or self.input_schema,
            param_dtype=moe.in_dtype,
            allow_fallback=quant_config.allow_input_schema_fallback,
            # Keep the BF16 fallback on SM100-SM119 (see the MoE weight
            # processing call site in utils/humming/moe.py).
            allow_fp8_sm100=False,
        )
        activation_key = input_schema_to_quant_key(runtime_input_schema, moe.in_dtype)

        # Select Humming MoE experts
        self.experts_cls = select_humming_moe_experts(
            config=self.moe,
            weight_key=weight_key,
            activation_key=activation_key,
        )

    def prepare_weight_loader(self, layer, weight_loader):
        def new_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int | None = None,
            return_success: bool = False,
        ):
            name = param.param_name
            float_dtypes = [torch.float16, torch.bfloat16, torch.float32]
            is_unquantized = name == "weight" and loaded_weight.dtype in float_dtypes
            # online quant (fp16/bf16 -> quant_type)
            if is_unquantized:
                assert isinstance(self.weight_schema, _hm.HummingWeightSchema)
                tensors = self.weight_schema.quant_tensor(
                    loaded_weight.to(param.device),
                    self.weight_schema,
                    layer.param_dtype,
                )

                success = True
                for key, tensor in tensors.items():
                    if tensor is None or tensor.nelement() == 0:
                        continue
                    sublayer_name = "w2" if shard_id == "w2" else "w13"

                    param = getattr(layer, sublayer_name + "_" + key)
                    part_success = param.weight_loader(
                        param=param,
                        loaded_weight=tensor.cpu(),
                        weight_name=shard_id + "_" + key,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=return_success,
                    )
                    success = success and part_success

                return success if return_success else None

            # weight processing logic for specific quantization schema
            loaded_weight = self.weight_schema.process_loaded_weight(
                tensor=loaded_weight,
                name=name,
            )
            return weight_loader(
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=return_success,
            )

        return new_weight_loader

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.num_experts = num_experts
        layer.param_dtype = params_dtype
        layer.intermediate_size = intermediate_size_per_partition
        input_schema = self.force_input_schema or self.input_schema
        input_schema = input_schema.to_humming_schema(params_dtype)
        shape_k = gcd(hidden_size, intermediate_size_per_partition)
        for name in ("weight_schema", "force_weight_schema"):
            schema = getattr(self, name)
            if getattr(schema, "hadamard_block_size", None) == -1:
                schema = humming_update_schema_hadamard_block_size(
                    weight_schema=schema,
                    input_schema=input_schema,
                    shape_k=shape_k,
                )
                setattr(self, name, schema)
        weight_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        weight_loader = self.prepare_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = weight_loader

        # sublayer: a layer contains multiple sets of weights for quantized GEMM
        # (e.g., weight, weight_scale, etc.).
        # The weight names of sublayer start with the prefix "{sublayer_name}_"
        w13_output_size = intermediate_size_per_partition * self.moe.w13_num_shards
        layer.sublayer_configs = {
            "w13": {
                "shape_n": w13_output_size,
                "shape_k": hidden_size,
                "tensors_attrs": self.weight_schema.get_padded_tensors_attrs(
                    shape_n=w13_output_size,
                    shape_k=hidden_size,
                    num_experts=num_experts,
                    param_dtype=params_dtype,
                    has_bias=self.moe.has_bias,
                ),
            },
            "w2": {
                "shape_n": hidden_size,
                "shape_k": intermediate_size_per_partition,
                "tensors_attrs": self.weight_schema.get_padded_tensors_attrs(
                    shape_n=hidden_size,
                    shape_k=intermediate_size_per_partition,
                    num_experts=num_experts,
                    param_dtype=params_dtype,
                    has_bias=self.moe.has_bias,
                ),
            },
        }

        for sublayer_name, configs in layer.sublayer_configs.items():
            for name, attrs in configs["tensors_attrs"].items():
                tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
                param = torch.nn.Parameter(tensor, requires_grad=False)
                extra_attrs = attrs.get("extra_attrs", {}).copy()
                extra_attrs.update(extra_weight_attrs)
                param = prepare_moe_param(tensor, name, extra_attrs)
                setattr(layer, f"{sublayer_name}_{name}", param)

        if self.force_input_schema is not None:
            self.input_schema = self.force_input_schema

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        return get_humming_moe_quant_config(
            layer,
            self.humming_configs,
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(self, "processed", False):
            return
        self.processed = True

        # Convert weights to Humming kernel format
        self.humming_configs = convert_to_humming_moe_kernel_format(
            layer=layer,
            sublayer_configs=layer.sublayer_configs,
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            force_weight_schema=self.force_weight_schema,
            allow_input_schema_fallback=self.quant_config.allow_input_schema_fallback,
        )

        # Build the MoE kernel
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.moe_quant_config is not None
        assert self.experts_cls is not None
        self.moe_kernel = make_humming_moe_kernel(
            self.moe_quant_config,
            self.moe,
            self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply Humming-quantized MoE computation using the standard kernel flow.

        This method uses FusedMoEKernel.apply() which orchestrates:
        1. Preparation (quantization if needed - skipped for Humming via
           expects_unquantized_inputs=True to prevent double quantization)
        2. Expert computation (via experts.apply())
        3. Finalization (weight application & reduction - no-op for Humming
           since it's already done internally)

        Humming handles quantization, weight application, and reduction
        internally in the experts implementation.

        Humming experts consume the weights and quantization tensors passed
        through the standard modular kernel interface.
        """
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=False,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


class Int4EmbeddingMethod(QuantizeMethodBase):
    """[embed4] VocabParallelEmbedding with packed uint4 rows (humming nibble order), fp16 group scales and fp
    zero points: row = (q - zp) * s, dequantized in fp32 for the looked-up ids only."""

    def __init__(self, group_size: int):
        self.group_size = group_size

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        n, k, g = sum(output_partition_sizes), input_size_per_partition, self.group_size
        self.out_dtype = params_dtype
        for name, shape, dt in (("weight", (n, k // 8), torch.int32),
                                ("weight_scale", (n, k // g), torch.float16),
                                ("zero_point", (n, k // g), torch.float16)):
            p = torch.nn.Parameter(torch.empty(shape, dtype=dt), requires_grad=False)
            set_weight_attrs(p, {"output_dim": 0, "input_dim": 1})
            set_weight_attrs(p, extra_weight_attrs)
            layer.register_parameter(name, p)

    def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
        flat = input_.reshape(-1)
        b = layer.weight[flat].view(torch.uint8)  # [T, K/2], low nibble = even column
        t, k = b.shape[0], b.shape[1] * 2
        g = self.group_size
        q = torch.stack([b & 0xF, b >> 4], -1).view(t, k // g, g).float()
        w = (q - layer.zero_point[flat].float()[..., None]) * layer.weight_scale[flat].float()[..., None]
        return w.view(*input_.shape, k).to(self.out_dtype)

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("Int4EmbeddingMethod is only for input embeddings")


class _W4A8Linear:
    """[w4a8] INT8-activation prefill path of one HummingLinearMethod layer.

    Backends (MUSE_W4A8_BACKEND):
      - "et" (default): ported Meta ExecuTorch Triton q4_zpf16_a8_prefill_gemm + fused
        q4_zpf16_a8_gate_up_prefill (exact int8_act_quant, tf32x3 offset dot + centered
        INT8 dot in one kernel, zero separate correction pass; ~1.4-1.6x faster than fp16).
        Stores one packed linear copy per layer (~5.9 GiB/GPU on TP2).
      - "v8": zero extra weight copy (shares humming's fp16 uint4 tensor via
        use_f16_weight_layout=True). Fixes upstream patches/w4a8 by precomputing the
        contiguous fp32 correction matrix c[G, N] (~200 MB/GPU total) and calling
        correct_() instead of the catastrophically slow correct_tf_().
    """

    _quant_cache: tuple = (None, -1, None)  # (weakref to the last quantized input, its data_ptr, result); one-shot

    @classmethod
    def build(cls, method, layer, source_tensors):
        cfg16 = method.layer_config
        from humming import dtypes
        zp_t = getattr(layer, "zero_point", None)  # transformed fp zero point [G, N] (fp16)
        ok = (cfg16.a_dtype == dtypes.float16 and cfg16.b_dtype == dtypes.uint4 and cfg16.has_zero_point
              and cfg16.is_fp_zero_point and cfg16.weight_scale_group_size == 256 and cfg16.pad_shape_k == 0
              and cfg16.pad_shape_n == 0 and not cfg16.has_bias and cfg16.shape_k % 256 == 0
              and cfg16.num_experts == 0 and zp_t is not None and zp_t.dtype == torch.float16
              and layer.weight_scale.dtype == torch.float16)
        if not ok:
            return None
        prefix = getattr(method, "_w4a8_prefix", "?")
        backend = _W4A8_BACKEND
        self = cls()
        self.backend = backend
        self.min_m = _W4A8_MIN_M
        self.k, self.n = cfg16.shape_k, cfg16.shape_n
        self.has_fused_gate_up = False
        from vllm.model_executor.layers.linear import RowParallelLinear
        self.global_amax = (_W4A8_ROWPAR == "global" and isinstance(layer, RowParallelLinear)
                            and getattr(layer, "tp_size", 1) > 1)

        if backend == "et":
            try:
                import et_triton_w4a8 as ET
            except Exception as e:  # noqa: BLE001
                _w4a8_logger.warning("[w4a8] et_triton_w4a8 unavailable (%s); falling back to v8", e)
                backend = "v8"
                self.backend = "v8"
            else:
                self.ET = ET
                src_w = source_tensors["weight"]
                src_s = source_tensors["weight_scale"]
                src_zp = source_tensors["zero_point"]
                assert src_w.dtype == torch.int32 and src_s.dtype == torch.float16 and src_zp.dtype == torch.float16
                self.et_qdata = ET.pack_q4_zpf16_from_int32(src_w)
                self.et_scale = src_s.contiguous().clone()
                self.et_offset = (-src_zp).contiguous()
                assert self.et_qdata.shape == (self.n, self.k // 2), (prefix, self.et_qdata.shape, (self.n, self.k // 2))
                assert self.et_scale.shape == (self.n, self.k // 256), (prefix, self.et_scale.shape, (self.n, self.k // 256))
                assert self.et_offset.shape == (self.n, self.k // 256), (prefix, self.et_offset.shape, (self.n, self.k // 256))
                self.has_fused_gate_up = (
                    _W4A8_FUSED_GATE_UP and "gate_up_proj" in prefix and (self.n % 2 == 0)
                )
                _W4A8_STATS["layers"] += 1
                if _W4A8_STATS["layers"] == 1:
                    _w4a8_logger.info(
                        "[w4a8] backend=et (ExecuTorch Triton, min_m=%d, fused_gate_up=%s, rowpar=%s), first=%s [%dx%d]",
                        self.min_m, _W4A8_FUSED_GATE_UP, _W4A8_ROWPAR, prefix, self.n, self.k,
                    )
                return self

        try:
            import muse_w4a8 as M
        except Exception as e:  # noqa: BLE001
            _w4a8_logger.warning("[w4a8] muse_w4a8 unavailable (%s); INT8 prefill disabled", e)
            return None
        self.M = M
        self.int_zp = _W4A8_INT_ZP
        self.cfg = M.make_int8_config(cfg16, self.int_zp)
        self.zp_fp_un = M.untransform_cols(zp_t).t().contiguous()
        self.s_fp_un = M.untransform_cols(layer.weight_scale).t().contiguous()
        if self.int_zp:
            zi, self.zp_int = M.int_zero_point(self.zp_fp_un)
            frac = zi.float() - self.zp_fp_un.float()
        else:
            self.zp_int = None
            frac = 8.0 - self.zp_fp_un.float()
        self.precomp_corr = _W4A8_PRECOMP_CORR
        self.corr = (frac * self.s_fp_un.float()).t().contiguous() if self.precomp_corr else None
        del self.zp_fp_un, self.s_fp_un
        self.tuning = M.tuning_for(self.cfg)
        self.compute_config = method.compute_config
        self.locks = method.locks
        if self.tuning is not None:  # compile the int8 kernels now, not on the first long prompt
            from humming.kernel.humming import HummingKernel
            HummingKernel.prepare_kernels(self.cfg.to_str(), self.compute_config, self.tuning, layer.weight.device)
        _W4A8_STATS["layers"] += 1
        if _W4A8_STATS["layers"] == 1:
            _w4a8_logger.info(
                "[w4a8] backend=v8 (humming f16-layout, min_m=%d, zp=%s, precomp_corr=%s, rowpar=%s), first=%s [%dx%d]",
                self.min_m, "int" if self.int_zp else "offset8", self.precomp_corr, _W4A8_ROWPAR,
                prefix, self.n, self.k,
            )
        return self

    def quantize(self, key, x):
        """One-shot weakref cache so qkv_proj + output_gate_proj share one quant launch per layer."""
        import weakref
        ref, ptr, val = _W4A8Linear._quant_cache
        _W4A8Linear._quant_cache = (None, -1, None)
        if ref is not None and ref() is key and ptr == key.data_ptr() and val[0].shape == x.shape:
            return val
        amax = None
        if self.global_amax:
            from vllm.distributed.parallel_state import get_tp_group
            amax = x.abs().amax(-1).float()
            torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX, group=get_tp_group().device_group)
        xc = x if x.is_contiguous() else x.contiguous()
        if self.backend == "et":
            val = self.ET.int8_act_quant(xc, 256, amax)
        else:
            val = self.M.quant_rows(xc, True, amax)
        _W4A8Linear._quant_cache = (weakref.ref(key), key.data_ptr(), val)
        return val

    def forward_gate_up(self, layer, x):
        flatten = x.reshape(-1, x.size(-1))
        codes, a_scale, group_sum = self.quantize(x, flatten)
        out = self.ET.gate_up_prefill(
            codes, a_scale, group_sum, self.et_qdata, self.et_scale, self.et_offset,
            out_dtype=x.dtype, swiglu_fp32=True,
        )
        _W4A8_STATS["calls"] += 1
        _W4A8_STATS["rows"] += flatten.shape[0]
        if _W4A8_STATS["calls"] == 1 or _W4A8_STATS["calls"] % 100000 == 0:
            _w4a8_logger.info(
                "[w4a8:%s] GEMM calls=%d rows=%d (fused_gate_up %d rows, %dx%d)",
                self.backend, _W4A8_STATS["calls"], _W4A8_STATS["rows"], flatten.shape[0], self.n, self.k,
            )
        return out.view(*x.shape[:-1], self.n // 2)

    def forward(self, layer, key, x):
        if self.backend == "et":
            codes, a_scale, group_sum = self.quantize(key, x)
            y = self.ET.gemm_prefill(
                codes, a_scale, group_sum, self.et_qdata, self.et_scale, self.et_offset,
                out_dtype=x.dtype,
            )
            _W4A8_STATS["calls"] += 1
            _W4A8_STATS["rows"] += x.shape[0]
            if _W4A8_STATS["calls"] == 1 or _W4A8_STATS["calls"] % 100000 == 0:
                _w4a8_logger.info(
                    "[w4a8:%s] GEMM calls=%d rows=%d (this call %d rows, %dx%d)",
                    self.backend, _W4A8_STATS["calls"], _W4A8_STATS["rows"], x.shape[0], self.n, self.k,
                )
            return y
        q, gs, s = self.quantize(key, x)
        y = _hm.humming_forward(
            self.cfg,
            inputs=q,
            weight=layer.weight.view(self.k // 32, self.n * 4),
            weight_scale=layer.weight_scale,
            zero_point=self.zp_int,
            input_scale=s.view(-1, 1),
            locks=self.locks,
            compute_config=self.compute_config,
            tuning_config=self.tuning,
        )
        _W4A8_STATS["calls"] += 1
        _W4A8_STATS["rows"] += x.shape[0]
        if _W4A8_STATS["calls"] == 1 or _W4A8_STATS["calls"] % 100000 == 0:
            _w4a8_logger.info(
                "[w4a8:%s] GEMM calls=%d rows=%d (this call %d rows, %dx%d)",
                self.backend, _W4A8_STATS["calls"], _W4A8_STATS["rows"], x.shape[0], self.n, self.k,
            )
        if self.corr is not None:
            return self.M.correct_(y, gs, self.corr)
        return self.M.correct_tf_(y, gs, layer.weight_scale, layer.zero_point, self.int_zp)
