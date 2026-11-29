from comfytelegram.handlers import _deserialize_generation_params, _serialize_generation_params
from comfytelegram.workflows import GenerationParams, LoraSpec, RegionSpec


def _sample_params() -> GenerationParams:
    return GenerationParams(
        checkpoint="ckpt.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        steps=25,
        cfg=6.5,
        sampler_name="dpmpp_2m",
        scheduler="karras",
        width=896,
        height=1152,
        batch_size=2,
        clip_skip=-2,
        loras=[LoraSpec(name="a.safetensors", strength_model=0.8, strength_clip=1.0)],
        raw_positive_prompt="a fox",
        raw_negative_prompt="blurry",
    )


def test_generation_params_roundtrip_through_serialization():
    params = _sample_params()
    data = _serialize_generation_params(params)
    restored = _deserialize_generation_params(data)

    assert restored.checkpoint == params.checkpoint
    assert restored.positive_prompt == params.positive_prompt
    assert restored.negative_prompt == params.negative_prompt
    assert restored.steps == params.steps
    assert restored.cfg == params.cfg
    assert restored.sampler_name == params.sampler_name
    assert restored.scheduler == params.scheduler
    assert restored.width == params.width
    assert restored.height == params.height
    assert restored.batch_size == params.batch_size
    assert restored.clip_skip == params.clip_skip
    assert restored.loras == params.loras
    assert restored.loader == params.loader
    assert restored.clip_name == params.clip_name
    assert restored.clip_type == params.clip_type
    assert restored.vae_name == params.vae_name
    assert restored.model_sampling_shift == params.model_sampling_shift
    assert restored.tile_controlnet == params.tile_controlnet
    assert restored.tile_controlnet_strength == params.tile_controlnet_strength
    assert restored.detail_prompt_tile_controlnet == params.detail_prompt_tile_controlnet
    assert restored.anima_lllite_inpaint_patch == params.anima_lllite_inpaint_patch
    assert (
        restored.anima_lllite_inpaint_patch_strength == params.anima_lllite_inpaint_patch_strength
    )
    assert restored.upscale_denoise == params.upscale_denoise
    assert restored.detailer_denoise == params.detailer_denoise
    assert restored.detailer_cfg == params.detailer_cfg
    assert restored.detailer_steps == params.detailer_steps
    assert restored.raw_positive_prompt == params.raw_positive_prompt
    assert restored.raw_negative_prompt == params.raw_negative_prompt


def test_tile_controlnet_params_roundtrip_through_serialization():
    params = GenerationParams(
        checkpoint="illustriousxl_v10.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        tile_controlnet_strength=0.55,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.tile_controlnet == "xinsir_tile_sdxl.safetensors"
    assert restored.tile_controlnet_strength == 0.55


def test_detail_prompt_tile_controlnet_roundtrips_through_serialization():
    params = GenerationParams(
        checkpoint="banana.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        tile_controlnet="xinsir_tile_sdxl.safetensors",
        detail_prompt_tile_controlnet=True,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.detail_prompt_tile_controlnet is True


def test_anima_lllite_inpaint_patch_params_roundtrip_through_serialization():
    params = GenerationParams(
        checkpoint="anima_unet.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        loader="split",
        anima_lllite_inpaint_patch="anima-lllite-inpainting-v2.safetensors",
        anima_lllite_inpaint_patch_strength=0.8,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.anima_lllite_inpaint_patch == "anima-lllite-inpainting-v2.safetensors"
    assert restored.anima_lllite_inpaint_patch_strength == 0.8


def test_upscale_denoise_roundtrips_through_serialization():
    params = GenerationParams(
        checkpoint="furrytoonmix_xlIllustriousV2.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        upscale_denoise=0.5,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.upscale_denoise == 0.5


def test_detailer_denoise_roundtrips_through_serialization():
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        detailer_denoise=0.15,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.detailer_denoise == 0.15


def test_detailer_cfg_and_steps_roundtrip_through_serialization():
    params = GenerationParams(
        checkpoint="banana_splitz_xxl.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        detailer_cfg=4.0,
        detailer_steps=30,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.detailer_cfg == 4.0
    assert restored.detailer_steps == 30


def test_split_loader_params_roundtrip_through_serialization():
    params = GenerationParams(
        checkpoint="anima-aesthetic-v1.safetensors",
        positive_prompt="a fox",
        negative_prompt="blurry",
        loader="split",
        clip_name="qwen_3_06b_base.safetensors",
        clip_type="stable_diffusion",
        vae_name="qwen_image_vae.safetensors",
        model_sampling_shift=3.0,
    )
    restored = _deserialize_generation_params(_serialize_generation_params(params))
    assert restored.loader == "split"
    assert restored.clip_name == "qwen_3_06b_base.safetensors"
    assert restored.clip_type == "stable_diffusion"
    assert restored.vae_name == "qwen_image_vae.safetensors"
    assert restored.model_sampling_shift == 3.0


def test_serialization_omits_seed_so_regenerate_gets_a_fresh_roll():
    data = _serialize_generation_params(_sample_params())
    assert "seed" not in data


def test_deserialize_ignores_unknown_keys_in_nested_specs():
    """Params stored by a *newer* bot build (or a hand-edited archive) can
    carry keys this build's dataclasses never heard of — on untrusted
    uploaded bytes that must degrade, not raise TypeError."""
    data = _serialize_generation_params(_sample_params())
    data["loras"][0]["strength_style"] = 0.5  # a field from a future build
    data["future_field"] = 42
    restored = _deserialize_generation_params(data)
    assert restored.loras == _sample_params().loras


def test_deserialize_ignores_unknown_keys_in_regions():
    data = _serialize_generation_params(
        GenerationParams(
            checkpoint="ckpt.safetensors",
            positive_prompt="a fox",
            negative_prompt="blurry",
            regions=[
                RegionSpec(
                    label="left",
                    prompt="a fox",
                    x=0.0,
                    y=0.0,
                    w=0.5,
                    h=1.0,
                    loras=[LoraSpec(name="a.safetensors")],
                )
            ],
        )
    )
    data["regions"][0]["soft_weight"] = 0.3  # a field from a future build
    data["regions"][0]["loras"][0]["whatever"] = True
    restored = _deserialize_generation_params(data)
    assert restored.regions[0].label == "left"
    assert restored.regions[0].loras == [LoraSpec(name="a.safetensors")]


def test_deserialize_rejects_a_nameless_lora_entry():
    data = _serialize_generation_params(_sample_params())
    data["loras"][0].pop("name")
    try:
        _deserialize_generation_params(data)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "name" in str(exc)


def test_deserialize_falls_back_to_defaults_for_pre_regenerate_rows():
    # rows written before the "Regenerate" button existed only stored the
    # post-processing subset of fields (checkpoint/prompts/clip_skip/loras)
    legacy_row = {
        "checkpoint": "ckpt.safetensors",
        "positive_prompt": "a fox",
        "negative_prompt": "blurry",
        "clip_skip": -2,
        "loras": [],
    }
    restored = _deserialize_generation_params(legacy_row)
    assert restored.checkpoint == "ckpt.safetensors"
    assert restored.clip_skip == -2
    assert restored.steps == 30  # GenerationParams' own generic default
    assert restored.cfg == 7.0
    assert restored.loader == "checkpoint"  # pre-split-loader rows default to the old behavior
    assert restored.raw_positive_prompt == ""  # pre-raw-prompt rows have nothing to fall back to
    assert restored.raw_negative_prompt == ""
