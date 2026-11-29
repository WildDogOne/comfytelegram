from pathlib import Path

import pytest

from comfytelegram.civitai import CivitaiLoraInfo
from comfytelegram.storage import IMAGE_FORMAT_JPEG, IMAGE_FORMAT_PNG, Storage


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    s = Storage(tmp_path / "state.sqlite3")
    yield s
    s.close()


def test_checkpoint_roundtrip(storage: Storage):
    assert storage.get_checkpoint(1) is None
    storage.set_checkpoint(1, "furrytoonmix_xlIllustriousV2.safetensors")
    assert storage.get_checkpoint(1) == "furrytoonmix_xlIllustriousV2.safetensors"


def test_checkpoint_is_per_chat(storage: Storage):
    storage.set_checkpoint(1, "a.safetensors")
    storage.set_checkpoint(2, "b.safetensors")
    assert storage.get_checkpoint(1) == "a.safetensors"
    assert storage.get_checkpoint(2) == "b.safetensors"


def test_checkpoint_survives_reopen(tmp_path: Path):
    db_path = tmp_path / "state.sqlite3"
    s1 = Storage(db_path)
    s1.set_checkpoint(42, "furrytoonmix_xlIllustriousV2.safetensors")
    s1.close()

    s2 = Storage(db_path)
    assert s2.get_checkpoint(42) == "furrytoonmix_xlIllustriousV2.safetensors"
    s2.close()


def test_image_format_defaults_to_jpeg(storage: Storage):
    assert storage.get_image_format(1) == IMAGE_FORMAT_JPEG


def test_image_format_roundtrip_and_is_per_chat(storage: Storage):
    storage.set_image_format(1, IMAGE_FORMAT_PNG)
    assert storage.get_image_format(1) == IMAGE_FORMAT_PNG
    assert storage.get_image_format(2) == IMAGE_FORMAT_JPEG


def test_image_format_survives_reopen(tmp_path: Path):
    db_path = tmp_path / "state.sqlite3"
    s1 = Storage(db_path)
    s1.set_image_format(42, IMAGE_FORMAT_PNG)
    s1.close()

    s2 = Storage(db_path)
    assert s2.get_image_format(42) == IMAGE_FORMAT_PNG
    s2.close()


def test_override_roundtrip_and_merge(storage: Storage):
    assert storage.get_override(1, "ckpt.safetensors") == {}
    storage.set_override_fields(1, "ckpt.safetensors", {"cfg": 6.0})
    assert storage.get_override(1, "ckpt.safetensors") == {"cfg": 6.0}

    # a second call merges into the existing override, doesn't replace it
    storage.set_override_fields(1, "ckpt.safetensors", {"steps": 25})
    assert storage.get_override(1, "ckpt.safetensors") == {"cfg": 6.0, "steps": 25}

    # overwriting an existing key updates it in place
    storage.set_override_fields(1, "ckpt.safetensors", {"cfg": 4.5})
    assert storage.get_override(1, "ckpt.safetensors") == {"cfg": 4.5, "steps": 25}


def test_override_is_scoped_per_checkpoint(storage: Storage):
    storage.set_override_fields(1, "a.safetensors", {"cfg": 6.0})
    assert storage.get_override(1, "b.safetensors") == {}


def test_clear_override(storage: Storage):
    storage.set_override_fields(1, "ckpt.safetensors", {"cfg": 6.0})
    storage.clear_override(1, "ckpt.safetensors")
    assert storage.get_override(1, "ckpt.safetensors") == {}


def test_lora_override_roundtrip_and_merge(storage: Storage):
    assert storage.get_lora_overrides(1, "ckpt.safetensors") == {}
    storage.set_lora_override(1, "ckpt.safetensors", "styleA.safetensors", False)
    assert storage.get_lora_overrides(1, "ckpt.safetensors") == {"styleA.safetensors": False}

    # a second toggle merges in, doesn't replace the first
    storage.set_lora_override(1, "ckpt.safetensors", "styleB.safetensors", True)
    assert storage.get_lora_overrides(1, "ckpt.safetensors") == {
        "styleA.safetensors": False,
        "styleB.safetensors": True,
    }

    # flipping the same lora again overwrites its own entry in place
    storage.set_lora_override(1, "ckpt.safetensors", "styleA.safetensors", True)
    assert storage.get_lora_overrides(1, "ckpt.safetensors") == {
        "styleA.safetensors": True,
        "styleB.safetensors": True,
    }


def test_lora_override_is_scoped_per_checkpoint(storage: Storage):
    storage.set_lora_override(1, "a.safetensors", "styleA.safetensors", False)
    assert storage.get_lora_overrides(1, "b.safetensors") == {}


def test_clear_lora_overrides(storage: Storage):
    storage.set_lora_override(1, "ckpt.safetensors", "styleA.safetensors", False)
    storage.clear_lora_overrides(1, "ckpt.safetensors")
    assert storage.get_lora_overrides(1, "ckpt.safetensors") == {}


def test_lora_strength_override_roundtrip_and_merge(storage: Storage):
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {}
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "styleA.safetensors", "strength_model", 0.6
    )
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {
        "styleA.safetensors": {"strength_model": 0.6}
    }

    # a second field for the same lora merges in, doesn't replace it
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "styleA.safetensors", "strength_clip", 0.9
    )
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {
        "styleA.safetensors": {"strength_model": 0.6, "strength_clip": 0.9}
    }

    # a different lora gets its own independent entry
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "styleB.safetensors", "strength_model", 1.2
    )
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {
        "styleA.safetensors": {"strength_model": 0.6, "strength_clip": 0.9},
        "styleB.safetensors": {"strength_model": 1.2},
    }


def test_lora_strength_override_is_scoped_per_checkpoint(storage: Storage):
    storage.set_lora_strength_override(
        1, "a.safetensors", "styleA.safetensors", "strength_model", 0.6
    )
    assert storage.get_lora_strength_overrides(1, "b.safetensors") == {}


def test_clear_lora_strength_override_removes_just_one_lora(storage: Storage):
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "styleA.safetensors", "strength_model", 0.6
    )
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "styleB.safetensors", "strength_model", 1.2
    )
    storage.clear_lora_strength_override(1, "ckpt.safetensors", "styleA.safetensors")
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {
        "styleB.safetensors": {"strength_model": 1.2}
    }


def test_clear_lora_strength_overrides(storage: Storage):
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "styleA.safetensors", "strength_model", 0.6
    )
    storage.clear_lora_strength_overrides(1, "ckpt.safetensors")
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {}


def test_lora_civitai_cache_defaults_to_none(storage: Storage):
    assert storage.get_lora_civitai_cache("styleA.safetensors") is None


def test_lora_civitai_cache_roundtrip_for_a_match(storage: Storage):
    info = CivitaiLoraInfo(
        model_name="Cool Style",
        base_model="SDXL 1.0",
        trained_words=["cool style", "trigger2"],
        civitai_url="https://civitai.com/models/123",
    )
    storage.set_lora_civitai_cache("styleA.safetensors", "deadbeef", info)
    cached = storage.get_lora_civitai_cache("styleA.safetensors")

    assert cached == {
        "sha256": "deadbeef",
        "found": True,
        "model_name": "Cool Style",
        "base_model": "SDXL 1.0",
        "trained_words": ["cool style", "trigger2"],
        "civitai_url": "https://civitai.com/models/123",
    }


def test_lora_civitai_cache_records_a_miss(storage: Storage):
    storage.set_lora_civitai_cache("styleA.safetensors", "deadbeef", None)
    cached = storage.get_lora_civitai_cache("styleA.safetensors")
    assert cached["found"] is False
    assert cached["sha256"] == "deadbeef"
    assert cached["trained_words"] == []


def test_lora_civitai_cache_overwrites_on_repeat_set(storage: Storage):
    storage.set_lora_civitai_cache("styleA.safetensors", "oldhash", None)
    info = CivitaiLoraInfo(
        model_name="Cool Style",
        base_model="SDXL 1.0",
        trained_words=["trigger"],
        civitai_url="https://civitai.com/models/123",
    )
    storage.set_lora_civitai_cache("styleA.safetensors", "newhash", info)

    cached = storage.get_lora_civitai_cache("styleA.safetensors")
    assert cached["sha256"] == "newhash"
    assert cached["found"] is True
    assert cached["model_name"] == "Cool Style"


def test_character_save_and_get(storage: Storage):
    assert storage.get_character(1, "fox") is None
    storage.save_character(1, "fox", "a fox girl, blue eyes", "extra limbs")
    char = storage.get_character(1, "fox")
    assert char == {
        "name": "fox",
        "positive_prompt": "a fox girl, blue eyes",
        "negative_prompt": "extra limbs",
    }


def test_character_save_overwrites_by_name(storage: Storage):
    storage.save_character(1, "fox", "first version")
    storage.save_character(1, "fox", "second version", "bad hands")
    char = storage.get_character(1, "fox")
    assert char["positive_prompt"] == "second version"
    assert char["negative_prompt"] == "bad hands"


def test_character_is_scoped_per_chat(storage: Storage):
    storage.save_character(1, "fox", "chat one's fox")
    assert storage.get_character(2, "fox") is None


def test_list_characters_sorted_by_name(storage: Storage):
    storage.save_character(1, "zebra", "z")
    storage.save_character(1, "ant", "a")
    names = [c["name"] for c in storage.list_characters(1)]
    assert names == ["ant", "zebra"]


def test_character_survives_reopen(tmp_path: Path):
    db_path = tmp_path / "state.sqlite3"
    s1 = Storage(db_path)
    s1.save_character(1, "fox", "a fox girl")
    s1.close()

    s2 = Storage(db_path)
    assert s2.get_character(1, "fox")["positive_prompt"] == "a fox girl"
    s2.close()


def test_active_character_roundtrip(storage: Storage):
    assert storage.get_active_character_name(1) is None
    storage.save_character(1, "fox", "a fox girl")
    storage.set_active_character(1, "fox")
    assert storage.get_active_character_name(1) == "fox"

    storage.clear_active_character(1)
    assert storage.get_active_character_name(1) is None


def test_deleting_active_character_clears_activation(storage: Storage):
    storage.save_character(1, "fox", "a fox girl")
    storage.set_active_character(1, "fox")
    storage.delete_character(1, "fox")
    assert storage.get_character(1, "fox") is None
    assert storage.get_active_character_name(1) is None


def test_deleting_inactive_character_keeps_other_active(storage: Storage):
    storage.save_character(1, "fox", "a fox girl")
    storage.save_character(1, "wolf", "a wolf boy")
    storage.set_active_character(1, "fox")
    storage.delete_character(1, "wolf")
    assert storage.get_active_character_name(1) == "fox"


def test_rename_character_keeps_its_prompt(storage: Storage):
    storage.save_character(1, "fox", "a fox girl", "extra limbs")
    storage.rename_character(1, "fox", "vixen")
    assert storage.get_character(1, "fox") is None
    char = storage.get_character(1, "vixen")
    assert char["positive_prompt"] == "a fox girl"
    assert char["negative_prompt"] == "extra limbs"


def test_renaming_active_character_updates_the_activation_pointer(storage: Storage):
    storage.save_character(1, "fox", "a fox girl")
    storage.set_active_character(1, "fox")
    storage.rename_character(1, "fox", "vixen")
    assert storage.get_active_character_name(1) == "vixen"


def test_renaming_inactive_character_leaves_activation_alone(storage: Storage):
    storage.save_character(1, "fox", "a fox girl")
    storage.save_character(1, "wolf", "a wolf boy")
    storage.set_active_character(1, "fox")
    storage.rename_character(1, "wolf", "coyote")
    assert storage.get_active_character_name(1) == "fox"


def test_inpaint_job_roundtrip_carries_message_thread_id(storage: Storage):
    storage.store_inpaint_job("tok1", "result1", 42, message_thread_id=827915)
    (job,) = storage.list_inpaint_jobs()
    assert job == {
        "token": "tok1",
        "result_id": "result1",
        "chat_id": 42,
        "message_thread_id": 827915,
        "kind": "hand",
        "editor_message_id": None,
        "background_file_id": None,
    }


def test_inpaint_job_message_thread_id_defaults_to_none(storage: Storage):
    # A chat with no forum topics has nothing to record here — Telegram
    # itself gives such messages no message_thread_id at all.
    storage.store_inpaint_job("tok1", "result1", 42)
    (job,) = storage.list_inpaint_jobs()
    assert job["message_thread_id"] is None


def test_inpaint_job_roundtrip_carries_kind(storage: Storage):
    # "🩹 Fix Artifact" shares the same relay/poller machinery as "🖌️ Draw
    # Mask" — `kind` is what `_process_one_inpaint_job` uses to tell which
    # post_process kind/label/redo button applies once the mask comes back.
    storage.store_inpaint_job("tok1", "result1", 42, kind="fix")
    (job,) = storage.list_inpaint_jobs()
    assert job["kind"] == "fix"


def test_inpaint_job_roundtrip_carries_editor_message_id(storage: Storage):
    # The "Draw over the area…" message the poller deletes once the mask lands.
    storage.store_inpaint_job("tok1", "result1", 42, editor_message_id=777)
    (job,) = storage.list_inpaint_jobs()
    assert job["editor_message_id"] == 777


def test_delete_inpaint_job_removes_it(storage: Storage):
    storage.store_inpaint_job("tok1", "result1", 42)
    storage.delete_inpaint_job("tok1")
    assert storage.list_inpaint_jobs() == []


def test_inpaint_job_message_thread_id_column_is_added_to_a_pre_existing_table(tmp_path: Path):
    # Reproduces a real deployed database: `inpaint_job` already existed
    # (created before `message_thread_id`/`kind` were added), so `CREATE
    # TABLE IF NOT EXISTS` is a no-op against it and each new column needs
    # its own guarded ALTER TABLE — see Storage.__init__'s
    # _add_column_if_missing calls and CLAUDE.md's storage.py note on this
    # exact pattern.
    db_path = tmp_path / "state.sqlite3"
    s1 = Storage(db_path)
    with s1._conn:
        s1._conn.execute("DROP TABLE inpaint_job")
        s1._conn.execute(
            "CREATE TABLE inpaint_job ("
            "token TEXT PRIMARY KEY, result_id TEXT NOT NULL, "
            "chat_id INTEGER NOT NULL, created_at REAL NOT NULL)"
        )
    s1.close()

    s2 = Storage(db_path)
    s2.store_inpaint_job("tok1", "result1", 42, message_thread_id=5)
    assert s2.list_inpaint_jobs() == [
        {
            "token": "tok1",
            "result_id": "result1",
            "chat_id": 42,
            "message_thread_id": 5,
            "kind": "hand",
            "editor_message_id": None,
            "background_file_id": None,
        }
    ]
    s2.close()


def test_kontext_redo_roundtrip(storage: Storage):
    assert storage.get_kontext_redo("result1") is None
    storage.store_kontext_redo("result1", "file123", "source.png", "make it night")
    assert storage.get_kontext_redo("result1") == {
        "source_file_id": "file123",
        "source_filename": "source.png",
        "instruction": "make it night",
        "mask_png": None,
    }
    storage.store_kontext_redo("result2", "file456", "source.png", "red jacket", b"\x89PNGmask")
    assert storage.get_kontext_redo("result2")["mask_png"] == b"\x89PNGmask"


def test_inpaint_redo_roundtrip(storage: Storage):
    assert storage.get_inpaint_redo("result1") is None
    storage.store_inpaint_redo("result1", "file123", "source.png", b"\x89PNGmaskbytes")
    assert storage.get_inpaint_redo("result1") == {
        "source_file_id": "file123",
        "source_filename": "source.png",
        "mask_png": b"\x89PNGmaskbytes",
        "detail_prompt": None,
        "detail_negative_prompt": None,
        "detail_denoise": None,
        "tile_controlnet": None,
        "detailer_disable_lora": None,
    }


def test_inpaint_redo_carries_the_one_shot_detail_prompt_override(storage: Storage):
    """ "✏️ Detail Prompt"'s mask+prompt is one-shot — the only place it's
    kept for a "🔁 Redo (same mask)" is right here, alongside the mask it
    was submitted with."""
    storage.store_inpaint_redo(
        "result1",
        "file123",
        "source.png",
        b"mask-bytes",
        detail_prompt="two hands",
        detail_negative_prompt="jewellery",
        detail_denoise=0.42,
        tile_controlnet=True,
        detailer_disable_lora=True,
    )
    assert storage.get_inpaint_redo("result1") == {
        "source_file_id": "file123",
        "source_filename": "source.png",
        "mask_png": b"mask-bytes",
        "detail_prompt": "two hands",
        "detail_negative_prompt": "jewellery",
        "detail_denoise": 0.42,
        "tile_controlnet": True,
        "detailer_disable_lora": True,
    }


def test_inpaint_redo_is_scoped_per_result_id(storage: Storage):
    storage.store_inpaint_redo("result1", "file123", "a.png", b"mask-a")
    assert storage.get_inpaint_redo("result2") is None


def test_inpaint_redo_tile_controlnet_false_roundtrips_distinct_from_none(storage: Storage):
    """`False` (the checkbox was explicitly unchecked) must read back as
    `False`, not as `None` ("no choice was ever made") — sqlite's INTEGER
    column stores both as falsy-ish values, so this pins the explicit
    `None if ... is None else bool(...)` conversion in `get_inpaint_redo`."""
    storage.store_inpaint_redo("result1", "file123", "a.png", b"mask-a", tile_controlnet=False)
    assert storage.get_inpaint_redo("result1")["tile_controlnet"] is False


def test_inpaint_redo_detailer_disable_lora_false_roundtrips_distinct_from_none(
    storage: Storage,
):
    """Same `False`-vs-`None` distinction as `tile_controlnet` above, for the
    "Disable LoRAs for this detailer pass" checkbox."""
    storage.store_inpaint_redo(
        "result1", "file123", "a.png", b"mask-a", detailer_disable_lora=False
    )
    assert storage.get_inpaint_redo("result1")["detailer_disable_lora"] is False


def test_inpaint_redo_survives_reopen(tmp_path: Path):
    db_path = tmp_path / "state.sqlite3"
    s1 = Storage(db_path)
    s1.store_inpaint_redo("result1", "file123", "source.png", b"mask-bytes")
    s1.close()

    s2 = Storage(db_path)
    assert s2.get_inpaint_redo("result1") == {
        "source_file_id": "file123",
        "source_filename": "source.png",
        "mask_png": b"mask-bytes",
        "detail_prompt": None,
        "detail_negative_prompt": None,
        "detail_denoise": None,
        "tile_controlnet": None,
        "detailer_disable_lora": None,
    }
    s2.close()


# --- corrupt stored JSON blobs (M-9) ----------------------------------------


def _corrupt(storage: Storage, table: str, column: str) -> None:
    """Simulate a half-written cell (e.g. after a hard kill on a bind
    mount): every JSON read of that column must degrade, not raise."""
    storage._conn.execute(f"UPDATE {table} SET {column} = '{{broken'")
    storage._conn.commit()


def test_corrupt_override_degrades_to_empty(storage: Storage):
    storage.set_checkpoint(1, "ckpt.safetensors")
    storage.set_override_fields(1, "ckpt.safetensors", {"steps": 24})
    _corrupt(storage, "profile_override", "overrides_json")
    assert storage.get_override(1, "ckpt.safetensors") == {}
    # and the write path still works on top of the recovered empty value
    assert storage.set_override_fields(1, "ckpt.safetensors", {"steps": 12}) == {"steps": 12}


def test_corrupt_lora_and_strength_overrides_degrade_to_empty(storage: Storage):
    storage.set_checkpoint(1, "ckpt.safetensors")
    storage.set_lora_override(1, "ckpt.safetensors", "lora.safetensors", False)
    storage.set_lora_strength_override(
        1, "ckpt.safetensors", "lora.safetensors", "strength_model", 0.5
    )
    _corrupt(storage, "lora_override", "overrides_json")
    _corrupt(storage, "lora_strength_override", "overrides_json")
    assert storage.get_lora_overrides(1, "ckpt.safetensors") == {}
    assert storage.get_lora_strength_overrides(1, "ckpt.safetensors") == {}


def test_corrupt_pending_result_reads_as_expired(storage: Storage):
    storage.store_pending_result("r1", 1, "file123", "out.png", {"steps": 30})
    _corrupt(storage, "pending_result", "base_params_json")
    assert storage.get_pending_result("r1") is None


def test_corrupt_generation_snapshot_reads_as_expired(storage: Storage):
    storage.store_generation_snapshot("s1", 1, {"steps": 30})
    _corrupt(storage, "generation_snapshot", "params_json")
    assert storage.get_generation_snapshot("s1") is None


def test_corrupt_civitai_cache_keeps_the_row_with_empty_words(storage: Storage):
    storage.set_lora_civitai_cache(
        "lora.safetensors",
        "deadbeef",
        CivitaiLoraInfo(
            model_name="A", base_model="SDXL", trained_words=("a", "b"), civitai_url="https://x"
        ),
    )
    _corrupt(storage, "lora_civitai_cache", "trained_words_json")
    cached = storage.get_lora_civitai_cache("lora.safetensors")
    assert cached is not None
    assert cached["trained_words"] == []
    assert cached["model_name"] == "A"
