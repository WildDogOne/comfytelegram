"""Telegram-facing handlers: /start, /help, /model, plain-text generation
requests, and the inline-keyboard callbacks for model selection and
post-processing.

Shared objects (settings, the ComfyUI client, loaded profiles, storage)
live in `context.bot_data`, populated once at startup in `main.py`.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar

import aiohttp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from telegram import (
    Bot,
    CopyTextButton,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    Update,
    WebAppInfo,
)
from telegram.constants import InlineKeyboardButtonLimit, KeyboardButtonStyle
from telegram.error import BadRequest, TelegramError
from telegram.ext import Application, ContextTypes

from comfytelegram.analysis import (
    analyze_caption,
    analyze_caption_deep,
    analyze_tags,
)
from comfytelegram.artist_refs import (
    ArtistTags,
    artist_prompt_name,
    bake_artist_tags,
    default_tag_sources,
    drop_artist_names,
    extract_artist_tags,
    has_artist_tags,
    prompt_artist_names,
    reroll_artist_tags,
    roll_artist_tags,
    strip_artist_tags,
)
from comfytelegram.aspect_refs import (
    AspectRatio,
    extract_aspect_tag,
    size_for_aspect,
    strip_aspect_tags,
)
from comfytelegram.auth import (
    is_authorized,
    reject_if_unauthorized,
    reject_if_unauthorized_callback,
    validate_webapp_init_data,
)
from comfytelegram.callback_data import STALE_KEYBOARD_TOAST, parse_callback_data
from comfytelegram.comfy_client import (
    ComfyClient,
    ComfyUIError,
    JobProgress,
    NodeNotInstalledError,
)
from comfytelegram.fav_menu import handle_fav_edit_message
from comfytelegram.generation import (
    REGION_LORA_DEFAULT_DENOISE,
    GeneratedImage,
    add_sticker_outline,
    apply_region_loras,
    crop_block_reason,
    crop_transparent_margins,
    detect_people,
    generate,
    has_region_loras,
    kontext_edit,
    mask_to_png,
    post_process,
    region_area,
    region_lora_mask,
    remove_background,
    repeat,
    resolve_drawn_mask_denoise,
    resolve_live_upscale_defaults,
)
from comfytelegram.lora_discovery import reload_profiles_and_discover
from comfytelegram.lora_menu import handle_lora_custom_value_message
from comfytelegram.lora_refs import (
    apply_prompt_loras,
    extract_lora_tags,
    has_lora_tags,
    lora_suggestions,
    lora_tag_for_spec,
    resolve_detail_loras,
    resolve_region_loras,
    strip_lora_tags,
)
from comfytelegram.message_text import message_text
from comfytelegram.params_serde import (
    deserialize_generation_params,
    serialize_generation_params,
)
from comfytelegram.png_metadata import (
    build_metadata,
    embed_metadata,
    extract_comfy_graph,
    extract_metadata,
    extract_seed,
    is_png,
    summarize_graph,
)
from comfytelegram.pose import (
    Pose,
    PoseDataError,
    PoseImageError,
    canvas_size,
    default_person,
    normalize_pose_image,
    parse_pose_json,
    pose_size,
    render_pose,
)
from comfytelegram.pose_detect import detect_poses
from comfytelegram.profiles import (
    LoraDefault,
    ModelProfile,
    apply_checkpoint_switch,
    apply_lora_overrides,
    apply_lora_strength_overrides,
    apply_profile_override,
    join_nonempty,
    resolve_generation_params,
    resolve_profile,
)
from comfytelegram.progress import Status, start_chat_status, start_reply_status
from comfytelegram.prompt_refs import (
    NEGATIVE_BLOCK_SEP_RE,
    ReferenceExpander,
    UnknownReferenceError,
    has_references,
    reference_suggestions,
)
from comfytelegram.regional import (
    REGIONAL_HELP,
    REGIONAL_TEMPLATE,
    RegionalPromptError,
    expand_references,
    format_regional_prompt,
    is_regional_prompt,
    painted_regions,
    parse_regional_prompt,
)
from comfytelegram.safe_edit import edit_message_text_safely, edit_reply_markup_safely
from comfytelegram.segmentation import encode_image, sam_input_size
from comfytelegram.settings import Settings
from comfytelegram.settings_menu import handle_custom_value_message
from comfytelegram.storage import IMAGE_FORMAT_PNG, INPAINT_JOB_TTL_SECONDS, Storage
from comfytelegram.tags import TagDatabase, TagResult, TagSource, category_label
from comfytelegram.topics import peek_pending, pop_pending, set_pending
from comfytelegram.workflows import (
    BG_REMOVAL_MODEL,
    DrawnMaskHandDetailerParams,
    GenerationParams,
    KontextModelFiles,
    KontextParams,
    LoraSpec,
    ManualHandDetailerParams,
    RegionSpec,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Callback-data namespaces owned by this module (registered in `main.py`).
#: `POSTPROCESS_CALLBACK_PREFIX` is the shared prefix of every `pp:<kind>`
#: post-processing button; the three original kinds (`upscale`, `face`,
#: `hand`, plus `homogenize`) live as bare keys in
#: `POSTPROCESS_KEYBOARD_LABELS`/`POSTPROCESS_STATUS_LABELS` below.
POSTPROCESS_CALLBACK_PREFIX = "pp:"
MODEL_CALLBACK_PREFIX = "model:"
CHARACTER_CALLBACK_PREFIX = "char:"
POSTPROCESS_KEYBOARD_LABELS = {
    "upscale": "🔍 Upscale 4x",
    "homogenize": "🧵 Homogenize",
    "face": "✨ Face Detail",
    "hand": "🖐️ Hand Detail",
}
POSTPROCESS_STATUS_LABELS = {
    "upscale": "Upscaling",
    "homogenize": "Homogenizing",
    "face": "Refining face",
    "hand": "Refining hand",
}
ANALYZE_ONLY_CALLBACK_KIND = "analyze_only"
DEEP_ANALYZE_CALLBACK_KIND = "deep_analyze"
SHOW_PROMPT_CALLBACK_KIND = "show_prompt"
#: "📥 Download file" — re-sends this image as a Telegram *document*
#: rather than a photo. Telegram re-encodes every `sendPhoto` upload to
#: JPEG and drops all PNG chunks with it, so the copy the user can save
#: out of the chat normally carries none of the metadata
#: `png_metadata.embed_metadata` wrote — only the document path
#: preserves the bytes. That makes this the button that actually enables
#: archiving: download the file it sends, and re-uploading it later
#: (again as a file, not a photo) restores the full post-processing
#: keyboard via `document_message`, no database row required.
ARCHIVE_CALLBACK_KIND = "archive"
ANALYZE_PROMPT_CALLBACK_KIND = "analyze_prompt"
UPSCALE_CONFIRM_CALLBACK_KIND = "upscale_confirmed"
UPSCALE_CANCEL_CALLBACK_KIND = "upscale_cancelled"
#: "🔍 Upscale 4x" doesn't upscale immediately either — like "🖐️ Hand
#: Detail" below, it first asks whether to run with the checkpoint's live
#: profile defaults (see `resolve_live_upscale_defaults`) or a one-shot
#: custom denoise/tile-ControlNet-strength for just this image
#: (`_upscale_mode_keyboard`). `UPSCALE_DEFAULTS_CALLBACK_KIND` is
#: translated back to plain `"upscale"` right before the shared upscale/
#: face/hand block, the same way `HAND_AUTO_CALLBACK_KIND` is for `"hand"`,
#: so it takes the exact path a bare `"upscale"` tap used to (including the
#: `UPSCALE_CONFIRM_CALLBACK_KIND` already-large-image gate).
#: `UPSCALE_CUSTOM_CALLBACK_KIND` instead sets the `awaiting_upscale_custom`
#: one-field flag (see `_consume_awaiting_upscale_custom`) and asks for the
#: two values as a follow-up message — a one-shot override, never saved
#: anywhere, unlike a profile's own JSON-file defaults.
#: `UPSCALE_PROMPT_CALLBACK_KIND` sets the matching `awaiting_upscale_prompt`
#: flag (see `_consume_awaiting_upscale_prompt`) and first replies with a
#: copiable copy of just what the user typed (the raw positive/negative,
#: without the profile prefixes, character prompt or LoRA trigger words folded
#: in; regional rows and rows predating the raw fields get the built prompt
#: instead), then takes the next message as a replacement for it —
#: `_build_upscale_prompt` folds the additions back in, so the pass still runs
#: on the full prompt. Same one-shot, never-saved rule as the two numbers
#: above.
UPSCALE_DEFAULTS_CALLBACK_KIND = "upscale_defaults"
UPSCALE_CUSTOM_CALLBACK_KIND = "upscale_custom"
UPSCALE_PROMPT_CALLBACK_KIND = "upscale_prompt"
#: How long a "✏️ Prompt" entry stays armed. Every other text-entry flag here
#: is short-lived by construction (two numbers, a rename), but this one invites
#: a whole prompt, which is exactly what someone typing their *next* generation
#: prompt is doing — so past this window the flag is dropped and the message is
#: treated as the prompt it looks like, instead of silently becoming an upscale
#: of whichever image the entry happened to point at.
UPSCALE_PROMPT_ENTRY_TTL_SECONDS = 600
#: "🖐️ Hand Detail" doesn't post-process immediately — it asks auto vs.
#: manual first (see `_hand_mode_keyboard`), since the YOLO bbox detector
#: `HAND_AUTO_CALLBACK_KIND` runs often can't find a hand at all.
HAND_AUTO_CALLBACK_KIND = "hand_auto"
HAND_MANUAL_CALLBACK_KIND = "hand_manual"
#: A third `_hand_mode_keyboard` option, shown only when
#: `Settings.inpaint_relay_url` is configured — opens a Telegram WebApp
#: (see inpaint_relay/ at the repo root) for freehand mask drawing instead
#: of a fixed box. See `hand_draw_callback`/`poll_inpaint_jobs`.
HAND_DRAW_CALLBACK_KIND = "hand_draw"
#: Attached to a "🖌️ Draw Mask" result (both the first one, from
#: `_process_one_inpaint_job`, and every subsequent redo) — re-runs the
#: exact same source image and drawn mask through `post_process
#: (kind="hand_drawn")` again for a fresh seed/result, without having to
#: redraw the mask from scratch. See `storage.py`'s `inpaint_redo`.
HAND_REDO_CALLBACK_KIND = "hand_redo"
#: "🔁 x4" next to "🔁 Redo (same mask)" — runs `HAND_REDO_CALLBACK_KIND`'s
#: exact same re-run four times in a row (same source/mask, four fresh
#: seeds) instead of one, for pushing out a batch of quick revisions to
#: pick from without four separate taps. See `postprocess_callback`'s
#: `HAND_REDO4_CALLBACK_KIND`/`FIX_REDO4_CALLBACK_KIND` branch.
HAND_REDO4_CALLBACK_KIND = "hand_redo4"
#: General-purpose counterpart to `HAND_DRAW_CALLBACK_KIND`/
#: `HAND_REDO_CALLBACK_KIND` — "🩹 Fix Artifact" on `_post_process_keyboard`
#: itself rather than behind `_hand_mode_keyboard`'s submenu, since there's
#: no auto-detect/tap-a-point alternative for an arbitrary unwanted region
#: the way there is for a hand. Shares the exact same relay upload/poll/
#: redo machinery as the hand-drawn flow — see `_process_one_inpaint_job`,
#: `_run_drawn_mask_post_process`, `_send_drawn_mask_result_with_redo` —
#: differing only in which `post_process` kind ("fix_drawn" vs
#: "hand_drawn") and `DrawnMaskFixParams`/`DrawnMaskHandDetailerParams`
#: end up used, via `storage.py`'s `inpaint_job.kind` column.
FIX_DRAW_CALLBACK_KIND = "fix_draw"
FIX_REDO_CALLBACK_KIND = "fix_redo"
FIX_REDO4_CALLBACK_KIND = "fix_redo4"
#: "✏️ Detail Prompt" — a third relay-backed drawn-mask flow, alongside
#: "🖌️ Draw Mask"/"🩹 Fix Artifact": the WebApp editor it opens shows the
#: *same* canvas plus, on top of it, editable positive/negative/denoise
#: fields (`Job.mode="mask_prompt"` in inpaint_relay/server.py, vs. the
#: other two's plain `mode="mask"`) — draw the region, describe what should
#: happen there, tap Done once for both. What comes back
#: (`_process_one_inpaint_job`) runs immediately, exactly like the other
#: two — there's no save-for-later step. The prompt is deliberately
#: one-shot: it's specific to *that* mask (there's no way to say "five
#: fingers, no jewellery" about a region that hasn't been marked yet), so
#: unlike the scene-wide `GenerationParams.positive_prompt` nothing here
#: gets remembered on the image for a future, unrelated detailer tap — only
#: "🔁 Redo (same mask)" (`DETAIL_REDO_CALLBACK_KIND`) replays it, since a
#: redo is explicitly "run this exact mask+prompt again", and
#: `storage.py`'s `inpaint_redo` is where it's kept for that (see
#: `store_inpaint_redo`'s `detail_prompt`/`detail_negative_prompt`/
#: `detail_denoise`). Runs through Impact Pack's generic
#: `MaskToSEGS -> DetailerForEach` shape via `post_process(kind=
#: "hand_drawn")` — the same graph/params `DrawnMaskHandDetailerParams`
#: "🖌️ Draw Mask" already uses, reused here for an arbitrary region rather
#: than specifically a hand, since it's already generic (no bbox detector,
#: no hand-specific tuning beyond its default denoise/crop_factor) and its
#: moderate default denoise fits "refine per this description" better than
#: `DrawnMaskFixParams`' removal-oriented one. See
#: `generation.DETAIL_PROMPT_KINDS`.
DETAIL_PROMPT_CALLBACK_KIND = "detail_prompt"
DETAIL_REDO_CALLBACK_KIND = "detail_redo"
DETAIL_REDO4_CALLBACK_KIND = "detail_redo4"

#: "🎭 Region LoRAs" — under every image whose `/rp` regions carry their own
#: `<lora:…>` (`generation.has_region_loras`), including every image derived
#: from one, since post-processing keeps `full_params`. A region's LoRA
#: can't apply while sampling (one shared model), so it's applied after, by
#: a detailer pass over that region's character (`generation.
#: apply_region_lora`). The tap replies with `_region_lora_keyboard`: one
#: button per LoRA region (`REGION_LORA_CALLBACK_PREFIX`), which opens the
#: "✏️ Detail Prompt" editor with the suggested mask already drawn and the
#: region's prompt and LoRA tags filled in — check it, fix it, Done — plus
#: "🤖 All, automatically" for running every region unattended, which is
#: also what the `/settings` "🎭 Region LoRAs: Automatic" toggle does right
#: after generating. Carried across a keyboard page flip like the redo rows
#: (`_carried_extra_rows`), since rebuilding it would need the params.
REGION_LORAS_CALLBACK_KIND = "region_loras"
#: `rl:<result_id>:<region index>` / `rl:<result_id>:all` — see
#: `region_lora_callback`. Its own namespace for the same reason as
#: `HAND_POINT_CALLBACK_PREFIX`: it carries more than `pp:` parsing allows.
REGION_LORA_CALLBACK_PREFIX = "rl:"
REGION_LORA_ALL = "all"

#: "🎨 Paint Regions" (keyboard page 2) — open the mask editor in its
#: "regions" mode over this image as a layout guide: paint one character plus
#: roughly their half, the rest is the other region, a prompt for each.
#: Done starts a regional generation (`_run_paint_regions_job`) with this
#: image's checkpoint, size and — for a plain txt2img — seed, so the new
#: picture tends to keep the layout the painting was drawn over. The editor
#: opens with the left half painted (or this image's own first region, when
#: it already has regions), so the default is `/rp`'s `[left]`/`[right]` and
#: only the line where the characters meet needs correcting. Unlike the
#: other relay flows this is a fresh generation, not post-processing, so
#: its `inpaint_job.kind` (`PAINT_REGIONS_JOB_KIND`) is handled outside
#: `_DRAWN_MASK_KINDS`.
PAINT_REGIONS_CALLBACK_KIND = "paint_regions"
PAINT_REGIONS_JOB_KIND = "regions"

#: "🦴 Copy pose" (keyboard page 2) — detect everyone's pose in this image
#: and make it the chat's `/pose`, for more pictures in the same pose
#: (`_set_pose_from_image`).
COPY_POSE_CALLBACK_KIND = "copy_pose"

#: "✂️ Remove BG", "⭕ Outline" and "🔲 Crop" (keyboard page 2) — the sticker
#: workflow, deliberately split into three buttons rather than one "do
#: everything" pass: the cutout can be checked on its own before anything gets
#: an outline, and the outline pass reuses the cutout's alpha channel instead
#: of segmenting a second time (`workflows.build_bg_removal` /
#: `build_sticker_outline`). "✂️ Remove BG" runs immediately — nothing to
#: tune. "⭕ Outline" first checks the image actually has alpha
#: (`_has_alpha`) and asks for the border width
#: (`_outline_width_keyboard`); the width kinds run it
#: (`_run_cutout_and_send`). Widths are fractions of the source image's
#: shorter side, so the border reads the same on a 512px draft and a 4x
#: upscale. "🔲 Crop" (`CROP_CALLBACK_KIND`) trims the transparent margin a
#: cutout leaves around the subject, aspect ratio unchanged — also immediate,
#: also alpha-gated, and the only one of the three that never touches ComfyUI
#: (`generation.crop_transparent_margins`).
BG_REMOVE_CALLBACK_KIND = "remove_bg"
OUTLINE_CALLBACK_KIND = "outline"
CROP_CALLBACK_KIND = "crop"
#: kind -> (outline as a fraction of the shorter image side, button label).
OUTLINE_WIDTH_CALLBACK_KINDS = {
    "outline_thin": (0.0075, "Thin"),
    "outline_medium": (0.015, "Medium"),
    "outline_thick": (0.03, "Thick"),
}
#: Telegram's hard cap on sticker files (docs: "WebP, up to 100KB"). The
#: 512x512/quality ladder in `_to_telegram_sticker` aims under it; over
#: Telegram's cap the sticker send is skipped, not the whole result.
TELEGRAM_STICKER_SIZE_LIMIT = 100_000
#: Ceiling on the white outline in source pixels. The width kinds scale it
#: off the image, but core `GrowMask` runs scipy `grey_dilation` once *per
#: expand pixel* over the full-size mask — a 4096px image at 0.03 is
#: already 123px of expand, and an 8192px one would be 246 — running for
#: minutes, and neither BiRefNet nor GrowMask emits progress events, so
#: the status message would just sit frozen. The cap only binds above
#: ~4267px (Thick = 0.03 of the shorter side), and 128px is still ~3% of
#: a 4096px side, so the three widths stay distinguishable at the top of
#: the range.
_OUTLINE_MAX_PX = 128

#: "🪄 Kontext Edit" — an instruction-driven FLUX.1 Kontext edit of the whole
#: image (`generation.kontext_edit`). The tap only asks for the instruction;
#: the follow-up text message is consumed by `_consume_awaiting_kontext`,
#: same one-field-flag pattern as "⚙️ Customize" upscale.
KONTEXT_CALLBACK_KIND = "kontext"
KONTEXT_CANCEL_CALLBACK_DATA = "kontext:cancel"
#: The redo row under every Kontext result, both against the same
#: *pre-edit* source (see `storage.py`'s `kontext_redo`) and chaining like
#: "🔁 Redo (same mask)": "🔁 Same prompt" re-runs the stored instruction
#: for a fresh seed; "✏️ New prompt" asks for a different instruction first
#: (consumed by `_consume_awaiting_kontext`, same as a fresh edit).
KONTEXT_REDO_CALLBACK_KIND = "kontext_redo"
KONTEXT_REDO_NEW_CALLBACK_KIND = "kontext_redo_new"
#: The two answers to "🪄 Kontext Edit"'s follow-up question (see
#: `_kontext_mode_keyboard`): "🖼️ Whole image" is the old one-field flow —
#: `_ask_kontext_instruction` right away — and "🎨 Paint a region" opens the
#: inpaint relay's mask editor over the image (`_open_mask_editor`, job kind
#: `KONTEXT_JOB_KIND`, handled outside `_DRAWN_MASK_KINDS` in
#: `_process_one_inpaint_job` like `PAINT_REGIONS_JOB_KIND` is). The painted
#: flow reuses the "✏️ Detail Prompt" editor (`mode="mask_prompt"`) rather
#: than adding a relay mode of its own: its positive field is the Kontext
#: instruction, submitted with the mask in one Done tap, and the edit runs
#: crop-and-stitch on just that region (`generation.kontext_edit`'s
#: `mask_png`) — chat only asks for the instruction if that field was left
#: blank (`_ask_kontext_painted_instruction`).
KONTEXT_WHOLE_CALLBACK_KIND = "kontext_whole"
KONTEXT_PAINT_CALLBACK_KIND = "kontext_paint"
#: `inpaint_job.kind` for a "🎨 Paint a region" Kontext job.
KONTEXT_JOB_KIND = "kontext"

#: What `storage.py`'s `inpaint_job.kind`/a drawn-mask redo tap actually
#: means in terms of `generation.post_process`'s API — looked up by
#: `_process_one_inpaint_job` (from the stored job row) and
#: `postprocess_callback`'s `*_REDO_CALLBACK_KIND`/`*_REDO4_CALLBACK_KIND`
#: branches (from which callback fired) so every end of the drawn-mask flow
#: shares one place that knows "hand" means `post_process(kind=
#: "hand_drawn")` plus a "Refining hand" label and
#: `HAND_REDO_CALLBACK_KIND`/`HAND_REDO4_CALLBACK_KIND`'s redo buttons,
#: "fix" means `"fix_drawn")`/"Fixing artifact"/`FIX_REDO_CALLBACK_KIND`/
#: `FIX_REDO4_CALLBACK_KIND`, and "detail" means `"hand_drawn")` again (see
#: `DETAIL_PROMPT_CALLBACK_KIND`) but labeled "Detailing" with its own
#: `DETAIL_REDO_CALLBACK_KIND`/`DETAIL_REDO4_CALLBACK_KIND` redo buttons.
#: `is_detail_prompt` is this same table's answer to the one thing
#: `post_process_kind` alone can't say — "hand" and "detail" share the
#: identical `post_process_kind="hand_drawn")`, but only "detail" is
#: actually the "✏️ Detail Prompt" flow `generation.post_process`'s own
#: `is_detail_prompt` parameter gates the tile-ControlNet experiment on
#: (`ModelProfile.detail_prompt_tile_controlnet`) — see that parameter's
#: docstring for why `post_process_kind` alone can't already tell them
#: apart.
_DRAWN_MASK_KINDS: dict[str, dict[str, Any]] = {
    "hand": {
        "name": "hand",
        "post_process_kind": "hand_drawn",
        "label": "Refining hand",
        "redo_callback_kind": HAND_REDO_CALLBACK_KIND,
        "redo4_callback_kind": HAND_REDO4_CALLBACK_KIND,
        "is_detail_prompt": False,
    },
    "fix": {
        "name": "fix",
        "post_process_kind": "fix_drawn",
        "label": "Fixing artifact",
        "redo_callback_kind": FIX_REDO_CALLBACK_KIND,
        "redo4_callback_kind": FIX_REDO4_CALLBACK_KIND,
        "is_detail_prompt": False,
    },
    "detail": {
        "name": "detail",
        "post_process_kind": "hand_drawn",
        "label": "Detailing",
        "redo_callback_kind": DETAIL_REDO_CALLBACK_KIND,
        "redo4_callback_kind": DETAIL_REDO4_CALLBACK_KIND,
        "is_detail_prompt": True,
    },
}
#: How many revisions "🔁 x4" produces in one tap.
DRAWN_MASK_REDO4_COUNT = 4
#: How many of those runs are in ComfyUI's queue at once — see
#: `_run_drawn_mask_redos`.
DRAWN_MASK_REDO_IN_FLIGHT = 2
#: "🎚️ Redo…" — the third button on a drawn-mask result's redo row: the
#: same "🔁 Redo (same mask)" re-run, but with a denoise picked first
#: instead of replaying the stored one. Its own namespace rather than `pp:`
#: because a picked value has to ride in the callback data alongside the
#: `_DRAWN_MASK_KINDS` name and `result_id`, same reasoning as
#: `HAND_POINT_CALLBACK_PREFIX`: `rt:<mask kind>:<result_id>` opens the
#: picker, `rt:<mask kind>:<result_id>:<value>` runs it (`value` a float,
#: or `REDO_TWEAK_CUSTOM`/`REDO_TWEAK_CLOSE`). The kind has to be carried
#: explicitly since `inpaint_redo` doesn't record which drawn-mask flow
#: made a mask (see `_carried_extra_rows`). The picked denoise is stored
#: with the new result's own `inpaint_redo` row, so a plain "🔁 Redo" of
#: *that* result replays it — tweaking is sticky down the chain, not
#: one-shot. See `redo_tweak_callback`.
REDO_TWEAK_CALLBACK_PREFIX = "rt:"
REDO_TWEAK_CUSTOM = "custom"
REDO_TWEAK_CLOSE = "close"
#: The picker's preset grid — `REDO_TWEAK_PRESETS_PER_ROW` per row.
REDO_TWEAK_DENOISE_PRESETS = (
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
)
REDO_TWEAK_PRESETS_PER_ROW = 5
#: Timeout for the *small* outbound calls to inpaint_relay (poll, delete) —
#: it's a small, same-purpose-built service the bot fully controls the
#: deployment of, so a slow/unreachable relay should fail fast rather than
#: hang a poller tick or a button tap. These carry no request body worth
#: mentioning, so a short total is exactly right for them.
_INPAINT_RELAY_TIMEOUT = aiohttp.ClientTimeout(total=15)

#: `_relay_create_job`'s own timeout, which the short one above is *not*
#: right for: that POST's body is a full-resolution source PNG, routinely
#: ~20MB after an upscale, going to a relay on a different, public host.
#: `total` covers uploading the body too, so a 15s total demanded ~10
#: Mbit/s sustained and otherwise aborted mid-upload — seen live as
#: `asyncio.CancelledError` here and `starlette.requests.ClientDisconnect`
#: in the relay's log, three taps in a row, each failing at exactly 15.000s.
#: `connect` stays short so a genuinely unreachable relay still fails fast
#: (the property the shared timeout was really there for); `total` is
#: generous because the only thing it now bounds is an upload that has
#: stopped making progress.
_INPAINT_RELAY_UPLOAD_TIMEOUT = aiohttp.ClientTimeout(total=300, connect=15)
#: Default grid resolution for "✋ Tap to mark" (see `_draw_hand_point_grid`/
#: `_hand_point_keyboard`) — coarse enough to keep the keyboard to
#: `HAND_POINT_GRID_SIZE` rows of `HAND_POINT_GRID_SIZE` buttons each. A hand
#: that lands on a cell corner (split across up to 4 tiles) can still miss
#: at this density — `HAND_POINT_GRID_SIZE_FINE`/`_hand_point_density_keyboard`
#: is the escape hatch for that.
HAND_POINT_GRID_SIZE = 4
#: Denser alternative grid, one "🔍 Finer grid" tap away (see
#: `_hand_point_keyboard`/`hand_point_density_callback`) — 8x8 still fits
#: Telegram's 8-buttons-per-row cap exactly, so it needs no extra paging.
HAND_POINT_GRID_SIZE_FINE = 8
#: `ManualHandDetailerParams.box_size_frac` is sized for `HAND_POINT_GRID_SIZE`
#: (deliberately bigger than one cell, for tap-precision margin — see its
#: docstring); scaled by `HAND_POINT_GRID_SIZE / grid_size` so the finer grid
#: marks a correspondingly smaller region instead of still inpainting ~35% of
#: the image regardless of which cell was tapped (see `hand_point_callback`).
HAND_POINT_BOX_SIZE_FRAC_BASE = ManualHandDetailerParams().box_size_frac * HAND_POINT_GRID_SIZE
#: Callback_data prefix for a tapped grid cell
#: (`hp:<result_id>:<grid_size>:<row>:<col>`) — its own namespace, separate
#: from `pp:`, so `postprocess_callback`'s `query.data.split(":", 2)` parsing
#: doesn't need to account for the extra grid_size/row/col fields (see
#: `hand_point_callback`, registered on this in main.py).
HAND_POINT_CALLBACK_PREFIX = "hp:"
#: Callback_data prefix for the "🔍 Finer grid" button
#: (`hpz:<result_id>:<grid_size>`) — re-renders the same source image at a
#: denser grid (see `hand_point_density_callback`, registered on this in
#: main.py). Its own namespace rather than folding into `HAND_POINT_CALLBACK_PREFIX`
#: since it carries no row/col.
HAND_POINT_DENSITY_CALLBACK_PREFIX = "hpz:"
#: `pp:<SWITCH_MODEL_CALLBACK_KIND>:<result_id>` on `_post_process_keyboard`
#: opens a checkpoint picker for switching *this image's* working checkpoint
#: from this point onward (see `profiles.apply_checkpoint_switch`) — for a
#: checkpoint whose own generation/upscale quality is fine but whose
#: detailer pass isn't (the motivating case: generate/upscale with one
#: checkpoint, detail with another). Picker taps land on
#: `SWITCH_MODEL_PICK_CALLBACK_PREFIX`, their own namespace (not `pp:`)
#: since they carry a checkpoint-list index alongside `result_id` — same
#: reasoning as `HAND_POINT_CALLBACK_PREFIX`.
SWITCH_MODEL_CALLBACK_KIND = "switch_model"
SWITCH_MODEL_PICK_CALLBACK_PREFIX = "swm:"
#: `pp:<LORA_SWITCH_CALLBACK_KIND>:<result_id>` opens a lightweight on/off
#: LoRA toggle screen for *this image's own current checkpoint* (whatever
#: `SWITCH_MODEL_CALLBACK_KIND` last set it to, or the original one if never
#: switched) — the follow-up to switching models, since the previous
#: checkpoint's LoRAs get reset to the new checkpoint's own
#: `default_enabled` set (see `apply_checkpoint_switch`) rather than
#: carried over unvalidated. Deliberately not the full `/lora` menu
#: (`lora_menu.py`) reused as-is: that module is hardwired to the chat's
#: *currently-selected* checkpoint (`storage.get_checkpoint`), not
#: necessarily this specific image's — generalizing it to target an
#: arbitrary checkpoint would mean threading one through every one of its
#: existing `lr:` sub-screens (strength editing, CivitAI info) for a much
#: simpler need here: no strength editing, no persistence beyond this one
#: image. Toggle taps land on `LORA_SWITCH_TOGGLE_CALLBACK_PREFIX`, their
#: own namespace, carrying the in-progress selection as a bitmask
#: (`profile.loras`' own stable list order — see `lora_menu.py`'s own
#: docstring for why that ordering is safe to rely on) directly in the
#: callback data rather than in `chat_data`, the same "state rides in the
#: callback, not chat_data" convention `_post_process_keyboard`'s own
#: paging uses.
LORA_SWITCH_CALLBACK_KIND = "switch_loras"
LORA_SWITCH_TOGGLE_CALLBACK_PREFIX = "swl:"
AGAIN_CALLBACK_PREFIX = "again:"
#: "▶️ Stream" on the same "Done" message as "🔁 Generate Again" — same
#: `snapshot_id` scoping, but instead of one more batch it starts a `/stream`
#: run from the snapshot's frozen params (`stream_from_snapshot_callback`).
#: Registered *before* `AGAIN_CALLBACK_PREFIX` in `main.py` so this longer
#: prefix wins the callback.
AGAIN_STREAM_CALLBACK_PREFIX = "again:stream:"
#: "🎨 New Artist" on the same "Done" message — same `snapshot_id` scoping, but
#: it re-rolls the `<ra>` artists of that snapshot's prompt
#: (`reroll_artist_callback`) instead of repeating the artist it drew. Also
#: shares `AGAIN_CALLBACK_PREFIX`'s handler pattern, so it is registered
#: before it.
AGAIN_ARTIST_CALLBACK_PREFIX = "again:artist:"
GENERATE_FROM_PROMPT_CALLBACK_PREFIX = "genp:"
STREAM_CANCEL_CALLBACK_DATA = "stream:cancel"
RP_CANCEL_CALLBACK_DATA = "rp:cancel"
POSE_CALLBACK_PREFIX = "pose:"
POSE_CANCEL_CALLBACK_DATA = "pose:cancel"
POSE_CLEAR_CALLBACK_DATA = "pose:clear"
#: `/pose`'s "✏️ Edit pose"/"🦴 Pose editor" — open the chat's current pose in
#: inpaint_relay's skeleton editor (`_open_pose_editor_for_chat`).
POSE_EDIT_CALLBACK_DATA = "pose:edit"
#: `inpaint_job.kind` for a pose-editor job. It has no source image to
#: post-process (`result_id` is ""), so `_process_one_inpaint_job` hands it
#: to `_run_pose_job` before looking one up.
POSE_JOB_KIND = "pose"
#: "🦴 Pose strength…" — under every image generated with a pose
#: (`_pose_strength_rows`): `pp:pose_strength:<result_id>` opens a picker
#: of `POSE_STRENGTH_PRESETS`, whose buttons are `ps:<target>:<value>` (or
#: `POSE_STRENGTH_CUSTOM`/`POSE_STRENGTH_CLOSE`). A `result_id` target
#: re-renders that image at the picked strength on the same noise
#: (`_run_pose_strength_redo`) and leaves the chat's setting alone — the
#: strength belongs to that image (its `full_params`, so its own "🔁
#: Generate Again"/next pick start from it), like "🎚️ Redo…"'s denoise.
#: `POSE_STRENGTH_CHAT_TARGET` (the `/pose` reply's "🎚 Strength") is the
#: one place that sets the chat's strength for new images
#: (`storage.set_pose_strength`).
POSE_STRENGTH_CALLBACK_KIND = "pose_strength"
POSE_STRENGTH_CALLBACK_PREFIX = "ps:"
POSE_STRENGTH_CHAT_TARGET = "chat"
POSE_STRENGTH_CUSTOM = "custom"
POSE_STRENGTH_CLOSE = "close"
#: An image's picker is multi-select (`_pose_strength_keyboard`):
#: `ps:<result_id>:t:<mask>` re-ticks it, `ps:<result_id>:go:<mask>`
#: renders every ticked strength.
POSE_STRENGTH_TOGGLE = "t"
POSE_STRENGTH_SEND = "go"
POSE_STRENGTH_PRESETS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
POSE_STRENGTH_PRESETS_PER_ROW = 4
#: Highest strength a typed value may be — ControlNet takes more than 1,
#: but past this it only burns the skeleton into the picture.
POSE_STRENGTH_MAX = 2.0
CHARACTER_EDIT_CANCEL_CALLBACK_DATA = "char:edit_cancel"
CHARACTER_RENAME_CANCEL_CALLBACK_DATA = "char:rename_cancel"

#: Hard ceiling on how many images a single "/stream" run can produce, even
#: if nobody sends "/stop" — a safety net against an unattended chat quietly
#: burning GPU time (and Telegram API calls) forever.
STREAM_HARD_LIMIT = 100

CHARACTER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

#: A leading "danbooru:"/"e621:" on a `/tags`/`/tagcheck` query overrides
#: the checkpoint-profile-driven dictionary choice — see `_resolve_tag_sources`.
_TAG_SOURCE_PREFIX_RE = re.compile(r"^(danbooru|e621):\s*", re.IGNORECASE)

#: Hard ceiling on how many comma-separated tokens a single `/tagcheck` call
#: processes — a full paragraph pasted by mistake shouldn't produce a
#: thousand-line reply.
TAGCHECK_TOKEN_LIMIT = 60

CHARACTER_HELP = (
    "Save a reusable character design so you don't have to retype its "
    "description every time:\n"
    "/character save <name> | <positive prompt> [| <negative prompt>]\n"
    "/character delete <name>\n"
    "/characters — list saved characters, activate one, or ✏️ edit/🔤 rename it\n\n"
    "While a character is active, its prompt is folded into every image "
    "you generate until you switch or clear it. Or write $name anywhere in a "
    "prompt (also in regional prompts and ✏️ Detail Prompt) to insert it there."
)

# Minimum interval between one job's progress updates (a draft in a private
# chat, an edit of its status message elsewhere — see `progress.py`), to
# stay well under Telegram's per-chat rate limits — a 40-step job would
# otherwise fire 40 updates in a few seconds.
PROGRESS_EDIT_INTERVAL = 2.0

# Telegram's hard limit for sendPhoto is exactly 10485760 bytes (10 MiB) — a
# 4x upscale of a 1024px SDXL image routinely lands around 14-15MB as a PNG.
# Stay under it with margin, and fall back to sendDocument (up to 50MB,
# uncompressed) for anything bigger rather than silently failing.
TELEGRAM_PHOTO_SIZE_LIMIT = 10_000_000

# A 4x upscale of an image already at or beyond this size (long edge, in
# pixels) produces a very large, slow render — usually a sign the tapped
# image was already upscaled (its own "🔍 Upscale 4x" button doesn't know
# that), not something intentional. Gated behind an explicit confirmation
# instead of running immediately — see `postprocess_callback`'s
# `UPSCALE_CONFIRM_CALLBACK_KIND` branch.
UPSCALE_CONFIRM_THRESHOLD_PX = 2000

# Long-edge cap (pixels) for the "✋ Tap to mark" grid preview (see
# `_draw_hand_point_grid`) — it's only there to pick a cell, not a final
# result, so it's downscaled before the grid/labels are drawn onto it. An
# already-upscaled source (e.g. a 4x-upscale run through Hand Detail again)
# can otherwise render a gridded PNG past TELEGRAM_PHOTO_SIZE_LIMIT, which
# `reply_photo` (unlike `_send_result_image`) has no oversize fallback for.
HAND_POINT_PREVIEW_MAX_DIM = 1280

#: Persistent custom keyboard (replaces the device's own keyboard for the
#: whole chat, not an inline button on one message — see `_STREAMING_KEYBOARD`
#: below for why that distinction matters) listing every top-level command.
#: Installed on `/start` and restored by `_finish_stream` once a `/stream`
#: run ends, so the chat always shows *either* this or `_STREAMING_KEYBOARD`,
#: never both and never neither.
_MAIN_KEYBOARD = ReplyKeyboardMarkup(
    [["/model", "/settings"], ["/characters", "/favs"], ["/stream", "/rp"], ["/pose", "/help"]],
    resize_keyboard=True,
)

#: Swapped in for the duration of a "/stream" run (see `_run_stream`) — while
#: streaming, commands like /model or /settings would just add confusion (or
#: race the stream's own checkpoint/profile resolution), so the keyboard is
#: pared down to the one action that's actually valid: stopping it. Tapping
#: it just sends the text "/stop" as an ordinary message, which
#: `stop_command`'s existing CommandHandler picks up like any other typed
#: "/stop".
_STREAMING_KEYBOARD = ReplyKeyboardMarkup(
    [[KeyboardButton("/stop", style=KeyboardButtonStyle.DANGER)]], resize_keyboard=True
)


# Button colours (Bot API 9.4 `style`) are kept sparse so they still mean
# something: green (`SUCCESS`) for the button that starts or confirms the
# work a message is about, red (`DANGER`) for deleting, clearing or
# resetting, and blue (`PRIMARY`) for the current choice in a picker that
# already marks it with "•"/"✅". Clients that predate `style` ignore it.
def _current_style(is_current: bool) -> str | None:
    """`style` for one option in a picker: blue for the current one."""
    return KeyboardButtonStyle.PRIMARY if is_current else None


#: `_post_process_keyboard`'s page-1 rows group like with like rather than
#: ranking by frequency: the two whole-frame operations (a 4x upscale
#: scales everything, and "🩹 Fix Artifact" is the general-purpose repair,
#: tied to no particular subject), then the region detailers, then the two
#: buttons that hand something back. The detailer row is the one that runs
#: three wide, because "✏️ Detail Prompt" is closely related to them (all
#: three end up refining one region of the image) and nowhere else fits
#: better; the rest stay at two per row, since a full row of
#: `POSTPROCESS_KEYBOARD_LABELS`-length labels is cramped on a phone
#: screen.
_DETAILER_KINDS = ("face", "hand")

#: Which page of `_post_process_keyboard` a `pp:` tap is asking to show.
#: The page rides in the callback data rather than in `chat_data`, so it
#: survives a restart exactly like every other button here, and two images
#: on screen can sit on different pages without interfering.
MORE_CALLBACK_KIND = "more"
BACK_CALLBACK_KIND = "back"

#: The redo buttons `_send_drawn_mask_result_with_redo` appends below the
#: standard keyboard. `_carried_extra_rows` re-attaches them when the page
#: is flipped, so a drawn-mask result doesn't lose them on the way to
#: page 2 and back — see `postprocess_callback`'s `MORE_CALLBACK_KIND`
#: branch, which has no other way to know a given result has them.
_REDO_CALLBACK_KINDS = frozenset(
    {
        HAND_REDO_CALLBACK_KIND,
        HAND_REDO4_CALLBACK_KIND,
        FIX_REDO_CALLBACK_KIND,
        FIX_REDO4_CALLBACK_KIND,
        DETAIL_REDO_CALLBACK_KIND,
        DETAIL_REDO4_CALLBACK_KIND,
        KONTEXT_REDO_CALLBACK_KIND,
        KONTEXT_REDO_NEW_CALLBACK_KIND,
        REGION_LORAS_CALLBACK_KIND,
        POSE_STRENGTH_CALLBACK_KIND,
    }
)

#: Every `pp:` kind `postprocess_callback`'s dispatch understands — the
#: three original keyboard kinds (the `POSTPROCESS_KEYBOARD_LABELS`/
#: `POSTPROCESS_STATUS_LABELS` keys), every `*_CALLBACK_KIND` constant it
#: branches on, and the paging/redo extras. A tap whose kind isn't in here
#: (a button from an older build of this bot) gets a toast, instead of
#: falling through to the generic `post_process()` tail and surfacing as a
#: misleading red "post-processing failed".
POSTPROCESS_CALLBACK_KINDS = frozenset(
    {
        *POSTPROCESS_KEYBOARD_LABELS,
        *POSTPROCESS_STATUS_LABELS,
        MORE_CALLBACK_KIND,
        BACK_CALLBACK_KIND,
        ANALYZE_ONLY_CALLBACK_KIND,
        DEEP_ANALYZE_CALLBACK_KIND,
        SHOW_PROMPT_CALLBACK_KIND,
        ANALYZE_PROMPT_CALLBACK_KIND,
        ARCHIVE_CALLBACK_KIND,
        UPSCALE_CONFIRM_CALLBACK_KIND,
        UPSCALE_CANCEL_CALLBACK_KIND,
        UPSCALE_DEFAULTS_CALLBACK_KIND,
        UPSCALE_CUSTOM_CALLBACK_KIND,
        UPSCALE_PROMPT_CALLBACK_KIND,
        HAND_AUTO_CALLBACK_KIND,
        HAND_MANUAL_CALLBACK_KIND,
        HAND_DRAW_CALLBACK_KIND,
        FIX_DRAW_CALLBACK_KIND,
        DETAIL_PROMPT_CALLBACK_KIND,
        SWITCH_MODEL_CALLBACK_KIND,
        LORA_SWITCH_CALLBACK_KIND,
        KONTEXT_CALLBACK_KIND,
        KONTEXT_WHOLE_CALLBACK_KIND,
        KONTEXT_PAINT_CALLBACK_KIND,
        BG_REMOVE_CALLBACK_KIND,
        OUTLINE_CALLBACK_KIND,
        *OUTLINE_WIDTH_CALLBACK_KINDS,
        CROP_CALLBACK_KIND,
        COPY_POSE_CALLBACK_KIND,
        PAINT_REGIONS_CALLBACK_KIND,
        *_REDO_CALLBACK_KINDS,
    }
)


def _post_process_keyboard(result_id: str, page: int = 1) -> InlineKeyboardMarkup:
    """The keyboard attached to a generated/post-processed image, in two
    pages toggled in place by "⋯ More"/"‹ Back" (`MORE_CALLBACK_KIND`/
    `BACK_CALLBACK_KIND`), all scoped to `result_id` (see `storage.py`'s
    `pending_result`).

    Page 1 is what gets tapped while actually working an image: 🔍 Upscale
    4x, 🩹 Fix Artifact and 🪄 Kontext Edit (the three whole-frame
    operations), then the ✨ Face / 🖐️ Hand detailers with
    ✏️ Detail Prompt beside them (a third, general-purpose region-detail
    action — draw a mask, describe it, run immediately — that belongs with
    the other two more than anywhere else on the keyboard), then
    📥 Download file and 🐛 Show Prompt. Page 2 holds the rest — 🎨 Paint
    Regions and 🦴 Copy pose (both about a new generation rather than work
    on this one), 🧵 Homogenize,
    the three analyzers, ✂️ Remove BG / ⭕ Outline / 🔲 Crop (see
    `BG_REMOVE_CALLBACK_KIND` — output variants rather than another
    refinement of the same image, so they sit with the page-2 one-offs),
    and 🔀 Switch Model / 🎛 LoRAs (see
    `SWITCH_MODEL_CALLBACK_KIND`/`LORA_SWITCH_CALLBACK_KIND` — deliberately
    page 2, not 1: switching a checkpoint mid-pipeline is a rare, deliberate
    choice, not something tapped while routinely working an image). The
    split is one tap deep and reversible, which is the
    point: ten buttons under every image (and every image *derived* from
    it, stacking down the scrollback) had turned a working keyboard into a
    wall.

    Two things that look like they belong together but don't:
    "🖐️ Hand Detail" doesn't post-process on this tap alone — see
    `postprocess_callback`'s `"hand"` branch for the auto/manual/draw choice
    it replies with instead. And "🩹 Fix Artifact" is shown unconditionally
    even when `Settings.inpaint_relay_url` isn't configured (unlike
    `_hand_mode_keyboard`'s "🖌️ Draw Mask" row, which is), because this
    keyboard has no access to `Settings` — every caller of
    `_send_and_store_result`/`_send_and_store_bot_result` would have to
    thread it through just for that — so `postprocess_callback`'s
    `FIX_DRAW_CALLBACK_KIND` branch checks and reports "not configured" at
    tap time instead."""
    if page == 2:
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "🎨 Paint Regions",
                        callback_data=f"pp:{PAINT_REGIONS_CALLBACK_KIND}:{result_id}",
                    ),
                    InlineKeyboardButton(
                        "🦴 Copy pose",
                        callback_data=f"pp:{COPY_POSE_CALLBACK_KIND}:{result_id}",
                    ),
                ],
                [
                    InlineKeyboardButton(
                        POSTPROCESS_KEYBOARD_LABELS["homogenize"],
                        callback_data=f"pp:homogenize:{result_id}",
                    ),
                    InlineKeyboardButton(
                        "🏷️ Analyze Image",
                        callback_data=f"pp:{ANALYZE_ONLY_CALLBACK_KIND}:{result_id}",
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "🔎 Deep Analyze",
                        callback_data=f"pp:{DEEP_ANALYZE_CALLBACK_KIND}:{result_id}",
                    ),
                    InlineKeyboardButton(
                        "🔬 Analyze Prompt",
                        callback_data=f"pp:{ANALYZE_PROMPT_CALLBACK_KIND}:{result_id}",
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "✂️ Remove BG",
                        callback_data=f"pp:{BG_REMOVE_CALLBACK_KIND}:{result_id}",
                    ),
                    InlineKeyboardButton(
                        "⭕ Outline", callback_data=f"pp:{OUTLINE_CALLBACK_KIND}:{result_id}"
                    ),
                    InlineKeyboardButton(
                        "🔲 Crop", callback_data=f"pp:{CROP_CALLBACK_KIND}:{result_id}"
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "🔀 Switch Model",
                        callback_data=f"pp:{SWITCH_MODEL_CALLBACK_KIND}:{result_id}",
                    ),
                    InlineKeyboardButton(
                        "🎛 LoRAs",
                        callback_data=f"pp:{LORA_SWITCH_CALLBACK_KIND}:{result_id}",
                    ),
                ],
                [
                    InlineKeyboardButton(
                        "‹ Back", callback_data=f"pp:{BACK_CALLBACK_KIND}:{result_id}"
                    )
                ],
            ]
        )
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    POSTPROCESS_KEYBOARD_LABELS["upscale"],
                    callback_data=f"pp:upscale:{result_id}",
                ),
                InlineKeyboardButton(
                    "🩹 Fix Artifact", callback_data=f"pp:{FIX_DRAW_CALLBACK_KIND}:{result_id}"
                ),
                InlineKeyboardButton(
                    "🪄 Kontext Edit", callback_data=f"pp:{KONTEXT_CALLBACK_KIND}:{result_id}"
                ),
            ],
            [
                *(
                    InlineKeyboardButton(
                        POSTPROCESS_KEYBOARD_LABELS[kind], callback_data=f"pp:{kind}:{result_id}"
                    )
                    for kind in _DETAILER_KINDS
                ),
                InlineKeyboardButton(
                    "✏️ Detail Prompt",
                    callback_data=f"pp:{DETAIL_PROMPT_CALLBACK_KIND}:{result_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    "📥 Download file", callback_data=f"pp:{ARCHIVE_CALLBACK_KIND}:{result_id}"
                ),
                InlineKeyboardButton(
                    "🐛 Show Prompt", callback_data=f"pp:{SHOW_PROMPT_CALLBACK_KIND}:{result_id}"
                ),
            ],
            [InlineKeyboardButton("⋯ More", callback_data=f"pp:{MORE_CALLBACK_KIND}:{result_id}")],
        ]
    )


def _lora_switch_keyboard(
    result_id: str, loras: list[LoraDefault], mask: int
) -> InlineKeyboardMarkup:
    """One row per `loras` entry (a ✅/◻️ toggle, same icon convention as
    `lora_menu.py`'s own `_home_keyboard`) plus an Apply/Cancel row. `mask`
    (the in-progress selection, one bit per `loras` index) rides in every
    button's own callback data rather than `chat_data` — a toggle tap
    re-renders this exact keyboard with the flipped bit already baked in,
    so there's no server-side state to go stale or leak between chats.
    `loras`' index order must match whatever `mask` was built against
    (`profile.loras`' own stable list order — loaded once at startup, never
    reordered mid-request, same guarantee `lora_menu.py` relies on for its
    own index-keyed callbacks)."""
    rows = [
        [
            InlineKeyboardButton(
                f"{'✅' if mask & (1 << i) else '◻️'} {lora.name.rsplit('/', 1)[-1]}",
                callback_data=(f"{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}t:{result_id}:{mask:x}:{i}"),
            )
        ]
        for i, lora in enumerate(loras)
    ]
    rows.append(
        [
            InlineKeyboardButton(
                "✅ Apply",
                callback_data=f"{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}a:{result_id}:{mask:x}",
                style=KeyboardButtonStyle.SUCCESS,
            ),
            InlineKeyboardButton(
                "✖ Cancel", callback_data=f"{LORA_SWITCH_TOGGLE_CALLBACK_PREFIX}c:{result_id}"
            ),
        ]
    )
    return InlineKeyboardMarkup(rows)


def _again_keyboard(snapshot_id: str, reroll_artists: bool = False) -> InlineKeyboardMarkup:
    """Attached to the "Done" status message of every base generation — lets
    the user crank out another batch of the same prompt with one tap instead
    of retyping it or hunting down a specific image's own Regenerate button.
    Scoped to `snapshot_id` (see storage.py's `generation_snapshot`) so this
    specific message always repeats the generation it was created from, even
    if a newer one has since happened in the same chat. "▶️ Stream" starts a
    `/stream` run from that same snapshot — same frozen settings, but single
    images arriving one by one until /stop instead of one more batch.
    "🎨 New Artist" only appears for a generation that drew its artists from
    `<ra>`: repeating one of those otherwise keeps the artist it picked, and
    the usual reason for repeating it is to see a different one (see
    `_can_reroll_artists` for which runs that covers)."""
    row = [
        InlineKeyboardButton(
            "🔁 Generate Again",
            callback_data=f"{AGAIN_CALLBACK_PREFIX}{snapshot_id}",
            style=KeyboardButtonStyle.SUCCESS,
        )
    ]
    if reroll_artists:
        row.append(
            InlineKeyboardButton(
                "🎨 New Artist",
                callback_data=f"{AGAIN_ARTIST_CALLBACK_PREFIX}{snapshot_id}",
            )
        )
    row.append(
        InlineKeyboardButton(
            "▶️ Stream",
            callback_data=f"{AGAIN_STREAM_CALLBACK_PREFIX}{snapshot_id}",
        )
    )
    return InlineKeyboardMarkup([row])


def _can_reroll_artists(full_params: GenerationParams) -> bool:
    """Whether "🎨 New Artist" has anything to swap in these params: the
    re-roll rewrites the two *global* prompts, so a `/rp` run whose `<ra>`
    picks all went into region prompts would only re-run the same artists and
    gets no button. A run that mixed a global and a region pick does get one —
    `reroll_artist_tags` swaps the global one and carries the region pick over
    untouched, credit and exclusion intact."""
    if not full_params.random_artists:
        return False
    in_prompt = prompt_artist_names(full_params.positive_prompt) | prompt_artist_names(
        full_params.negative_prompt
    )
    return any(name in in_prompt for name in full_params.random_artists)


def _upscale_confirm_keyboard(result_id: str) -> InlineKeyboardMarkup:
    """Attached to the "this image is already large" warning (see
    `postprocess_callback`'s `UPSCALE_CONFIRM_THRESHOLD_PX` gate) — lets the
    user explicitly confirm a 4x upscale of an already-large image instead
    of it running immediately, since that's usually an accidental
    double-upscale rather than something intended."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "✅ Upscale anyway",
                    callback_data=f"pp:{UPSCALE_CONFIRM_CALLBACK_KIND}:{result_id}",
                    style=KeyboardButtonStyle.SUCCESS,
                ),
                InlineKeyboardButton(
                    "❌ Cancel", callback_data=f"pp:{UPSCALE_CANCEL_CALLBACK_KIND}:{result_id}"
                ),
            ]
        ]
    )


def _upscale_mode_keyboard(result_id: str) -> InlineKeyboardMarkup:
    """Attached to "🔍 Upscale 4x"'s first reply — lets the user run with the
    checkpoint's live profile defaults (`UPSCALE_DEFAULTS_CALLBACK_KIND`),
    set a one-shot denoise/tile-ControlNet-strength for just this image
    (`UPSCALE_CUSTOM_CALLBACK_KIND`), or replace the prompt that pass is
    conditioned on for just this image (`UPSCALE_PROMPT_CALLBACK_KIND`).
    See `postprocess_callback`."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "✅ Use Defaults",
                    callback_data=f"pp:{UPSCALE_DEFAULTS_CALLBACK_KIND}:{result_id}",
                    style=KeyboardButtonStyle.SUCCESS,
                ),
            ],
            [
                InlineKeyboardButton(
                    "⚙️ Customize",
                    callback_data=f"pp:{UPSCALE_CUSTOM_CALLBACK_KIND}:{result_id}",
                ),
                InlineKeyboardButton(
                    "✏️ Prompt", callback_data=f"pp:{UPSCALE_PROMPT_CALLBACK_KIND}:{result_id}"
                ),
            ],
        ]
    )


def _hand_mode_keyboard(result_id: str, settings: Settings) -> InlineKeyboardMarkup:
    """Attached to "🖐️ Hand Detail"'s first reply — lets the user pick
    auto-detection (today's YOLO/SAM behavior, `HAND_AUTO_CALLBACK_KIND`),
    tap a point themselves (`HAND_MANUAL_CALLBACK_KIND`) for when the
    detector can't find the hand at all, or (only when
    `settings.inpaint_relay_url` is configured) draw a freehand mask in a
    Telegram WebApp (`HAND_DRAW_CALLBACK_KIND`, see `hand_draw_callback`).
    See `postprocess_callback`."""
    row = [
        InlineKeyboardButton(
            "🤖 Auto-detect", callback_data=f"pp:{HAND_AUTO_CALLBACK_KIND}:{result_id}"
        ),
        InlineKeyboardButton(
            "✋ Tap to mark", callback_data=f"pp:{HAND_MANUAL_CALLBACK_KIND}:{result_id}"
        ),
    ]
    if settings.inpaint_relay_url:
        row.append(
            InlineKeyboardButton(
                "🖌️ Draw Mask", callback_data=f"pp:{HAND_DRAW_CALLBACK_KIND}:{result_id}"
            )
        )
    return InlineKeyboardMarkup([row])


def _drawn_mask_redo_button(result_id: str, redo_callback_kind: str) -> InlineKeyboardButton:
    """The extra keyboard row `_send_and_store_result`/`_send_and_store_bot_result`
    attach to a "🖌️ Draw Mask"/"🩹 Fix Artifact" result — `redo_callback_kind`
    is `HAND_REDO_CALLBACK_KIND` or `FIX_REDO_CALLBACK_KIND` (see
    `_DRAWN_MASK_KINDS`), so the button re-runs the same drawn-mask flow it
    came from rather than always assuming hand."""
    return InlineKeyboardButton(
        "🔁 Redo (same mask)", callback_data=f"pp:{redo_callback_kind}:{result_id}"
    )


def _drawn_mask_redo4_button(result_id: str, redo4_callback_kind: str) -> InlineKeyboardButton:
    """Sits next to `_drawn_mask_redo_button` in the same row — runs
    `DRAWN_MASK_REDO4_COUNT` redos in one tap instead of one. `redo4_callback_kind`
    is `HAND_REDO4_CALLBACK_KIND` or `FIX_REDO4_CALLBACK_KIND` (see
    `_DRAWN_MASK_KINDS`)."""
    return InlineKeyboardButton(
        f"🔁 x{DRAWN_MASK_REDO4_COUNT}", callback_data=f"pp:{redo4_callback_kind}:{result_id}"
    )


def _drawn_mask_tweak_button(result_id: str, mask_kind: str) -> InlineKeyboardButton:
    """Third button on the redo row — opens the "🎚️ Redo…" denoise picker
    (`REDO_TWEAK_CALLBACK_PREFIX`). `mask_kind` is a `_DRAWN_MASK_KINDS`
    key."""
    return InlineKeyboardButton(
        "🎚️ Redo…", callback_data=f"{REDO_TWEAK_CALLBACK_PREFIX}{mask_kind}:{result_id}"
    )


def _redo_tweak_keyboard(result_id: str, mask_kind: str, current: float) -> InlineKeyboardMarkup:
    """The "🎚️ Redo…" picker: `REDO_TWEAK_DENOISE_PRESETS` (the one matching
    `current` marked), then "✏️ Custom…"/"✖ Close"."""
    prefix = f"{REDO_TWEAK_CALLBACK_PREFIX}{mask_kind}:{result_id}:"
    buttons = [
        InlineKeyboardButton(
            f"• {value:g}" if abs(value - current) < 1e-6 else f"{value:g}",
            callback_data=f"{prefix}{value:g}",
            style=_current_style(abs(value - current) < 1e-6),
        )
        for value in REDO_TWEAK_DENOISE_PRESETS
    ]
    rows = [
        buttons[i : i + REDO_TWEAK_PRESETS_PER_ROW]
        for i in range(0, len(buttons), REDO_TWEAK_PRESETS_PER_ROW)
    ]
    rows.append(
        [
            InlineKeyboardButton("✏️ Custom…", callback_data=f"{prefix}{REDO_TWEAK_CUSTOM}"),
            InlineKeyboardButton("✖ Close", callback_data=f"{prefix}{REDO_TWEAK_CLOSE}"),
        ]
    )
    return InlineKeyboardMarkup(rows)


def _parse_denoise(raw: str) -> float | None:
    """A denoise typed or carried in callback data, or None unless it's a
    number in (0, 1]."""
    try:
        value = float(raw.strip().replace(",", "."))
    except ValueError:
        return None
    return value if 0 < value <= 1 else None


def _draw_hand_point_grid(image_bytes: bytes, grid_size: int = HAND_POINT_GRID_SIZE) -> bytes:
    """Overlay a `grid_size`x`grid_size` grid onto a copy of `image_bytes`,
    each cell labeled with the same row-letter/column-number text as its
    matching `_hand_point_keyboard` button (e.g. "B3"), so a cell can be
    identified without having to count grid lines. Uses
    `ImageFont.load_default(size=...)` — Pillow's built-in scalable bitmap
    font (no TTF file to locate/bundle) — with a black outline
    (`stroke_width`/`stroke_fill`) rather than a filled backing box behind
    it, so the label stays legible over any image content without covering
    much of it. Downscales first if the source exceeds
    `HAND_POINT_PREVIEW_MAX_DIM` on its long edge — this is only a preview
    for picking a cell, not a final result, and `hand_point_callback`
    re-derives the tapped point's pixel location from the *original*
    downloaded image anyway (see its `point_frac` math), so the preview's
    resolution has no bearing on where the eventual mask ends up. Returns
    PNG bytes."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(image.size) > HAND_POINT_PREVIEW_MAX_DIM:
        image.thumbnail((HAND_POINT_PREVIEW_MAX_DIM, HAND_POINT_PREVIEW_MAX_DIM), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    line_color = (255, 0, 0)
    line_width = max(1, min(width, height) // 400)
    cell_width = width / grid_size
    cell_height = height / grid_size
    for i in range(1, grid_size):
        x = round(width * i / grid_size)
        draw.line([(x, 0), (x, height)], fill=line_color, width=line_width)
        y = round(height * i / grid_size)
        draw.line([(0, y), (width, y)], fill=line_color, width=line_width)

    font_size = max(10, round(min(cell_width, cell_height) * 0.12))
    font = ImageFont.load_default(size=font_size)
    padding = max(2, font_size // 3)
    for row in range(grid_size):
        for col in range(grid_size):
            label = f"{chr(ord('A') + row)}{col + 1}"
            text_x = col * cell_width + padding
            text_y = row * cell_height + padding
            draw.text(
                (text_x, text_y),
                label,
                fill=(255, 255, 0),
                font=font,
                stroke_width=max(1, font_size // 8),
                stroke_fill=(0, 0, 0),
            )

    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _hand_point_keyboard(
    result_id: str, grid_size: int = HAND_POINT_GRID_SIZE
) -> InlineKeyboardMarkup:
    """One button per grid cell drawn by `_draw_hand_point_grid`, labeled by
    row letter + column number (e.g. "B3") in reading order, callback_data
    `hp:<result_id>:<grid_size>:<row>:<col>` (see `hand_point_callback`).
    Below the grid, a "🔍 Finer grid" button (absent once already at
    `HAND_POINT_GRID_SIZE_FINE`) re-renders the same source at that higher
    density — for a hand that lands on a cell corner and is split across
    several tiles at this resolution (see `hand_point_density_callback`)."""
    rows = []
    for row in range(grid_size):
        row_letter = chr(ord("A") + row)
        rows.append(
            [
                InlineKeyboardButton(
                    f"{row_letter}{col + 1}",
                    callback_data=(
                        f"{HAND_POINT_CALLBACK_PREFIX}{result_id}:{grid_size}:{row}:{col}"
                    ),
                )
                for col in range(grid_size)
            ]
        )
    if grid_size < HAND_POINT_GRID_SIZE_FINE:
        rows.append(
            [
                InlineKeyboardButton(
                    f"🔍 Finer grid ({HAND_POINT_GRID_SIZE_FINE}×{HAND_POINT_GRID_SIZE_FINE})",
                    callback_data=(
                        f"{HAND_POINT_DENSITY_CALLBACK_PREFIX}{result_id}:"
                        f"{HAND_POINT_GRID_SIZE_FINE}"
                    ),
                )
            ]
        )
    return InlineKeyboardMarkup(rows)


def _stream_prompt_cancel_keyboard() -> InlineKeyboardMarkup:
    """Attached to the "What should the stream generate?" follow-up prompt
    (see `stream_command`'s promptless branch) — lets someone who tapped the
    bare "/stream" keyboard button by mistake back out without having to
    send a throwaway prompt just to get past it."""
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("❌ Cancel", callback_data=STREAM_CANCEL_CALLBACK_DATA)]]
    )


def _rp_prompt_keyboard(*, cancel: bool = True) -> InlineKeyboardMarkup:
    """Attached to `/rp`'s format explanation and to a regional parse-error
    reply: a native copy button for `REGIONAL_TEMPLATE`, so the format can
    be pasted and edited instead of retyped, plus — only while
    `awaiting_rp_prompt` is armed — a way back out."""
    row = [InlineKeyboardButton("📋 Copy template", copy_text=CopyTextButton(REGIONAL_TEMPLATE))]
    if cancel:
        row.append(InlineKeyboardButton("❌ Cancel", callback_data=RP_CANCEL_CALLBACK_DATA))
    return InlineKeyboardMarkup([row])


def _character_edit_cancel_keyboard() -> InlineKeyboardMarkup:
    """Attached to the "Send the new prompt for '<name>'" follow-up (see
    `character_callback`'s "✏️ Edit" branch) — lets a mistaken tap back out
    without having to send a throwaway message just to get past it."""
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("❌ Cancel", callback_data=CHARACTER_EDIT_CANCEL_CALLBACK_DATA)]]
    )


def _character_rename_cancel_keyboard() -> InlineKeyboardMarkup:
    """Attached to the "Send the new name for '<name>'" follow-up (see
    `character_callback`'s "🔤 Rename" branch) — lets a mistaken tap back
    out without having to send a throwaway message just to get past it."""
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("❌ Cancel", callback_data=CHARACTER_RENAME_CANCEL_CALLBACK_DATA)]]
    )


def _generate_from_prompt_keyboard(prompt_id: str, prompt: str) -> InlineKeyboardMarkup:
    """Attached to each of "🏷️ Analyze Image"'s standalone prompt messages: a
    "🎨 Generate" button that generates from *that specific* derived prompt
    (WD14 tags or a Qwen-VL caption) without retyping it, scoped to
    `prompt_id` (see storage.py's `derived_prompt`), plus — only when the
    prompt fits — a "📋 Copy" button (Telegram's native copy-to-clipboard
    `CopyTextButton`, no callback round-trip needed) for pasting the raw
    prompt text elsewhere. Telegram hard-caps `copy_text` at
    `MAX_COPY_TEXT` (256 chars) with no partial-copy fallback, and a WD14
    tag list or a deep caption routinely runs past that — silently copying
    a truncated prefix would hand back a *wrong*, not just shorter, prompt,
    so the button is omitted entirely rather than lie about what got
    copied. The full prompt is still visible in the message text (Telegram
    lets you select/copy that manually) and reusable in full via "🎨
    Generate" (through `derived_prompt`, no length limit)."""
    buttons = [
        InlineKeyboardButton(
            "🎨 Generate",
            callback_data=f"{GENERATE_FROM_PROMPT_CALLBACK_PREFIX}{prompt_id}",
            style=KeyboardButtonStyle.SUCCESS,
        )
    ]
    if len(prompt) <= InlineKeyboardButtonLimit.MAX_COPY_TEXT:
        buttons.append(InlineKeyboardButton("📋 Copy", copy_text=CopyTextButton(prompt)))
    return InlineKeyboardMarkup([buttons])


def _raw_prompt_copy_text(raw_positive: str, raw_negative: str) -> str:
    """The exact text `postprocess_callback`'s `SHOW_PROMPT_CALLBACK_KIND`
    branch hands back for its "as typed" reply — no "Positive:"/
    "Negative:" labels, since this is meant to be 100% reusable as-is,
    whether grabbed via its "📋 Copy" button or selected by hand from the
    message text. `raw_positive` alone when there's no raw negative;
    otherwise `raw_positive` + this bot's own "---" block separator (see
    `_split_negative_prompt`) + `raw_negative`, so pasting the result back
    in as a new prompt message round-trips through that same split. A
    negative-only prompt keeps the separator — dropping it would make the
    copy read back as a positive — but not the blank line before it, which
    `NEGATIVE_BLOCK_SEP_RE` doesn't need."""
    if raw_negative:
        return f"{raw_positive}\n---\n{raw_negative}" if raw_positive else f"---\n{raw_negative}"
    return raw_positive


async def _download_telegram_file(bot: Bot, file_id: str) -> bytes:
    """Download a Telegram file's bytes by its `file_id` — the `get_file` +
    `download_as_bytearray` two-step every post-processing/import entry
    point below needs before it can hand the source image to ComfyUI or
    Pillow."""
    tg_file = await bot.get_file(file_id)
    return bytes(await tg_file.download_as_bytearray())


#: `_fetch_source_image`'s user-facing heads-up when it has to fall back to
#: Telegram's copy — surfaced so a degraded (possibly JPEG-recompressed)
#: source doesn't look identical to the lossless ComfyUI one it usually
#: gets, in case the visible quality dip is otherwise puzzling.
_SOURCE_FALLBACK_NOTICE = (
    "ℹ️ ComfyUI no longer has the original file for this image — using the "
    "Telegram copy instead, which may already be JPEG-compressed."
)

#: `pending_result.filename` prefix marking a row whose source image exists
#: *only* as its Telegram `file_id` — an image the user uploaded (see
#: `_link_edit_to_result`, `document_message`) rather than one ComfyUI
#: wrote. `_fetch_source_image` normally tries ComfyUI's output directory
#: by `filename` first, and for these rows that lookup would be actively
#: wrong rather than merely missing: a hand-edited image keeps settings
#: whose original `filename` still resolves on ComfyUI, to the *unedited*
#: original, and every button would silently undo the edit. The rest of
#: the name is still a usable upload filename, since `post_process` and
#: friends pass it to ComfyUI's `/upload/image` as-is.
TELEGRAM_ONLY_FILENAME_PREFIX = "tgonly_"

#: `pending_result.filename` prefix marking a row whose source image lives
#: in ComfyUI's *input* directory — a bot-side upload (see
#: `_link_edit_to_result`'s `flattened_png`: a sticker's flattened copy, the
#: only version of it ComfyUI can load without dropping the alpha).
#: `_fetch_source_image`/`_send_archive_copy` resolve these via
#: `/view?type=input`; the bare name would 404 against `type=output` and
#: silently fall back to the raw Telegram bytes. Like the tgonly marker
#: it's storage bookkeeping — the few call sites that reuse the stored
#: name as an upload/result name strip it; the rest just pass it to
#: ComfyUI as an arbitrary upload name, where it's harmless.
INPUT_DIR_FILENAME_PREFIX = "tginput_"


async def _fetch_source_image(
    client: ComfyClient,
    bot: Bot,
    filename: str,
    file_id: str,
    *,
    on_fallback: Callable[[], Awaitable[None]] | None = None,
) -> bytes:
    """The source-image bytes for a post-processing pass: ComfyUI's own
    untouched output-directory copy (via `filename`, the same `/view`
    lookup `_send_archive_copy` uses) when it's still there, falling back
    to Telegram's `file_id` copy otherwise.

    Tried in that order because `_send_photo_or_document` JPEG-encodes
    every photo-sized send now — `file_id` is a lossy copy for almost every
    result, and a chain of post-processing passes on the same session's
    image (upscale -> face detail -> hand detail, ...) would otherwise
    compound that recompression at every step. The fallback (rather than
    treating a missing ComfyUI file as fatal) is what keeps a cleaned-up
    output directory, or a `document_message`-imported row whose `filename`
    may belong to an entirely different ComfyUI install, from hard-failing
    an otherwise-normal post-processing tap — see `_send_archive_copy`'s
    identical reasoning for why the ComfyUI copy can simply not be there.

    `on_fallback`, when given, is awaited right before that fallback
    download — every caller passes a closure that surfaces
    `_SOURCE_FALLBACK_NOTICE` through whatever reply mechanism it has
    (`query.message.reply_text`, or `bot.send_message` for
    `_process_one_inpaint_job`'s background task), so a quieter-than-usual
    result doesn't look like an unexplained regression.

    A `TELEGRAM_ONLY_FILENAME_PREFIX` row skips ComfyUI entirely, and
    without the notice: the Telegram copy is the only correct source
    there, not a fallback. An `INPUT_DIR_FILENAME_PREFIX` row queries
    `/view?type=input` with the marker stripped — its file is a bot-side
    upload, so `type=output` would 404 on a file that *is* there and the
    fallback would hand back the raw (alpha-bearing) Telegram bytes. If
    even the input dir has been cleaned, it degrades to that Telegram
    copy with the usual fallback notice."""
    if filename.startswith(TELEGRAM_ONLY_FILENAME_PREFIX):
        return await _download_telegram_file(bot, file_id)
    if filename.startswith(INPUT_DIR_FILENAME_PREFIX):
        try:
            return await client.get_image_bytes(
                filename.removeprefix(INPUT_DIR_FILENAME_PREFIX), "", "input"
            )
        except (ComfyUIError, aiohttp.ClientError, TimeoutError):
            if on_fallback is not None:
                await on_fallback()
            return await _download_telegram_file(bot, file_id)
    try:
        return await client.get_image_bytes(filename, "", "output")
    except (ComfyUIError, aiohttp.ClientError, TimeoutError):
        if on_fallback is not None:
            await on_fallback()
        return await _download_telegram_file(bot, file_id)


def _source_fallback_notifier(message: Message) -> Callable[[], Awaitable[None]]:
    """`_fetch_source_image`'s `on_fallback` for every caller that has a
    `Message` to reply into (`postprocess_callback`, `hand_point_callback`,
    `hand_point_density_callback` — all callback-query handlers)."""

    async def _notify() -> None:
        await message.reply_text(_SOURCE_FALLBACK_NOTICE, disable_notification=True)

    return _notify


def _source_fallback_notifier_bot(
    bot: Bot, chat_id: int, message_thread_id: int | None
) -> Callable[[], Awaitable[None]]:
    """`_fetch_source_image`'s `on_fallback` for `_process_one_inpaint_job`,
    a background task with no `Message` to reply into —
    `message_thread_id` has to be passed through explicitly for the same
    reason `_send_and_store_bot_result` does."""

    async def _notify() -> None:
        await bot.send_message(
            chat_id,
            _SOURCE_FALLBACK_NOTICE,
            message_thread_id=message_thread_id,
            disable_notification=True,
        )

    return _notify


async def _send_photo_or_document(
    send_photo: Callable[..., Awaitable[Message]],
    send_document: Callable[..., Awaitable[Message]],
    data: bytes,
    filename: str,
    reply_markup: InlineKeyboardMarkup,
    *,
    use_jpeg: bool = True,
    force_document: bool = False,
) -> Message:
    """Send `data` (raw PNG bytes out of ComfyUI) as a photo, JPEG-encoding
    it first (`_to_display_jpeg`) so the in-chat copy stays small regardless
    of resolution — a 4x upscale is ~19MB as PNG and a few MB as JPEG at
    `_DISPLAY_JPEG_QUALITY`, so this also keeps the overwhelming majority of
    sends, upscales included, under TELEGRAM_PHOTO_SIZE_LIMIT instead of
    falling back to the raw-PNG document path every time. That fallback is
    kept only for the rare case the JPEG re-encode itself still doesn't fit,
    or Pillow can't decode `data` at all (`_to_display_jpeg` returns it
    unchanged then).

    `use_jpeg=False` (the chat's `/settings` "🖼️ Display" toggle —
    `storage.get_image_format`, `IMAGE_FORMAT_PNG` — see
    `_send_and_store_result`/`_send_and_store_bot_result`) skips the
    re-encode entirely and sends the original PNG, still subject to the
    same size-based sendDocument fallback below: for someone running a
    long, multi-day session who'd rather pay the bandwidth than risk any
    recompression across a chain of post-processing passes.

    `force_document=True` skips the photo path entirely, size and toggle
    notwithstanding — for images where the JPEG re-encode (or even
    Telegram's own `sendPhoto` recompression, which flattens transparency
    regardless of `use_jpeg`) would destroy something the result is *for*,
    i.e. the transparent PNGs from "✂️ Remove BG" and "⭕ Outline". The
    stored `file_id` then
    points at the full-quality PNG, which also makes every follow-up
    `_fetch_source_image` fallback lossless.

    This is display-only — no metadata rides along, since `png_metadata`'s
    `tEXt` chunk is PNG-specific and this photo may not even be PNG bytes
    any more (irrespective of `use_jpeg`, since Telegram's own `sendPhoto`
    re-encodes to JPEG regardless). "📥 Download file"
    (`_send_archive_copy`) is the metadata-bearing, full-quality copy, and
    it doesn't use this path at all: it re-fetches the original PNG
    straight from ComfyUI instead of whatever was actually sent here.
    Likewise, post-processing sources its next pass's pixels via
    `_fetch_source_image` (ComfyUI first, this photo's `file_id` only as a
    fallback) rather than re-downloading what this function sent, so a
    chain of edits doesn't compound this JPEG recompression at every step
    even when `use_jpeg` is True.

    Shared by `_send_result_image` (`message.reply_*`) and
    `_send_and_store_bot_result` (`bot.send_*` against a bare chat_id, for
    code with no `Message` to reply into) so the size threshold and
    oversized-file caption live in one place. Returns the sent message —
    callers need it to read back the file_id Telegram assigned, for
    `_store_pending_result`."""
    # The bot is quiet by default (`main.build_application`'s `Defaults`);
    # a finished image is the one thing worth a notification.
    if force_document:
        return await send_document(
            document=io.BytesIO(data),
            filename=filename,
            reply_markup=reply_markup,
            disable_notification=False,
        )
    if use_jpeg:
        jpeg = await asyncio.to_thread(_to_display_jpeg, data, _DISPLAY_JPEG_QUALITY)
        if jpeg is not data and len(jpeg) <= TELEGRAM_PHOTO_SIZE_LIMIT:
            return await send_photo(
                photo=io.BytesIO(jpeg), reply_markup=reply_markup, disable_notification=False
            )
    if len(data) <= TELEGRAM_PHOTO_SIZE_LIMIT:
        return await send_photo(
            photo=io.BytesIO(data), reply_markup=reply_markup, disable_notification=False
        )
    return await send_document(
        document=io.BytesIO(data),
        filename=filename,
        caption="Sent as a file — too large for Telegram's photo size limit (10MB).",
        reply_markup=reply_markup,
        disable_notification=False,
    )


async def _send_result_image(
    message: Message,
    data: bytes,
    filename: str,
    reply_markup: InlineKeyboardMarkup,
    *,
    use_jpeg: bool = True,
    force_document: bool = False,
) -> Message:
    """`_send_photo_or_document` bound to `message.reply_photo`/
    `reply_document`."""
    return await _send_photo_or_document(
        lambda **kw: message.reply_photo(**kw),
        lambda **kw: message.reply_document(**kw),
        data,
        filename,
        reply_markup,
        use_jpeg=use_jpeg,
        force_document=force_document,
    )


def _extract_file_id(sent_message: Message) -> str:
    """The Telegram `file_id` of whichever attachment `_send_result_image`
    actually sent (a photo, preferring its largest size, or a document for
    oversized images). Raises if `sent_message` has neither."""
    if sent_message.photo:
        return sent_message.photo[-1].file_id  # largest resolution
    if sent_message.document:
        return sent_message.document.file_id
    raise ValueError("Sent message has neither a photo nor a document to read a file_id from")


#: Moved to `params_serde` so `generation.py` can embed the same dict into
#: each image's PNG metadata chunk without importing `handlers` (which
#: imports *it*). Kept under the old private names here because this
#: module's call sites — and the tests pinning their behaviour — reference
#: them by those names.
_serialize_generation_params = serialize_generation_params
_deserialize_generation_params = deserialize_generation_params


def _make_progress_callback(status_message: Status, label: str = "Generating"):
    """Shared throttled progress closure for every job that reports
    sampling steps — see PROGRESS_EDIT_INTERVAL above. `label` lets
    `_run_stream` prefix each edit with its image count (e.g.
    "Streaming 3/100") instead of the generic "Generating"."""
    last_edit = {"t": 0.0}

    async def on_progress(progress: JobProgress) -> None:
        """Report the current step/percent on `status_message`, throttled
        to at most once per `PROGRESS_EDIT_INTERVAL`; silently skipped once
        `progress.done` or before the first real progress event arrives."""
        if progress.done or progress.value is None or progress.max is None:
            return
        now = time.monotonic()
        if now - last_edit["t"] < PROGRESS_EDIT_INTERVAL:
            return
        last_edit["t"] = now
        pct = int(100 * progress.value / progress.max) if progress.max else 0
        await status_message.update(f"{label}… {pct}% (step {progress.value}/{progress.max})")

    return on_progress


def _make_stage_callback(status_message: Status):
    """`generation.StageCallback` that shows each extra stage of a run (a
    regional LoRA pass) on `status_message`, like `_make_progress_callback`
    does for sampling progress — no throttle, since stages are seconds
    apart at the least."""

    async def on_stage(stage: str) -> None:
        await status_message.update(f"{stage}…")

    return on_stage


def _batch_clamp_note(bot: Bot, chat_id: int, message_thread_id: int | None = None):
    """`generation.NoteCallback` that posts a clamp note (see
    `_clamp_batch_for_vram`) as its own chat message — the status message
    is owned by the progress callback, and the note has to stay readable
    after the run ends anyway. A failed courtesy note must never take the
    generation down with it."""

    async def on_note(note: str) -> None:
        try:
            await bot.send_message(chat_id, note, message_thread_id=message_thread_id)
        except Exception:  # noqa: BLE001 - Telegram errors: the note is courtesy
            logger.warning("could not deliver the batch-clamp note to chat %s", chat_id)

    return on_note


async def _run_reporting_errors(
    status_message: Status, label: str, log_label: str, awaitable: Awaitable[T]
) -> T | None:
    """Run `awaitable`, reporting a `ComfyUIError` or any other exception back
    into `status_message` instead of letting it propagate — shared by every
    generation/post-processing entry point below. `label` is the user-facing
    verb ("Generation", "Upscaling", ...); `log_label` is what goes in the
    server log. Returns None on failure (already reported); callers should
    treat that as "stop here"."""
    try:
        return await awaitable
    except ComfyUIError as exc:
        await status_message.edit_text(f"{label} failed: {exc}")
        return None
    except Exception:
        logger.exception("Unexpected error during %s", log_label)
        await status_message.edit_text(f"{label} failed with an unexpected error.")
        return None


def _post_process_keyboard_with_extra_rows(
    result_id: str,
    extra_keyboard_rows: list[list[InlineKeyboardButton]] | None,
    page: int = 1,
) -> InlineKeyboardMarkup:
    """`_post_process_keyboard(result_id, page)` plus any
    `extra_keyboard_rows` appended below its own — shared by
    `_send_and_store_result`/`_send_and_store_bot_result` so both send the
    same keyboard shape for a given `result_id`/`extra_keyboard_rows` pair,
    and by the page toggle, which re-appends the same rows to the other
    page (see `_carried_extra_rows`)."""
    keyboard = _post_process_keyboard(result_id, page)
    if not extra_keyboard_rows:
        return keyboard
    return InlineKeyboardMarkup(list(keyboard.inline_keyboard) + extra_keyboard_rows)


def _region_lora_rows(result_id: str, params: GenerationParams) -> list[list[InlineKeyboardButton]]:
    """The "🎭 Region LoRAs" row (`REGION_LORAS_CALLBACK_KIND`) for an image
    whose regions carry LoRAs, else nothing."""
    if not has_region_loras(params):
        return []
    return [
        [
            InlineKeyboardButton(
                "🎭 Region LoRAs", callback_data=f"pp:{REGION_LORAS_CALLBACK_KIND}:{result_id}"
            )
        ]
    ]


def _pose_strength_rows(result_id: str, img: GeneratedImage) -> list[list[InlineKeyboardButton]]:
    """The "🦴 Pose strength…" row (`POSE_STRENGTH_CALLBACK_KIND`) for a
    txt2img image made with a pose, else nothing. Only txt2img: an
    upscale/detailer result carries the pose in its params too, but never
    used it, and `noise_index` is what says an image is a batch slice
    `_run_pose_strength_redo` can re-render."""
    if img.full_params.pose_png is None or img.noise_index is None:
        return []
    return [
        [
            InlineKeyboardButton(
                "🦴 Pose strength…",
                callback_data=f"pp:{POSE_STRENGTH_CALLBACK_KIND}:{result_id}",
            )
        ]
    ]


def _short_lora_name(spec: LoraSpec) -> str:
    """A LoRA's file name without folder or extension, for a button."""
    name = spec.name.replace("\\", "/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def _region_lora_keyboard(
    result_id: str, params: GenerationParams, *, editor_available: bool
) -> InlineKeyboardMarkup:
    """`REGION_LORAS_CALLBACK_KIND`'s reply: one button per LoRA region (by
    its index in `params.regions`) when the mask editor is configured, then
    "🤖 All, automatically"."""
    rows = []
    if editor_available:
        for index, region in enumerate(params.regions):
            if not region.loras:
                continue
            names = ", ".join(_short_lora_name(lora) for lora in region.loras)
            rows.append(
                [
                    InlineKeyboardButton(
                        f"🎭 {region.label}: {names}",
                        callback_data=f"{REGION_LORA_CALLBACK_PREFIX}{result_id}:{index}",
                    )
                ]
            )
    rows.append(
        [
            InlineKeyboardButton(
                "🤖 All, automatically",
                callback_data=f"{REGION_LORA_CALLBACK_PREFIX}{result_id}:{REGION_LORA_ALL}",
            )
        ]
    )
    return InlineKeyboardMarkup(rows)


def _carried_extra_rows(
    markup: InlineKeyboardMarkup | None,
) -> list[list[InlineKeyboardButton]]:
    """The extra rows on an existing post-processing keyboard that have to
    survive a page flip — the "🔁 Redo (same mask)"/"🔁 x4" pair a
    drawn-mask result carries, or a Kontext result's "🔁 Same prompt"/
    "✏️ New prompt" pair (`_REDO_CALLBACK_KINDS`).

    They're recovered by reading the message's current keyboard rather than
    looked up, because nothing else knows they're there: `inpaint_redo`
    records the mask but not which of the two drawn-mask kinds produced it,
    so the buttons can't be rebuilt from storage alone. A row counts only
    if *every* button in it is a redo button, so a future extra row can't
    be half-carried."""
    if markup is None:
        return []
    return [
        list(row) for row in markup.inline_keyboard if row and all(_is_redo_button(b) for b in row)
    ]


def _is_redo_button(button: InlineKeyboardButton) -> bool:
    """True for a `pp:<redo kind>:<result_id>` button — see
    `_REDO_CALLBACK_KINDS` — or a "🎚️ Redo…" (`REDO_TWEAK_CALLBACK_PREFIX`)
    one. A `CopyTextButton`/`WebAppInfo` button has no `callback_data` at
    all, hence the None check."""
    data = button.callback_data
    if not data:
        return False
    if data.startswith(REDO_TWEAK_CALLBACK_PREFIX):
        return True
    parts = data.split(":")
    return len(parts) > 1 and parts[1] in _REDO_CALLBACK_KINDS


async def _send_and_store_result(
    message: Message,
    chat_id: int,
    storage: Storage,
    img: GeneratedImage,
    *,
    result_id: str | None = None,
    extra_keyboard_rows: list[list[InlineKeyboardButton]] | None = None,
    force_document: bool = False,
) -> str:
    """Send a generated image with its post-processing keyboard, then persist
    what those buttons need (a re-downloadable file_id + the params to build
    the next graph) so they still work after a bot restart — see storage.py.
    `result_id` defaults to a fresh uuid like every button here, but a
    caller that needs to know it ahead of time to embed in its own extra
    button (`extra_keyboard_rows`, appended below the standard ones — see
    `postprocess_callback`'s `HAND_REDO_CALLBACK_KIND` branch) can pass one
    in instead. `force_document` goes straight to
    `_send_photo_or_document`'s document path (transparency-bearing results,
    see there). Returns whichever id was actually used."""
    result_id = result_id or uuid.uuid4().hex[:12]
    reply_markup = _post_process_keyboard_with_extra_rows(
        result_id,
        _region_lora_rows(result_id, img.full_params)
        + _pose_strength_rows(result_id, img)
        + (extra_keyboard_rows or []),
    )
    use_jpeg = storage.get_image_format(chat_id) != IMAGE_FORMAT_PNG
    sent = await _send_result_image(
        message,
        img.data,
        img.filename,
        reply_markup,
        use_jpeg=use_jpeg,
        force_document=force_document,
    )
    storage.store_pending_result(
        result_id,
        chat_id,
        _extract_file_id(sent),
        img.filename,
        _serialize_generation_params(img.full_params),
        noise_index=img.noise_index,
    )
    return result_id


async def _send_and_store_bot_result(
    bot: Bot,
    chat_id: int,
    storage: Storage,
    img: GeneratedImage,
    *,
    message_thread_id: int | None = None,
    result_id: str | None = None,
    extra_keyboard_rows: list[list[InlineKeyboardButton]] | None = None,
) -> str:
    """`_send_and_store_result`'s counterpart for code with no `Message` to
    reply into — `poll_inpaint_jobs` runs as a background task, not in
    response to an update, so it sends straight at `chat_id` via `bot.
    send_photo`/`send_document` instead of `message.reply_photo`/
    `reply_document`. `message_thread_id` must be passed through explicitly
    for the same reason: unlike `message.reply_*` (which Telegram routes
    into the replied-to message's own forum topic automatically), a bare
    `chat_id` send has no topic context of its own and defaults to the
    chat's General topic otherwise. `result_id`/`extra_keyboard_rows` mirror
    `_send_and_store_result`'s — see there."""
    result_id = result_id or uuid.uuid4().hex[:12]
    reply_markup = _post_process_keyboard_with_extra_rows(
        result_id,
        _region_lora_rows(result_id, img.full_params)
        + _pose_strength_rows(result_id, img)
        + (extra_keyboard_rows or []),
    )
    use_jpeg = storage.get_image_format(chat_id) != IMAGE_FORMAT_PNG
    sent = await _send_photo_or_document(
        lambda **kw: bot.send_photo(chat_id, message_thread_id=message_thread_id, **kw),
        lambda **kw: bot.send_document(chat_id, message_thread_id=message_thread_id, **kw),
        img.data,
        img.filename,
        reply_markup,
        use_jpeg=use_jpeg,
    )
    storage.store_pending_result(
        result_id,
        chat_id,
        _extract_file_id(sent),
        img.filename,
        _serialize_generation_params(img.full_params),
        noise_index=img.noise_index,
    )
    return result_id


#: JPEG quality for the mask editor's reference copy — see
#: `_to_display_jpeg`. High enough that the user is painting over something
#: that looks like the real image, low enough to be worth the round trip.
_RELAY_DISPLAY_JPEG_QUALITY = 85

#: JPEG quality for the in-chat display copy of a generated/post-processed
#: image (`_send_photo_or_document`) — higher than the relay's reference
#: copy above, since this is the finished artwork the user is actually
#: judging, not a rough backdrop to paint over.
_DISPLAY_JPEG_QUALITY = 92


def _to_display_jpeg(source: bytes, quality: int = _RELAY_DISPLAY_JPEG_QUALITY) -> bytes:
    """Re-encode a source image as a JPEG at its *original* pixel
    dimensions, at the given `quality` — used both for `_relay_create_job`'s
    upload to the mask editor and for `_send_photo_or_document`'s in-chat
    display copy.

    Dimensions are deliberately untouched: for the relay, its mask editor
    sizes its mask canvas off `image.naturalWidth/Height`, and
    `post_process` scales that mask to the real image, so resizing here
    would silently change the geometry the mask comes back in — no such
    constraint applies to the chat-display use, but there's no reason to
    treat it differently. Either way this copy is never fed back into a
    ComfyUI graph: the relay mask is composited against the full-quality
    original re-downloaded from `pending_result`'s `file_id`, and
    post-processing sources its next pass from `_fetch_source_image`
    (ComfyUI's own copy first), never from what this function returns.

    Worth doing because the difference is not marginal: a 4096x4096 upscale
    is ~19MB as PNG and a low-single-digit number of MB as JPEG at either
    quality level here. Returns `source` unchanged if Pillow can't decode
    it — callers treat that as "couldn't re-encode, send the original
    instead" rather than a hard failure.
    """
    try:
        with Image.open(io.BytesIO(source)) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=quality)
    except Exception:
        logger.warning("Couldn't re-encode source as JPEG; using it as-is", exc_info=True)
        return source
    return buf.getvalue()


async def _relay_create_job(
    settings: Settings,
    image_bytes: bytes,
    *,
    meta: dict[str, Any] | None = None,
    initial_mask: bytes | None = None,
) -> str:
    """POST the source image to inpaint_relay's `POST /jobs`, returning the
    job token it assigns. Raises on any HTTP/network failure — the caller
    (`postprocess_callback`'s `HAND_DRAW_CALLBACK_KIND`/`FIX_DRAW_CALLBACK_KIND`/
    `DETAIL_PROMPT_CALLBACK_KIND` branches) reports that back to the chat
    like any other post-processing error.

    The request is multipart: an `image` part and, when `meta` is given, a
    `meta` part holding it as JSON. `meta` used to ride in an `X-Job-Meta`
    header (base64'd JSON) while the body stayed raw image bytes — fine
    while it was a mode flag and two prompts, but it grew to carry the
    `$name` and `<lora:…>` suggestion lists, and uvicorn rejects a header
    block over 16KB. The size budgets that kept it under that silently
    dropped entries (a profile's last-listed LoRAs went missing from the
    editor's menu), so it moved into the body, where size doesn't matter.
    `meta` is omitted entirely for
    "🩹 Fix Artifact" (the relay defaults a missing part to `mode="mask"`,
    a canvas with no prompt fields, and there's no per-checkpoint toggle to
    show for it either); `DETAIL_PROMPT_CALLBACK_KIND` passes one carrying
    `mode="mask_prompt"` (the same canvas plus editable positive/negative/
    denoise fields, submitted together with the mask — see
    `_relay_poll_result`) and read-only reference settings to display
    (`_detail_prompt_readonly_info`). `HAND_DRAW_CALLBACK_KIND` ("🖌️ Draw
    Mask") also passes one now, despite staying a plain `mode="mask"`
    canvas — just for `detailer_disable_lora_available`/`_default` (the
    "Disable LoRAs for this detailer pass" checkbox, relevant to any
    detailer pass, not only "✏️ Detail Prompt"'s tile-ControlNet
    experiment). Any of the three also gets a `segmentation` entry when
    "✨ Smart" select is available (`_segmentation_meta`), which is the one
    way "🩹 Fix Artifact" ends up sending `meta` at all.

    The image is compressed here (`_to_display_jpeg`) rather than on the
    relay, which is where this used to happen: the relay re-encoded on
    arrival, so the full PNG crossed the internet only to be thrown away at
    the far end. Encoding first makes the upload ~8x smaller for the same
    bytes served to the editor. The image part's content type says which
    of the two it is (the relay also sniffs the bytes, since it serves this
    copy back verbatim). The decode+encode itself runs off the event loop
    (`asyncio.to_thread`) — a full-resolution JPEG re-encode is real CPU
    work, and `concurrent_updates(True)` only actually gets other updates
    running concurrently if nothing blocks the one event loop thread."""
    payload = await asyncio.to_thread(_to_display_jpeg, image_bytes)
    is_jpeg = payload is not image_bytes
    form = aiohttp.FormData()
    form.add_field(
        "image",
        payload,
        filename="source.jpg" if is_jpeg else "source.png",
        content_type="image/jpeg" if is_jpeg else "image/png",
    )
    if meta is not None:
        form.add_field("meta", json.dumps(meta), content_type="application/json")
    if initial_mask is not None:
        # Grayscale PNG at the source's size, white = masked — what the
        # editor opens with already drawn (`_open_mask_editor`).
        form.add_field(
            "initial_mask", initial_mask, filename="initial_mask.png", content_type="image/png"
        )
    async with (
        aiohttp.ClientSession(timeout=_INPAINT_RELAY_UPLOAD_TIMEOUT) as session,
        session.post(
            f"{settings.inpaint_relay_url}/jobs",
            data=form,
            headers={"Authorization": f"Bearer {settings.inpaint_relay_shared_secret}"},
        ) as resp,
    ):
        resp.raise_for_status()
        payload = await resp.json()
    return payload["token"]


def _segmentation_meta(settings: Settings, image_bytes: bytes) -> dict[str, Any] | None:
    """The job meta's `segmentation` entry offering the editor's "✨ Smart"
    select, or `None` when there's no encoder staged (the feature's off) or
    the image won't even open. Only reads the image header, so it's cheap
    enough to call inline; the actual encoding is `_relay_upload_embedding`'s
    job, after the relay job exists."""
    if not settings.sam_encoder_path.is_file():
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            width, height = sam_input_size(*im.size)
    except Exception:
        logger.warning("Couldn't read image size; smart select disabled", exc_info=True)
        return None
    return {"decoder_url": settings.sam_decoder_url, "width": width, "height": height}


async def _relay_upload_embedding(settings: Settings, token: str, image_bytes: bytes) -> None:
    """Encode `image_bytes` for "✨ Smart" select and PUT the embedding to
    the relay job `token`. Runs as a background task after the editor
    button is already up — the page polls for the embedding and enables
    the button once it lands — so a failure only costs the smart button,
    and is logged rather than raised (nothing awaits this)."""
    try:
        embedding = await asyncio.to_thread(encode_image, image_bytes, settings.sam_encoder_path)
        async with (
            aiohttp.ClientSession(timeout=_INPAINT_RELAY_UPLOAD_TIMEOUT) as session,
            session.put(
                f"{settings.inpaint_relay_url}/jobs/{token}/embedding",
                data=embedding.data,
                headers={
                    "Authorization": f"Bearer {settings.inpaint_relay_shared_secret}",
                    "Content-Type": "application/octet-stream",
                },
            ) as resp,
        ):
            resp.raise_for_status()
    except Exception:
        logger.warning("Smart-select embedding upload failed for job %s", token, exc_info=True)


async def _relay_poll_result(settings: Settings, token: str) -> dict[str, Any] | None:
    """GET a job's status from inpaint_relay's `GET /jobs/{token}/result`.
    Returns None if it's still waiting on a submission (`status="pending"`)
    or the relay no longer knows about it at all (404 — e.g. a relay
    restart lost its in-memory job store, see inpaint_relay's own docs), or
    `{"mask": <bytes>, "positive": <str|None>, "negative": <str|None>,
    "denoise": <float|None>, "tile_controlnet": <bool|None>,
    "detailer_disable_lora": <bool|None>, "init_data": <str>}` once
    submitted — every job submits a mask (both "mask" and "mask_prompt"
    jobs draw one); `positive`/`negative`/`denoise`/`tile_controlnet` are
    only ever non-None for a `DETAIL_PROMPT_CALLBACK_KIND` job's
    `mode="mask_prompt"` submission, so `_process_one_inpaint_job` can pass
    all five straight into `post_process` unconditionally — they're simply
    always `None` for "🖌️ Draw Mask"/"🩹 Fix Artifact". `detailer_disable_lora`
    is the one exception: it can be non-None for a "🖌️ Draw Mask" submission
    too (the editor shows that checkbox whenever the image has any LoRAs
    attached at all, not just for "✏️ Detail Prompt" — see
    `postprocess_callback`'s `meta` construction), still always `None` for
    "🩹 Fix Artifact". `region_prompts` (`[painted, rest]`) is only ever set
    for a "🎨 Paint Regions" job — see `_run_paint_regions_job`."""
    async with (
        aiohttp.ClientSession(timeout=_INPAINT_RELAY_TIMEOUT) as session,
        session.get(
            f"{settings.inpaint_relay_url}/jobs/{token}/result",
            headers={"Authorization": f"Bearer {settings.inpaint_relay_shared_secret}"},
        ) as resp,
    ):
        if resp.status == 404:
            return None
        resp.raise_for_status()
        payload = await resp.json()
    if payload.get("status") != "submitted":
        return None
    mask_base64 = payload.get("mask_base64")
    return {
        # None only for a pose job, which submits keypoints instead (`pose`).
        "mask": base64.b64decode(mask_base64) if mask_base64 is not None else None,
        "pose": payload.get("pose"),
        "positive": payload.get("positive"),
        "negative": payload.get("negative"),
        "denoise": payload.get("denoise"),
        "tile_controlnet": payload.get("tile_controlnet"),
        "detailer_disable_lora": payload.get("detailer_disable_lora"),
        "region_prompts": payload.get("region_prompts"),
        "init_data": payload["init_data"],
    }


async def _relay_delete_job(settings: Settings, token: str) -> None:
    """Best-effort cleanup of a consumed job on inpaint_relay — a failure
    here just means the relay's own TTL sweep clears it out later instead,
    so it's logged rather than raised."""
    try:
        async with aiohttp.ClientSession(timeout=_INPAINT_RELAY_TIMEOUT) as session:
            await session.delete(
                f"{settings.inpaint_relay_url}/jobs/{token}",
                headers={"Authorization": f"Bearer {settings.inpaint_relay_shared_secret}"},
            )
    except Exception:
        logger.warning("Failed to delete inpaint_relay job %s", token, exc_info=True)


async def _run_drawn_mask_post_process(
    client: ComfyClient,
    status_message: Status,
    source_bytes: bytes,
    source_filename: str,
    full_params: GenerationParams,
    mask_bytes: bytes,
    *,
    post_process_kind: Literal["hand_drawn", "fix_drawn"],
    label: str,
    profiles: list[ModelProfile],
    detail_prompt: str | None = None,
    detail_negative_prompt: str | None = None,
    detail_denoise: float | None = None,
    is_detail_prompt: bool = False,
    tile_controlnet_override: bool | None = None,
    detailer_disable_lora_override: bool | None = None,
    on_progress: Callable[[JobProgress], Awaitable[None]] | None = None,
    delete_status: bool = True,
) -> GeneratedImage | None:
    """Shared by `_process_one_inpaint_job` (a freshly submitted mask) and
    `postprocess_callback`'s `*_REDO_CALLBACK_KIND` branch (re-running a
    previously drawn one against a fresh seed — see storage.py's
    `inpaint_redo` — for when a detailer result comes out badly and
    redrawing the whole mask from scratch would be overkill) — both need
    the exact same `post_process` call, status-message error reporting, and
    status-message cleanup around it. `post_process_kind`/`label`/
    `is_detail_prompt` come from `_DRAWN_MASK_KINDS` ("hand"/"fix"/
    "detail"). `profiles` matters for `post_process_kind="fix_drawn"` (see
    `generation._fix_artifact_override_base`) and for `post_process_kind=
    "hand_drawn"` when `is_detail_prompt` is also True (see
    `generation._refresh_detail_prompt_tile_controlnet`) — passed through
    unconditionally either way, since a plain "🖌️ Draw Mask" call
    (`is_detail_prompt=False`) still ignores it. `detail_prompt`/
    `detail_negative_prompt`/`detail_denoise` are "✏️ Detail Prompt"'s
    one-shot mask+prompt override (see `DETAIL_PROMPT_CALLBACK_KIND`) —
    `None`/`None`/`None` for "🖌️ Draw Mask"/"🩹 Fix Artifact", which never
    collect a prompt at all. `tile_controlnet_override` is the WebApp's own
    tile-ControlNet checkbox, submitted alongside the mask for a "detail"
    job only (see `generation.post_process`'s own docstring for how it
    overrides the profile's `detail_prompt_tile_controlnet` default) —
    `None` for "🖌️ Draw Mask"/"🩹 Fix Artifact", same as the prompt fields.
    `detailer_disable_lora_override` is the WebApp's "Disable LoRAs for this
    detailer pass" checkbox — unlike `tile_controlnet_override`, it can be
    non-`None` for "hand" (plain "🖌️ Draw Mask") too, not just "detail" (see
    `postprocess_callback`'s `meta` construction); still always `None` for
    "fix" ("🩹 Fix Artifact"), which has no such checkbox. `delete_status=
    False` leaves `status_message` up on success, for a caller sharing it
    across several runs (`_run_drawn_mask_redos`). Returns None on
    failure (already reported into `status_message` by
    `_run_reporting_errors`); callers should treat that as "stop here",
    same as `_run_reporting_errors` itself."""
    generated = await _run_reporting_errors(
        status_message,
        label,
        "drawn-mask post-processing",
        post_process(
            client,
            post_process_kind,
            source_bytes,
            source_filename,
            full_params,
            mask_bytes=mask_bytes,
            detail_prompt=detail_prompt,
            detail_negative_prompt=detail_negative_prompt,
            denoise=detail_denoise,
            is_detail_prompt=is_detail_prompt,
            tile_controlnet_override=tile_controlnet_override,
            detailer_disable_lora_override=detailer_disable_lora_override,
            profiles=profiles,
            on_progress=on_progress,
        ),
    )
    if generated is not None and delete_status:
        await status_message.delete()
    return generated


async def _send_drawn_mask_result_with_redo(
    send: Callable[..., Awaitable[str]],
    storage: Storage,
    source_file_id: str,
    source_filename: str,
    mask_bytes: bytes,
    generated: GeneratedImage,
    *,
    redo_callback_kind: str,
    redo4_callback_kind: str,
    mask_kind: str,
    detail_prompt: str | None = None,
    detail_negative_prompt: str | None = None,
    detail_denoise: float | None = None,
    tile_controlnet: bool | None = None,
    detailer_disable_lora: bool | None = None,
) -> None:
    """Send a `post_process(kind="hand_drawn"/"fix_drawn")` result with
    "🔁 Redo (same mask)"/"🔁 x4"/"🎚️ Redo…" buttons attached (one row —
    `mask_kind`, a `_DRAWN_MASK_KINDS` key, is what the last one needs), and persist what
    they need to run again (`storage.py`'s `inpaint_redo`) — shared by
    `_process_one_inpaint_job` and `postprocess_callback`'s
    `*_REDO_CALLBACK_KIND`/`*_REDO4_CALLBACK_KIND` branches, which differ
    only in *how* they send (`send` is `_send_and_store_bot_result` or
    `_send_and_store_result`, already bound to everything but `img`,
    `result_id` and `extra_keyboard_rows`) and which redo buttons
    (`redo_callback_kind`/`redo4_callback_kind`, from `_DRAWN_MASK_KINDS`)
    the result should carry. Every result carries both, including each of
    the `DRAWN_MASK_REDO4_COUNT` results a "🔁 x4" tap itself produces — the
    chain never drops back to single-redo-only. `detail_prompt`/
    `detail_negative_prompt`/`detail_denoise`/`tile_controlnet` are
    "✏️ Detail Prompt"'s one-shot overrides (`None` for "🖌️ Draw Mask"/
    "🩹 Fix Artifact") — stored alongside the mask in `inpaint_redo` rather
    than passed to `send`, since they're tied to *this specific mask*, not
    to the image in general (a redo replays all four together; a fresh
    detail/draw-mask/fix-artifact tap always starts from nothing, whatever
    a sibling result's redo happens to carry). `detailer_disable_lora` is
    the WebApp's "Disable LoRAs for this detailer pass" checkbox — unlike
    the other four, it can be non-`None` for "🖌️ Draw Mask" too, not just
    "✏️ Detail Prompt" (still always `None` for "🩹 Fix Artifact", which has
    no such checkbox)."""
    new_result_id = uuid.uuid4().hex[:12]
    await send(
        generated,
        result_id=new_result_id,
        extra_keyboard_rows=[
            [
                _drawn_mask_redo_button(new_result_id, redo_callback_kind),
                _drawn_mask_redo4_button(new_result_id, redo4_callback_kind),
                _drawn_mask_tweak_button(new_result_id, mask_kind),
            ]
        ],
    )
    storage.store_inpaint_redo(
        new_result_id,
        source_file_id,
        source_filename,
        mask_bytes,
        detail_prompt=detail_prompt,
        detail_negative_prompt=detail_negative_prompt,
        tile_controlnet=tile_controlnet,
        detail_denoise=detail_denoise,
        detailer_disable_lora=detailer_disable_lora,
    )


async def _run_one_drawn_mask_redo(
    reply_message: Message,
    client: ComfyClient,
    storage: Storage,
    chat_id: int,
    full_params: GenerationParams,
    redo: dict[str, Any],
    drawn_mask_kind: dict[str, Any],
    profiles: list[ModelProfile],
    source_bytes: bytes,
    denoise_override: float | None = None,
    *,
    status_message: Status,
    on_progress: Callable[[JobProgress], Awaitable[None]],
) -> bool:
    """One "🔁 Redo (same mask)"/"🔁 x4"/"🎚️ Redo…" iteration: its
    `post_process` call and result send (with fresh redo buttons of its
    own, so the chain keeps going indefinitely either way) — shared by
    `postprocess_callback`'s `*_REDO_CALLBACK_KIND`/`*_REDO4_CALLBACK_KIND`
    branch, which calls this once or `DRAWN_MASK_REDO4_COUNT` times
    depending on which button was tapped. `source_bytes` is downloaded once
    by the caller and reused across every iteration, rather than re-fetched
    per call. The one-shot `detail_prompt`/`detail_negative_prompt`/
    `detail_denoise`/`tile_controlnet` a "✏️ Detail Prompt" redo replays
    come from `redo` itself (`storage.py`'s `inpaint_redo`, stored
    alongside the mask at submission time — see
    `_send_drawn_mask_result_with_redo`), not a caller-supplied override;
    they're simply absent for a "🖌️ Draw Mask"/"🩹 Fix Artifact" redo.
    `denoise_override` is a "🎚️ Redo…" pick, replacing the stored
    `detail_denoise` for this run *and* for the new result's own redo row.
    `status_message` is the caller's, shared by every run of one tap, so it
    is left up on success. Returns True on success, False on failure
    (already reported into `status_message` by `_run_reporting_errors`) —
    the caller stops starting new runs on the first False rather than
    continuing to burn ComfyUI time on a source/mask combination that just
    failed."""
    detail_prompt = redo.get("detail_prompt")
    detail_negative_prompt = redo.get("detail_negative_prompt")
    detail_denoise = (
        denoise_override if denoise_override is not None else redo.get("detail_denoise")
    )
    tile_controlnet_choice = redo.get("tile_controlnet")
    detailer_disable_lora_choice = redo.get("detailer_disable_lora")
    generated = await _run_drawn_mask_post_process(
        client,
        status_message,
        source_bytes,
        redo["source_filename"],
        full_params,
        redo["mask_png"],
        post_process_kind=drawn_mask_kind["post_process_kind"],
        label=drawn_mask_kind["label"],
        profiles=profiles,
        detail_prompt=detail_prompt,
        detail_negative_prompt=detail_negative_prompt,
        detail_denoise=detail_denoise,
        is_detail_prompt=drawn_mask_kind["is_detail_prompt"],
        tile_controlnet_override=tile_controlnet_choice,
        detailer_disable_lora_override=detailer_disable_lora_choice,
        on_progress=on_progress,
        delete_status=False,
    )
    if generated is None:
        return False
    await _send_drawn_mask_result_with_redo(
        lambda img, **kw: _send_and_store_result(reply_message, chat_id, storage, img, **kw),
        storage,
        redo["source_file_id"],
        redo["source_filename"],
        redo["mask_png"],
        generated,
        redo_callback_kind=drawn_mask_kind["redo_callback_kind"],
        redo4_callback_kind=drawn_mask_kind["redo4_callback_kind"],
        mask_kind=drawn_mask_kind["name"],
        detail_prompt=detail_prompt,
        detail_negative_prompt=detail_negative_prompt,
        detail_denoise=detail_denoise,
        tile_controlnet=tile_controlnet_choice,
        detailer_disable_lora=detailer_disable_lora_choice,
    )
    # The shared status keeps going for the other runs: move its draft
    # below this result, or it keeps updating out of sight above it.
    status_message.message_sent()
    return True


#: What to tell the user to tap instead when a redo's stored mask has
#: expired, per `_DRAWN_MASK_KINDS` key.
_DRAWN_MASK_START_BUTTON_LABELS = {
    "hand": "🖌️ Draw Mask",
    "fix": "🩹 Fix Artifact",
    "detail": "✏️ Detail Prompt",
}


async def _run_drawn_mask_redos(
    reply_message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    pending: dict[str, Any],
    full_params: GenerationParams,
    result_id: str,
    mask_kind: str,
    count: int,
    denoise_override: float | None = None,
) -> None:
    """Run `count` redos of `result_id`'s stored mask (`storage.py`'s
    `inpaint_redo`) — shared by `postprocess_callback`'s
    `*_REDO_CALLBACK_KIND`/`*_REDO4_CALLBACK_KIND` branch and the "🎚️ Redo…"
    picker (`redo_tweak_callback`, `_consume_awaiting_redo_denoise`), which
    passes `denoise_override`. `mask_kind` is a `_DRAWN_MASK_KINDS` key.
    Reports an expired mask instead of running anything."""
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]
    redo = storage.get_inpaint_redo(result_id)
    if redo is None:
        await reply_message.reply_text(
            "That mask has expired — draw a new one with "
            f"{_DRAWN_MASK_START_BUTTON_LABELS[mask_kind]}."
        )
        return
    source_bytes = await _fetch_source_image(
        client,
        context.bot,
        redo["source_filename"],
        redo["source_file_id"],
        on_fallback=_source_fallback_notifier(reply_message),
    )
    # "🔁 x4" runs the same iteration DRAWN_MASK_REDO4_COUNT times instead
    # of once, reusing the one source download above across all of them.
    # DRAWN_MASK_REDO_IN_FLIGHT workers share the runs, so the next prompt
    # is already in ComfyUI's queue while one result is still being
    # downloaded and sent to Telegram — ComfyUI executes one prompt at a
    # time anyway, so this only fills the GPU's idle gaps (same idea as
    # chargen's `--pipeline`). Results are sent as they finish, not in tap
    # order; each carries its own buttons. A failure stops new runs from
    # starting rather than spending ComfyUI time on a source/mask
    # combination that just failed; one already in flight still finishes.
    #
    # One status for the whole tap, not one per run: a queued run has no
    # progress to show, so a second line would just repeat the first. Only
    # the run ComfyUI is executing sends progress events, so whichever
    # run's callback fires is the one actually rendering.
    drawn_mask_kind = _DRAWN_MASK_KINDS[mask_kind]
    label = drawn_mask_kind["label"]
    status_suffix = f", denoise {denoise_override:g}" if denoise_override is not None else ""
    status_message = await start_reply_status(
        context.bot_data, reply_message, f"{label} (drawn mask{status_suffix})…"
    )
    started = 0
    failed = False

    def progress_for(run: int) -> Callable[[JobProgress], Awaitable[None]]:
        run_label = f"{label} {run}/{count}" if count > 1 else label
        report = _make_progress_callback(status_message, label=run_label)

        async def on_progress(progress: JobProgress) -> None:
            # After a failure the status holds the error; keep it there.
            if not failed:
                await report(progress)

        return on_progress

    async def worker() -> None:
        nonlocal started, failed
        while started < count and not failed:
            started += 1
            try:
                ok = await _run_one_drawn_mask_redo(
                    reply_message,
                    client,
                    storage,
                    pending["chat_id"],
                    full_params,
                    redo,
                    drawn_mask_kind,
                    context.bot_data["profiles"],
                    source_bytes,
                    denoise_override=denoise_override,
                    status_message=status_message,
                    on_progress=progress_for(started),
                )
            except BaseException:
                failed = True
                await status_message.close()
                raise
            if not ok:
                failed = True

    await asyncio.gather(*(worker() for _ in range(min(count, DRAWN_MASK_REDO_IN_FLIGHT))))
    if not failed:
        await status_message.delete()


async def _process_one_inpaint_job(
    application: Application,
    settings: Settings,
    storage: Storage,
    client: ComfyClient,
    job: dict[str, Any],
) -> None:
    """One `poll_inpaint_jobs` tick's worth of work for a single
    outstanding job: check the relay, and if a mask has been drawn,
    validate it actually came from Telegram (see `auth.
    validate_webapp_init_data` — the relay itself can't check this, since
    it never holds the bot token) before running it through `post_process`
    and posting the result — `job["kind"]` ("hand"/"fix"/"detail", see
    `storage.py`'s `inpaint_job.kind`) resolves via `_DRAWN_MASK_KINDS` to
    which `post_process` kind, status label, and redo button apply; one
    unified path handles all three, since a "detail" job is just a mask
    job whose result also carries a one-shot `positive`/`negative`/
    `denoise` (`None` for the other two — see `_relay_poll_result`), passed
    straight into `post_process` alongside it. Every path past that
    validation step (including failure) sends *something* into the chat —
    this runs unattended, so silently dropping a job on error would leave
    someone staring at the "Draw over the area..."/"Uploading image..."
    message forever with no idea whether it worked."""
    token = job["token"]
    chat_id = job["chat_id"]
    message_thread_id = job["message_thread_id"]
    result = await _relay_poll_result(settings, token)
    if result is None:
        return  # still pending, or the relay lost track of it — try again next tick

    # Either way past this point, comfytelegram is done with this job —
    # clear it locally and tell the relay it can forget it too.
    storage.delete_inpaint_job(token)
    await _relay_delete_job(settings, token)
    # The "Draw over the area…, then tap Done" message and its editor
    # button are spent once the mask is in — the status/result messages
    # below take over from here.
    if job.get("editor_message_id") is not None:
        await _delete_message_quietly(application.bot, chat_id, job["editor_message_id"])

    verified = validate_webapp_init_data(
        result["init_data"], settings.telegram_bot_token, max_age_seconds=INPAINT_JOB_TTL_SECONDS
    )
    if verified is None:
        logger.warning("Dropping inpaint_relay job %s: invalid or stale initData", token)
        await application.bot.send_message(
            chat_id,
            "⚠️ Couldn't verify the editor submission — please try again.",
            message_thread_id=message_thread_id,
        )
        return
    # A valid signature only proves *some* user of this bot opened *some*
    # editor. The submitter must also be allowed to use the bot, and be the
    # one this job was opened for: Telegram only shows Web App buttons in
    # private chats, where the chat id is the user's own id.
    submitter_id = _init_data_user_id(verified)
    if not is_authorized(settings, submitter_id) or submitter_id != chat_id:
        logger.warning(
            "Dropping inpaint_relay job %s: submitted by user %s, not chat %s's owner",
            token,
            submitter_id,
            chat_id,
        )
        await application.bot.send_message(
            chat_id,
            "⚠️ That editor submission didn't come from you — please try again.",
            message_thread_id=message_thread_id,
        )
        return

    if job["kind"] == POSE_JOB_KIND:
        await _run_pose_job(application, storage, job, result)
        return

    pending = storage.get_pending_result(job["result_id"])
    if pending is None:
        logger.warning(
            "Dropping inpaint_relay job %s: its source pending_result has expired", token
        )
        await application.bot.send_message(
            chat_id,
            "⚠️ That image has expired — generate a new one before drawing a mask.",
            message_thread_id=message_thread_id,
        )
        return

    if job["kind"] == PAINT_REGIONS_JOB_KIND:
        await _run_paint_regions_job(
            application, storage, client, job, pending, result, _init_data_user_id(verified)
        )
        return

    if job["kind"] == KONTEXT_JOB_KIND:
        # The instruction rides along in the reused "✏️ Detail Prompt"
        # editor's positive field (`mode="mask_prompt"` — see
        # `postprocess_callback`'s `KONTEXT_PAINT_CALLBACK_KIND` branch),
        # so mask and instruction arrive together in one submission and the
        # edit runs right away. Left blank, fall back to asking in chat
        # like the flow did before it borrowed that editor.
        instruction = (result.get("positive") or "").strip()
        if not instruction:
            await _ask_kontext_painted_instruction(
                application, chat_id, message_thread_id, job["result_id"], result["mask"]
            )
            return
        await _run_kontext_and_send_bot(
            application,
            chat_id,
            message_thread_id,
            pending["file_id"],
            pending["filename"],
            _deserialize_generation_params(pending["base_params"]),
            instruction,
            result["mask"],
        )
        return

    drawn_mask_kind = _DRAWN_MASK_KINDS[job["kind"]]
    status_message = await start_chat_status(
        application.bot_data,
        application.bot,
        chat_id,
        f"{drawn_mask_kind['label']} (drawn mask)…",
        message_thread_id=message_thread_id,
    )
    full_params = _deserialize_generation_params(pending["base_params"])
    detail_prompt, detail_negative_prompt = await _expand_detail_prompt_references(
        application.bot,
        storage,
        chat_id,
        message_thread_id,
        _init_data_user_id(verified),
        full_params,
        result.get("positive"),
        result.get("negative"),
        application.bot_data["profiles"],
    )
    detail_denoise = result.get("denoise")
    tile_controlnet_choice = result.get("tile_controlnet")
    detailer_disable_lora_choice = result.get("detailer_disable_lora")
    # The "+"-weight shorthand, whether or not the raw-prefill rebuild below
    # runs — a regional image has no raw copy, but a "+" typed into the editor
    # still has to mean something.
    detail_prompt = expand_plus_weights(detail_prompt) if detail_prompt is not None else None
    detail_negative_prompt = (
        expand_plus_weights(detail_negative_prompt) if detail_negative_prompt is not None else None
    )
    if job["kind"] == "detail" and _detail_prefill_is_raw(full_params):
        detail_prompt, detail_negative_prompt = _build_typed_detail_prompt(
            storage,
            chat_id,
            full_params,
            application.bot_data["profiles"],
            detail_prompt,
            detail_negative_prompt,
            detailer_disable_lora_choice,
        )
    source_bytes = await _fetch_source_image(
        client,
        application.bot,
        pending["filename"],
        pending["file_id"],
        on_fallback=_source_fallback_notifier_bot(application.bot, chat_id, message_thread_id),
    )

    generated = await _run_drawn_mask_post_process(
        client,
        status_message,
        source_bytes,
        pending["filename"]
        .removeprefix(TELEGRAM_ONLY_FILENAME_PREFIX)
        .removeprefix(INPUT_DIR_FILENAME_PREFIX),
        full_params,
        result["mask"],
        post_process_kind=drawn_mask_kind["post_process_kind"],
        label=drawn_mask_kind["label"],
        profiles=application.bot_data["profiles"],
        detail_prompt=detail_prompt,
        detail_negative_prompt=detail_negative_prompt,
        detail_denoise=detail_denoise,
        is_detail_prompt=drawn_mask_kind["is_detail_prompt"],
        tile_controlnet_override=tile_controlnet_choice,
        detailer_disable_lora_override=detailer_disable_lora_choice,
        on_progress=_make_progress_callback(status_message, label=drawn_mask_kind["label"]),
    )
    if generated is None:
        return
    await _send_drawn_mask_result_with_redo(
        lambda img, **kw: _send_and_store_bot_result(
            application.bot,
            chat_id,
            storage,
            img,
            message_thread_id=message_thread_id,
            **kw,
        ),
        storage,
        pending["file_id"],
        pending["filename"],
        result["mask"],
        generated,
        redo_callback_kind=drawn_mask_kind["redo_callback_kind"],
        redo4_callback_kind=drawn_mask_kind["redo4_callback_kind"],
        mask_kind=drawn_mask_kind["name"],
        detail_prompt=detail_prompt,
        detail_negative_prompt=detail_negative_prompt,
        detail_denoise=detail_denoise,
        tile_controlnet=tile_controlnet_choice,
        detailer_disable_lora=detailer_disable_lora_choice,
    )


def _relay_prompt_text(
    raw: str | None, sampled: str, artists: list[str], underscores: bool = False
) -> str:
    """Prompt text to pre-fill an inpaint_relay editor field with. Still the
    prompt *as typed* — every relay flow re-resolves the profile on the way
    back, so a fully resolved one would come back with its prefixes twice — but
    with two things done to it first. A `<ra>` becomes the artist it drew for
    this image, in the tag's own place and at the weight it was drawn with: the
    editor is where the user edits the prompt, and a bare `<ra>` there shows
    them neither who was used nor anything they can change. And `<ar:…>` comes
    out — every relay flow keeps the image's own size, so the tag would only be
    dropped again on the way back. `underscores` is the checkpoint profile's
    `artist_tag_underscores`, so the artist is spelled the way this checkpoint
    is prompted with it — the submission re-resolves that same profile."""
    if not raw:
        return ""
    return strip_aspect_tags(bake_artist_tags(raw, sampled, artists, underscores)) or ""


def _paint_regions_meta(
    full_params: GenerationParams,
    storage: Storage,
    chat_id: int,
    user_id: int | None,
    profiles: list[ModelProfile],
) -> dict[str, Any]:
    """The editor meta for a "🎨 Paint Regions" job: `mode="regions"`, the
    fields pre-filled with what was typed for this image, and the same
    `$name`/`<lora:…>` autocomplete as "✏️ Detail Prompt". An image that's
    regional already (`/rp`, or painted) has its typed prompt split back
    into the whole-image part and its two regions — first region first,
    matching the painted side `_paint_regions_initial_mask` draws in. The
    raw text, not `full_params.positive_prompt`: the run re-resolves the
    profile, so a resolved prompt would come back with its prefixes twice —
    with the `<ra>`/`<ar:…>` handling of `_relay_prompt_text` applied to each
    field."""
    global_prompt = full_params.raw_positive_prompt or ""
    region_prompts = ["", ""]
    if is_regional_prompt(global_prompt):
        try:
            parsed = parse_regional_prompt(global_prompt)
        except RegionalPromptError:
            parsed = None
        if parsed is not None and len(parsed.regions) == 2:
            global_prompt = parsed.global_prompt
            region_prompts = [region.prompt for region in parsed.regions]
    live_profile = resolve_profile(full_params.checkpoint, profiles)
    artists = full_params.random_artists
    # A stored region prompt starts with the whole resolved global prompt
    # (`resolve_generation_params` prepends it), so the *global* pick is in
    # every region prompt too. Handed straight to `bake_artist_tags`, a region
    # line's single `<ra>` would then bake to the global artist — the global
    # box and the region box showing the same person and the region's own
    # artist vanishing. The artists the global box already consumed come out of
    # the list the regions pair against.
    _, global_found = drop_artist_names(full_params.positive_prompt, artists)
    region_artists = [name for name in artists if name not in {n for n, _ in global_found}]
    underscores = _artist_underscores(live_profile)
    return {
        "mode": "regions",
        "positive": _relay_prompt_text(
            global_prompt, full_params.positive_prompt, artists, underscores
        ),
        "negative": _relay_prompt_text(
            full_params.raw_negative_prompt,
            full_params.negative_prompt,
            artists,
            underscores,
        ),
        # Each region's own artist comes out of that region's resolved prompt,
        # so a regional image puts every region's artist back in its own box.
        "regions": [
            _relay_prompt_text(
                region_text,
                full_params.regions[index].prompt if index < len(full_params.regions) else "",
                region_artists,
                underscores,
            )
            for index, region_text in enumerate(region_prompts)
        ],
        "readonly": {
            "text": (
                f"Same checkpoint, size ({full_params.width}×{full_params.height}) and, "
                "for a plain generation, seed as this image."
            )
        },
        "references": reference_suggestions(
            storage.list_characters(chat_id),
            storage.list_favorites(user_id) if user_id is not None else [],
        ),
        "loras": lora_suggestions(live_profile),
    }


def _paint_regions_initial_mask(source_bytes: bytes, first_region: RegionSpec | None) -> bytes:
    """What the "🎨 Paint Regions" editor opens with painted, at the source
    image's size: the image's own first region (its box, or its painted
    side) when it has regions, else the left half — `/rp`'s `[left]`, so
    only the line where the characters meet needs repainting."""
    with Image.open(io.BytesIO(source_bytes)) as im:
        width, height = im.size
    if first_region is not None:
        return mask_to_png(region_area(first_region, width, height))
    mask = np.zeros((height, width), dtype=bool)
    mask[:, : width // 2] = True
    return mask_to_png(mask)


#: Our own chunk's `kind`s whose seed is a txt2img seed — what
#: `_txt2img_seed` trusts when a file has no ComfyUI graph to check.
_TXT2IMG_KINDS = frozenset({"txt2img", "repeat"})


async def _txt2img_seed(client: ComfyClient, bot: Bot, pending: dict[str, Any]) -> int | None:
    """The seed `pending`'s image was sampled with, if it's a plain txt2img
    — read off ComfyUI's own graph chunk (see `png_metadata.extract_seed`).
    None for one a post-processing graph made (no `EmptyLatentImage`): that
    seed belongs to a detailer or upscaler pass and says nothing about the
    picture's layout. The file is ComfyUI's copy, or for a
    `TELEGRAM_ONLY_FILENAME_PREFIX` row (an imported "📥 Download file"
    PNG, an edit) the Telegram one — a document keeps its chunks, a photo
    doesn't. Without a graph (an edit whose editor kept only our chunk),
    our chunk's seed counts if its `kind` says txt2img."""
    filename = pending["filename"]
    try:
        if filename.startswith(TELEGRAM_ONLY_FILENAME_PREFIX):
            data = await _download_telegram_file(bot, pending["file_id"])
        else:
            data = await client.get_image_bytes(filename, "", "output")
    except Exception:
        logger.warning("Couldn't fetch %s to recover its seed", filename, exc_info=True)
        return None
    graph = extract_comfy_graph(data)
    if graph is None:
        own = extract_metadata(data)
        seed = own.get("seed") if own and own.get("kind") in _TXT2IMG_KINDS else None
        return seed if isinstance(seed, int) else None
    if not any(
        isinstance(node, dict) and node.get("class_type") == "EmptyLatentImage"
        for node in graph.values()
    ):
        return None
    return extract_seed(graph)


async def _expand_paint_regions_texts(
    bot: Any,
    storage: Storage,
    chat_id: int,
    message_thread_id: int | None,
    user_id: int | None,
    checkpoint: str,
    texts: list[str],
    profiles: list[ModelProfile],
) -> tuple[list[str], str]:
    """`$name`s expanded and unknown `<lora:…>` tags dropped across a
    "🎨 Paint Regions" submission's fields, each with a warning — the
    "✏️ Detail Prompt" leniency (`_expand_detail_prompt_references`), since
    rejecting the submission would throw the painting away. Known tags stay
    in, for `_resolve_profile_and_prompt`/`resolve_region_loras`. Returns the
    texts and the referenced characters' negatives."""
    references = _reference_expander(storage, chat_id, user_id, strict=False)
    texts = [references.expand(text) for text in texts]
    if references.unknown:
        names = ", ".join(f"${name}" for name in references.unknown)
        await bot.send_message(
            chat_id,
            f"⚠️ Nothing saved under {names} — left it out of the prompt.",
            message_thread_id=message_thread_id,
        )
    profile = resolve_profile(checkpoint, profiles)
    unknown = [name for text in texts for name in resolve_detail_loras(text, profile)[2]]
    if unknown:
        texts = [strip_lora_tags(text, unknown) or "" for text in texts]
        names = ", ".join(f"<lora:{name}>" for name in dict.fromkeys(unknown))
        await bot.send_message(
            chat_id,
            f"⚠️ No LoRA called {names} for this checkpoint — left it out of the prompt.",
            message_thread_id=message_thread_id,
        )
    return texts, references.negatives


async def _run_paint_regions_job(
    application: Application,
    storage: Storage,
    client: ComfyClient,
    job: dict[str, Any],
    pending: dict[str, Any],
    result: dict[str, Any],
    user_id: int | None,
) -> None:
    """A submitted "🎨 Paint Regions" painting (see
    `PAINT_REGIONS_CALLBACK_KIND`): a regional generation with the painted
    side and its inverse as the two regions (`regional.painted_regions`),
    otherwise the `/rp` flow (`_generate_regional`) — whole-image prompt and
    negative through `_resolve_profile_and_prompt` without the active
    character, a region's `<lora:…>` applied afterwards. Checkpoint and size
    come from the image painted over, and its seed when it's a plain
    txt2img (`_txt2img_seed`), so the result tends to keep that layout.

    A frozen seed re-runs the painted-over image's whole batch — same seed,
    batch size, steps, cfg, sampler, scheduler and clip skip — and keeps
    only that image's slice (`pending_result.noise_index`). ComfyUI draws a
    batch's noise all at once, per step too for ancestral/SDE samplers, so
    nothing smaller reproduces image k (see `GeneratedImage.noise_index`);
    the other images would only share the layout of *their* originals, not
    the one painted over, so they're dropped. That costs the batch's GPU
    time for one image. "Region LoRAs: Automatic" runs on the kept image
    only. "🔁 Generate Again" (its snapshot
    reset to the chat's normal batch size) is the way to new seeds — same
    painting and prompts, `repeat()` drops the seed. With no seed to
    freeze, the run is a normal batch straight away."""
    bot = application.bot
    chat_id = job["chat_id"]
    message_thread_id = job["message_thread_id"]
    profiles: list[ModelProfile] = application.bot_data["profiles"]
    full_params = _deserialize_generation_params(pending["base_params"])
    checkpoint = full_params.checkpoint

    raw_texts = [
        result.get("positive") or "",
        result.get("negative") or "",
        *((prompt or "") for prompt in (result.get("region_prompts") or [None, None])),
    ]
    texts, reference_negatives = await _expand_paint_regions_texts(
        bot, storage, chat_id, message_thread_id, user_id, checkpoint, raw_texts, profiles
    )
    global_text, negative_text, painted_text, rest_text = texts
    # The two region fields only ever reach `painted_regions` → a region's own
    # `CLIPTextEncode`, so every prompt directive has to be taken out here —
    # unlike the global text, which goes through `_resolve_profile_and_prompt`
    # and is handled there. `<lora:…>` is stripped later by
    # `resolve_region_loras`; `<ar:…>` and `<ra>` are stripped now: this re-run
    # keeps the painted image's size and its artist, so both would be pure
    # noise, and the editor prefills these boxes from the prompt *as typed*, so
    # a tag the user only wrote on the global line comes back in a region box
    # anyway.
    painted_text, rest_text = (
        strip_artist_tags(strip_aspect_tags(painted_text)) or "",
        strip_artist_tags(strip_aspect_tags(rest_text)) or "",
    )
    try:
        regions = painted_regions(
            result["mask"], painted_text, rest_text, full_params.width, full_params.height
        )
        negative_block = f"\n---\n{negative_text}" if negative_text else ""
        # An `<ar:…>` tag is dropped here: this re-run keeps the painted
        # image's size. A `<ra>` is dropped for the same reason — the artist
        # the original image used is already in the stored prompt, and
        # re-rolling one under a recovered seed would fight it.
        profile, effective_prompt, extra_negative, _raw_global, raw_negative, _size, _artists = (
            _resolve_profile_and_prompt(
                chat_id,
                checkpoint,
                global_text + negative_block,
                storage,
                profiles,
                use_active_character=False,
            )
        )
        resolved_regions = []
        for region in regions:
            region_prompt, region_loras = resolve_region_loras(region.prompt, profile)
            resolved_regions.append(replace(region, prompt=region_prompt, loras=region_loras))
    except (RegionalPromptError, UnknownReferenceError) as exc:
        await bot.send_message(chat_id, f"⚠️ {exc}", message_thread_id=message_thread_id)
        return

    overrides: dict[str, Any] = {"width": full_params.width, "height": full_params.height}
    normal_batch_size = resolve_generation_params(checkpoint, "", profile).batch_size
    seed = await _txt2img_seed(client, bot, pending)
    # A row stored before `noise_index` was recorded has None; 0 is the best
    # guess there (right for a batch's first image, or a batch of one).
    keep_index = pending.get("noise_index") or 0
    if seed is not None:
        overrides.update(
            seed=seed,
            batch_size=max(full_params.batch_size, keep_index + 1),
            steps=full_params.steps,
            cfg=full_params.cfg,
            sampler_name=full_params.sampler_name,
            scheduler=full_params.scheduler,
            clip_skip=full_params.clip_skip,
        )
    status_message = await start_chat_status(
        application.bot_data,
        bot,
        chat_id,
        "Generating regions… 0%",
        message_thread_id=message_thread_id,
    )
    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "regional generation",
        generate(
            client,
            checkpoint,
            effective_prompt,
            profile,
            extra_negative_prompt=join_nonempty([extra_negative, reference_negatives]),
            raw_positive_prompt=format_regional_prompt(
                raw_texts[0],
                [
                    replace(region, prompt=raw)
                    for region, raw in zip(regions, raw_texts[2:], strict=True)
                ],
            ),
            raw_negative_prompt=raw_negative,
            regions=resolved_regions,
            overrides=overrides,
            on_progress=_make_progress_callback(status_message),
            on_note=_batch_clamp_note(bot, chat_id, message_thread_id),
            # A frozen-seed re-run must keep the batch size it reproduces
            # (see `generation._run_txt2img`); a fresh-seed one is a normal
            # batch and clamps like any other generation.
            clamp_batch=seed is None,
            # The pose the painted-over image was made with, not the chat's
            # current one — this re-run is about keeping that layout.
            pose_png=full_params.pose_png,
            pose_strength=full_params.pose_controlnet_strength,
            auto_region_loras=seed is None and storage.get_region_lora_auto(chat_id),
            on_stage=_make_stage_callback(status_message),
        ),
    )
    if images is None:
        return
    if seed is not None:
        images = [images[keep_index]]
        if storage.get_region_lora_auto(chat_id) and has_region_loras(images[0].full_params):
            kept = await _run_reporting_errors(
                status_message,
                "Region LoRAs",
                "region LoRA pass",
                apply_region_loras(
                    client,
                    images[0],
                    profiles=profiles,
                    on_stage=_make_stage_callback(status_message),
                ),
            )
            if kept is None:
                return
            images = [kept]

    # `_deliver_generation_result`, minus a `Message` to reply into.
    snapshot_id = uuid.uuid4().hex[:12]
    storage.store_generation_snapshot(
        snapshot_id,
        chat_id,
        _serialize_generation_params(replace(images[0].full_params, batch_size=normal_batch_size)),
    )
    await asyncio.gather(
        *(
            _send_and_store_bot_result(
                bot, chat_id, storage, img, message_thread_id=message_thread_id
            )
            for img in images
        )
    )
    await status_message.delete()
    done_text = (
        "Done — same seed as the image you painted over. "
        f"🔁 Generate Again tries {normal_batch_size} new one(s)."
        if seed is not None
        else f"Done — {len(images)} image(s)."
    )
    await bot.send_message(
        chat_id,
        done_text,
        # No "🎨 New Artist" here: a `/rp` run's artists went into its region
        # prompts, not the global one this button would rewrite.
        reply_markup=_again_keyboard(snapshot_id),
        message_thread_id=message_thread_id,
    )


def _init_data_user_id(init_data: dict[str, str]) -> int | None:
    """The submitting Telegram user's id from validated WebApp `initData`
    (its `user` field is a JSON object), or None if it's missing."""
    try:
        return int(json.loads(init_data["user"])["id"])
    except (KeyError, TypeError, ValueError):
        return None


def _detail_prefill_is_raw(full_params: GenerationParams) -> bool:
    """Whether "✏️ Detail Prompt"'s editor pre-fills `full_params`' prompt
    as typed (`raw_*`) rather than as built — checked both when the editor
    opens and when its submission comes back, so the two always agree. Not
    for a regional image, whose typed prompt is the whole `/rp` layout, nor
    one with no typed prompt recorded."""
    return not full_params.regions and bool(full_params.raw_positive_prompt)


def _detail_prompt_prefill(
    full_params: GenerationParams, underscores: bool = False
) -> dict[str, str]:
    """The `positive`/`negative` editor meta for "✏️ Detail Prompt": what was
    typed for this image (see `_detail_prefill_is_raw`), so the profile
    prefixes, the active character and the LoRAs' trigger words aren't
    there to be pruned — `_build_typed_detail_prompt` adds the prefixes and
    trigger words back on submission, like for a typed prompt. With the
    `<ra>`/`<ar:…>` handling of `_relay_prompt_text` applied, so the editor
    shows the artist that image was drawn with instead of the tag, spelled
    as the checkpoint's profile wants it (`underscores`)."""
    if _detail_prefill_is_raw(full_params):
        artists = full_params.random_artists
        return {
            "positive": _relay_prompt_text(
                full_params.raw_positive_prompt, full_params.positive_prompt, artists, underscores
            ),
            "negative": _relay_prompt_text(
                full_params.raw_negative_prompt,
                full_params.negative_prompt,
                artists,
                underscores,
            ),
        }
    return {"positive": full_params.positive_prompt, "negative": full_params.negative_prompt}


def _build_typed_detail_prompt(
    storage: Storage,
    chat_id: int,
    full_params: GenerationParams,
    profiles: list[ModelProfile],
    positive: str | None,
    negative: str | None,
    disable_lora_choice: bool | None,
) -> tuple[str | None, str | None]:
    """A "✏️ Detail Prompt" submission pre-filled as typed (see
    `_detail_prompt_prefill`), built up the way `resolve_generation_params`
    builds a typed prompt: this chat's profile prefixes in front, and on the
    positive side the trigger words of the image's own LoRAs that still
    apply to this pass — none with "Disable LoRAs" on, none for one a
    `<lora:…:0>` tag switches off. Typed `<lora:…>` tags stay in the text;
    `generation._apply_detail_loras` adds their trigger words. A blank
    field (None) is left alone — it means "keep the image's own", which is
    built already. Redo stores the result, so it replays what ran."""
    checkpoint = full_params.checkpoint
    profile = resolve_profile(checkpoint, profiles)
    profile = apply_profile_override(profile, checkpoint, storage.get_override(chat_id, checkpoint))
    if profile is None:
        return positive, negative
    if positive is not None:
        disable_lora = (
            disable_lora_choice
            if disable_lora_choice is not None
            else profile.defaults.detailer_disable_lora
        )
        typed = {
            lora.name: lora
            for text in (positive, negative)
            for lora in resolve_detail_loras(text, profile)[1]
        }
        by_name = {lora.name: lora for lora in profile.loras}
        trigger_words = join_nonempty(
            []
            if disable_lora
            else [
                by_name[spec.name].trigger_words
                for spec in full_params.loras
                if spec.name in by_name
                and (spec.name not in typed or typed[spec.name].default_enabled)
            ]
        )
        positive = join_nonempty([profile.positive_prompt_prefix, trigger_words, positive])
    if negative is not None:
        negative = join_nonempty([profile.negative_prompt_prefix, negative])
    return positive, negative


async def _expand_detail_prompt_references(
    bot: Any,
    storage: Storage,
    chat_id: int,
    message_thread_id: int | None,
    user_id: int | None,
    full_params: GenerationParams,
    positive: str | None,
    negative: str | None,
    profiles: list[ModelProfile],
) -> tuple[str | None, str | None]:
    """Expand `$name`s (characters, then the submitter's favorites — see
    `prompt_refs`) in a "✏️ Detail Prompt" submission's fields. A
    referenced character's negative joins the negative, on top of the
    image's own when that field was left blank (blank means "keep the
    image's", which shouldn't silently turn into "only the character's").
    Then checks the `<lora:…>` tags (see `lora_refs`) against the
    checkpoint's live profile — the tags themselves stay in the text, for
    `post_process` to apply and for redo to replay. Unlike a typed prompt,
    an unknown `$name` or LoRA is dropped with a warning instead of
    rejecting the submission — that would also throw away the mask that was
    just drawn. Redo stores the result, so it replays exactly what ran."""
    if has_references(positive) or has_references(negative):
        references = _reference_expander(storage, chat_id, user_id, strict=False)
        if positive is not None:
            positive = references.expand(positive)
        if negative is not None:
            negative = references.expand(negative)
        if references.negatives:
            base_negative = full_params.negative_prompt if negative is None else negative
            negative = join_nonempty([base_negative, references.negatives])
        if references.unknown:
            names = ", ".join(f"${name}" for name in references.unknown)
            await bot.send_message(
                chat_id,
                f"⚠️ Nothing saved under {names} — left it out of the detail prompt.",
                message_thread_id=message_thread_id,
            )

    if has_lora_tags(positive) or has_lora_tags(negative):
        profile = resolve_profile(full_params.checkpoint, profiles)
        unknown = [
            name for text in (positive, negative) for name in resolve_detail_loras(text, profile)[2]
        ]
        if unknown:
            positive = strip_lora_tags(positive, unknown)
            negative = strip_lora_tags(negative, unknown)
            names = ", ".join(f"<lora:{name}>" for name in dict.fromkeys(unknown))
            await bot.send_message(
                chat_id,
                f"⚠️ No LoRA called {names} for this checkpoint — left it out of the detail prompt.",
                message_thread_id=message_thread_id,
            )
    # The image already has its size; an `<ar:…>` (e.g. kept in the
    # prefill from the prompt as typed) would only reach CLIP as text. Same
    # for an `<ra>`: it names no artist here, and a second one would fight the
    # artist the image was drawn with.
    return (
        strip_artist_tags(strip_aspect_tags(positive)),
        strip_artist_tags(strip_aspect_tags(negative)),
    )


async def poll_inpaint_jobs(application: Application) -> None:
    """Background task (started in main.py's `_post_init`, cancelled in
    `_post_shutdown` — same pattern as the tag-db refresh task): every
    `settings.inpaint_poll_interval_seconds`, checks inpaint_relay for each
    outstanding "🖌️ Draw Mask" job (see storage.py's `inpaint_job` table).
    The relay can't push to comfytelegram directly — the home box isn't
    reachable from the public internet, only the relay's public host is —
    so this is outbound polling, the same posture `run_polling()` already
    uses against Telegram itself. Runs until cancelled; each job's failures
    are isolated so one bad job (an unreachable relay, an expired
    pending_result) doesn't stop the rest from being checked."""
    settings: Settings = application.bot_data["settings"]
    storage: Storage = application.bot_data["storage"]
    while True:
        await asyncio.sleep(settings.inpaint_poll_interval_seconds)
        client: ComfyClient = application.bot_data["comfy_client"]
        for job in storage.list_inpaint_jobs():
            try:
                # Its own task, so a job that dies mid-way drops off its
                # chat's progress draft (`progress.DraftBoard._prune` goes by
                # task) instead of being kept alive by the poller's.
                await asyncio.create_task(
                    _process_one_inpaint_job(application, settings, storage, client, job)
                )
            except Exception:
                logger.exception("Error polling inpaint_relay job %s", job["token"])


_AnalyzerResult = TypeVar("_AnalyzerResult")


async def _run_analyzer(
    label: str, awaitable: Awaitable[_AnalyzerResult]
) -> _AnalyzerResult | None:
    """Isolate one analyzer's failure (e.g. WD14 files not staged, Ollama
    unreachable) from the other, so a side-by-side comparison still shows
    whichever one actually worked. None means it failed — the caller skips
    the "🎨 Generate" button in that case, since there's no usable prompt to
    generate from. Shared by `postprocess_callback`'s "analyze_only" branch
    and `photo_message`."""
    try:
        return await awaitable
    except Exception:
        logger.exception("%s analyzer failed", label)
        return None


async def _analyze_both(
    source_bytes: bytes, settings: Settings
) -> tuple[str | None, tuple[str, str] | None]:
    """Run both analyzers regardless of any checkpoint's configured
    `prompt_style` — this is for comparing WD14 tags against a Qwen-VL
    caption side by side, so both always run. The caption side is
    `(positive, negative)` — see `analyze_caption` — since this standalone
    display does surface a suggested negative prompt. Used by
    `postprocess_callback`'s "🏷️ Analyze Image"
    branch (for the bot's own generated images, where the quick model is the
    default and `DEEP_ANALYZE_CALLBACK_KIND` is an opt-in extra) —
    `photo_message` uses `_analyze_both_deep` instead, see there for why."""
    tags, caption = await asyncio.gather(
        _run_analyzer("WD14", analyze_tags(source_bytes, settings)),
        _run_analyzer("Qwen-VL", analyze_caption(source_bytes, settings)),
    )
    return tags, caption


async def _analyze_both_deep(
    source_bytes: bytes, settings: Settings
) -> tuple[str | None, tuple[str, str] | None]:
    """Same WD14-tags/Qwen-VL-caption pairing as `_analyze_both` (including
    the caption side's `(positive, negative)` shape), but the caption side
    always uses the bigger `analyze_caption_deep` model. `photo_message`'s
    directly-uploaded photos aren't on the interactive generation critical
    path the way a "🏷️ Analyze Image" tap on a generated image is, so there's no
    reason to default to the cheap model there and make the user ask twice
    for the better one."""
    tags, caption = await asyncio.gather(
        _run_analyzer("WD14", analyze_tags(source_bytes, settings)),
        _run_analyzer("Qwen-VL (deep)", analyze_caption_deep(source_bytes, settings)),
    )
    return tags, caption


async def _send_derived_prompt(
    reply_target: Message,
    storage: Storage,
    chat_id: int,
    checkpoint: str,
    label: str,
    prompt: str | None,
    negative_prompt: str = "",
) -> None:
    """One standalone message per analyzer, each with its own "🎨 Generate"/
    "📋 Copy" buttons scoped to that specific prompt (see storage.py's
    `derived_prompt`) — not a shared button on a combined message, since
    the two prompts are independent and the user may only want to act on
    one of them. `negative_prompt`, when non-empty (a Qwen-VL caption's
    suggested negative — see `analyze_caption` — WD14 tags never have one),
    is shown as its own line and stored alongside so that "🎨 Generate"
    button generates with it as the negative prompt too. Shared by
    `postprocess_callback` and `photo_message`."""
    if prompt is None:
        await reply_target.reply_text(f"{label}: failed — see server log.")
        return
    prompt_id = uuid.uuid4().hex[:12]
    storage.store_derived_prompt(prompt_id, chat_id, checkpoint, prompt, negative_prompt)
    text = f"{label}:\n{prompt}"
    if negative_prompt:
        text += f"\n\n🚫 Suggested negative:\n{negative_prompt}"
    await reply_target.reply_text(
        text, reply_markup=_generate_from_prompt_keyboard(prompt_id, prompt)
    )


async def _send_tag_and_caption_prompts(
    reply_target: Message,
    storage: Storage,
    chat_id: int,
    checkpoint: str,
    caption_label: str,
    tags: str | None,
    caption: tuple[str, str] | None,
) -> None:
    """Send the WD14-tags and Qwen-VL-caption derived prompts as a pair via
    `_send_derived_prompt` — every side-by-side analysis call site
    (`photo_message`, `_import_without_metadata`, `postprocess_callback`'s
    `ANALYZE_ONLY_CALLBACK_KIND`) sends this same pair once its `(tags,
    caption)` result comes back; only `caption_label` differs between them
    (quick vs. deep vs. imported-image)."""
    caption_positive, caption_negative = caption if caption is not None else (None, "")
    await _send_derived_prompt(reply_target, storage, chat_id, checkpoint, "🏷️ WD14 tags", tags)
    await _send_derived_prompt(
        reply_target,
        storage,
        chat_id,
        checkpoint,
        caption_label,
        caption_positive,
        caption_negative,
    )


async def _deliver_generation_result(
    status_message: Status,
    reply_target: Message,
    chat_id: int,
    storage: Storage,
    images: list[GeneratedImage],
) -> None:
    """Shared tail of `generate_message`/`again_callback` once a batch of
    images has been produced: mint a fresh generation snapshot for the next
    "Generate Again" tap, send + register each image, then report "Done"
    with the "Generate Again" button as a fresh message. `reply_target` is
    the message new image replies attach to (the original prompt message,
    or the callback query's own message).

    The "Done" report is a new message sent *after* the images, not an
    edit of `status_message` in place — an edit can't change a message's
    position in the chat, so editing the progress message would leave
    "Generate Again" sitting above the images it refers to. `status_message`
    is deleted once the images are sent, the same way post-processing
    (`postprocess_callback`) retires its own progress message.

    Images are sent concurrently rather than one at a time — each is an
    independent Telegram call, so a batch shouldn't pay for N sequential
    round-trips. The one tradeoff: for batch_size > 1, the order images
    land in the chat is whatever order their `sendPhoto` calls happen to
    complete in, not necessarily the batch's original order.
    """
    snapshot_id = uuid.uuid4().hex[:12]
    storage.store_generation_snapshot(
        snapshot_id, chat_id, _serialize_generation_params(images[0].full_params)
    )
    await asyncio.gather(
        *(_send_and_store_result(reply_target, chat_id, storage, img) for img in images)
    )
    await status_message.delete()
    await reply_target.reply_text(
        f"Done — {len(images)} image(s).{_artist_report(images[0].full_params.random_artists)}",
        reply_markup=_again_keyboard(snapshot_id, _can_reroll_artists(images[0].full_params)),
    )


def _artist_report(artists: list[str]) -> str:
    """The "🎨 Artist: …" line appended to a generation's "Done" report — empty
    unless a `<ra>` picked somebody. Names only, so the line doubles as the
    answer to "which artist was that?" without the user having to open
    "🐛 Show Prompt"; the weight the tag asked for is in the prompt itself.
    Spelled with spaces (`haruyama kazunari`) because this line names a person
    for a human to read — the stored booru spelling, and the one the prompt got,
    are a profile's business, not this line's."""
    if not artists:
        return ""
    return (
        "\n🎨 Artist"
        + ("s" if len(artists) > 1 else "")
        + ": "
        + ", ".join(artist_prompt_name(name) for name in artists)
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/start` — send the command summary."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return
    await update.effective_message.reply_text(
        "Send me a prompt and I'll generate an image with ComfyUI, or a "
        "photo and I'll analyze it into a prompt. Prefix any word with - to "
        'send it as a negative instead, e.g. "1girl, outdoors, -blurry, '
        '-watermark". Write $name to insert a saved character or favorite, e.g. '
        '"$alice, $wlop, forest". Add <ar:2:3> (or 16:9, 3:2, …) to pick the '
        "image's shape, or <ra> to draw in some random artist's style "
        "(<ra:0.8:e621:2000> narrows it down).\n\n"
        "/model — pick a checkpoint\n"
        "/settings — view or change generation defaults for the current model\n"
        "/lora — toggle which of the current model's LoRAs are applied\n"
        "/reload — reload model_profiles/*.json and check for new LoRAs, "
        "no restart needed\n"
        "/character save <name> | <prompt> — save a reusable character design\n"
        "/characters — list saved characters, activate one, or ✏️ edit/🔤 rename it\n"
        "/fav <category> <name> | <text> [| <note>] — save a tag, artist or phrase\n"
        "/favs — browse your saved favorites\n"
        f"/stream [prompt] — generate single images back-to-back (up to {STREAM_HARD_LIMIT}) "
        "until /stop, sending each one immediately; omit the prompt and I'll ask for it\n"
        "/stop — stop a running /stream\n"
        "/rp — how to write a regional prompt (a different prompt for each side "
        "of the image), with a template to copy\n"
        "/pose — set an OpenPose skeleton for images to follow; /pose off to clear it\n"
        "/tags <query> — search danbooru/e621 tags to build a prompt\n"
        "/tagcheck <prompt> — check a prompt's tags against the tag database\n"
        "/help — show this message",
        reply_markup=_MAIN_KEYBOARD,
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/help` — alias for `/start`."""
    await start(update, context)


def _checkpoint_labels(checkpoints: list[str], profiles: list[ModelProfile]) -> list[str]:
    """Resolve each checkpoint to its matching profile's `display_name`
    (falling back to the raw filename when none matches), then disambiguate
    any labels that collide — e.g. several version variants of one model
    (`FurryToonMix_v2.safetensors`, `FurryToonMix_v3.safetensors`) all
    matching the same profile's glob and thus getting the same static
    `display_name` — by appending each colliding checkpoint's filename stem,
    the one piece of information that actually varies between them."""
    raw_labels = []
    for ckpt in checkpoints:
        profile = resolve_profile(ckpt, profiles)
        raw_labels.append(profile.display_name if profile else ckpt)
    counts = Counter(raw_labels)
    return [
        f"{label} ({Path(ckpt).stem})" if counts[label] > 1 else label
        for ckpt, label in zip(checkpoints, raw_labels)
    ]


async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/model` — list checkpoints ComfyUI has installed as an inline
    keyboard (labeled with the matching profile's `display_name` where one
    exists, disambiguated by filename when several checkpoints share a
    label — see `_checkpoint_labels`), for `model_callback` to act on."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    client: ComfyClient = context.bot_data["comfy_client"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]

    try:
        checkpoints = await client.list_checkpoints()
    except (ComfyUIError, OSError) as exc:
        logger.exception("Failed to list checkpoints")
        await update.effective_message.reply_text(f"Couldn't reach ComfyUI: {exc}")
        return

    if not checkpoints:
        await update.effective_message.reply_text("ComfyUI reports no checkpoints installed.")
        return

    context.bot_data["available_checkpoints"] = checkpoints

    labels = _checkpoint_labels(checkpoints, profiles)
    buttons = [
        [InlineKeyboardButton(label, callback_data=f"model:{i}")] for i, label in enumerate(labels)
    ]
    buttons.append([InlineKeyboardButton("✖ Close", callback_data="model:close")])

    await update.effective_message.reply_text(
        "Choose a model:", reply_markup=InlineKeyboardMarkup(buttons)
    )


async def model_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `model:<index>` tap from `model_command`'s keyboard: persist
    the chosen checkpoint as this chat's selection. The index is stale (and
    rejected) if `context.bot_data["available_checkpoints"]` has since
    changed — e.g. from a newer `/model` call in another chat. `model:close`
    (the keyboard's own "✖ Close" button) just deletes the picker message
    instead, the same as `/lora`'s and `/settings`' own Close buttons."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    _, index_str = query.data.split(":", 1)
    if index_str == "close":
        await query.answer()
        await query.message.delete()
        return

    checkpoints: list[str] = context.bot_data.get("available_checkpoints", [])
    index = int(index_str)
    if index >= len(checkpoints):
        await query.answer("That model list is stale — run /model again.", show_alert=True)
        return

    checkpoint = checkpoints[index]
    storage: Storage = context.bot_data["storage"]
    storage.set_checkpoint(update.effective_chat.id, checkpoint)

    profiles: list[ModelProfile] = context.bot_data["profiles"]
    label = _checkpoint_labels(checkpoints, profiles)[index]

    await query.answer()
    await query.edit_message_text(f"Model set to: {label}")


async def reload_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/reload` — reload every `model_profiles/*.json` from disk into
    `bot_data['profiles']`, picking up a hand-edited profile (a manually
    added LoRA entry, a new `civitai_base_models` list, tweaked defaults, a
    brand-new profile file) without restarting the bot. If
    `Settings.comfyui_loras_dir` is configured, runs one LoRA
    auto-discovery pass first (see `lora_discovery.
    reload_profiles_and_discover`), so a LoRA file dropped in since the bot
    last started gets registered too — the standalone-command counterpart
    to `/lora`'s own "🔁 Reload profiles" button, for when the thing that
    needs picking up isn't tied to whatever checkpoint `/lora` happens to
    have open. `/model`'s own checkpoint *list* needs no equivalent —
    `ComfyClient.list_checkpoints()` is already queried fresh on every
    `/model` tap — but its *labels* come from `bot_data['profiles']`
    (`_checkpoint_labels`), so a stale profile list can still show a raw
    filename there instead of a profile's nice `display_name` until this
    runs."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    status = await message.reply_text("🔄 Reloading model profiles…", disable_notification=True)

    storage: Storage = context.bot_data["storage"]
    profiles, discovered = await reload_profiles_and_discover(settings, storage)
    context.bot_data["profiles"] = profiles

    note = " New LoRA(s) were found and registered — check /lora." if discovered else ""
    await status.edit_text(f"✅ Reloaded {len(profiles)} model profile(s).{note}")


def _characters_keyboard(
    characters: list[dict[str, Any]], active: str | None
) -> InlineKeyboardMarkup:
    """One row per saved character: an activate button (✅-marked if it's
    `active`) plus "✏️ Edit" (change its prompt in place) and "🔤 Rename"
    buttons, and a "Clear active character" row when one is active."""
    rows = []
    for char in characters:
        label = f"✅ {char['name']}" if char["name"] == active else char["name"]
        rows.append(
            [
                InlineKeyboardButton(
                    label,
                    callback_data=f"char:activate:{char['name']}",
                    style=_current_style(char["name"] == active),
                ),
                InlineKeyboardButton("✏️ Edit", callback_data=f"char:edit:{char['name']}"),
                InlineKeyboardButton("🔤 Rename", callback_data=f"char:rename:{char['name']}"),
            ]
        )
    if active is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    "❌ Clear active character",
                    callback_data="char:clear",
                    style=KeyboardButtonStyle.DANGER,
                )
            ]
        )
    return InlineKeyboardMarkup(rows)


async def character_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/character save <name> | <positive> [| <negative>]` or
    `/character delete <name>` — manage this chat's saved characters; any
    other/missing subcommand just shows `CHARACTER_HELP`."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    storage: Storage = context.bot_data["storage"]
    chat_id = update.effective_chat.id

    raw = (message.text or "").split(maxsplit=1)
    rest = raw[1] if len(raw) > 1 else ""

    # word-boundary match, like `/fav`: "/character savehouse x | y" saves
    # a character called "house" under a prefix match — it must show help
    if rest.split(maxsplit=1)[:1] == ["save"]:
        body = rest[len("save") :].strip()
        parts = [p.strip() for p in body.split("|")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            await message.reply_text(
                "Usage: /character save <name> | <positive prompt> [| <negative prompt>]"
            )
            return
        name = parts[0]
        if not CHARACTER_NAME_RE.match(name):
            await message.reply_text(
                "Character names can only use letters, digits, '-' and '_' (max 32 chars)."
            )
            return
        positive_prompt = parts[1]
        negative_prompt = parts[2] if len(parts) > 2 else ""
        storage.save_character(chat_id, name, positive_prompt, negative_prompt)
        await message.reply_text(f"Saved character '{name}'. Activate it with /characters.")
        return

    if rest.split(maxsplit=1)[:1] == ["delete"]:
        name = rest[len("delete") :].strip()
        if not name:
            await message.reply_text("Usage: /character delete <name>")
            return
        if storage.get_character(chat_id, name) is None:
            await message.reply_text(f"No saved character named '{name}'.")
            return
        storage.delete_character(chat_id, name)
        await message.reply_text(f"Deleted character '{name}'.")
        return

    await message.reply_text(CHARACTER_HELP)


async def characters_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/characters` — list this chat's saved characters as an inline
    keyboard to activate one, for `character_callback` to act on."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    characters = storage.list_characters(chat_id)
    if not characters:
        await update.effective_message.reply_text("No saved characters yet.\n\n" + CHARACTER_HELP)
        return

    active = storage.get_active_character_name(chat_id)
    header = f"Active character: {active}" if active else "No character active — tap one to use it."
    await update.effective_message.reply_text(
        header, reply_markup=_characters_keyboard(characters, active)
    )


async def character_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `char:clear`, `char:edit_cancel`, `char:rename_cancel`,
    `char:edit:<name>`, `char:rename:<name>` or `char:activate:<name>` tap
    from `characters_command`'s keyboard: clear this chat's active
    character, back out of a pending edit/rename, start one (see
    `_consume_awaiting_character_edit`/`_consume_awaiting_character_rename`
    for how the follow-up message is consumed), or activate a character."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    parts = query.data.split(":", 2)
    action = parts[1]

    if action == "clear":
        storage.clear_active_character(chat_id)
        await query.answer("Active character cleared.")
        await edit_message_text_safely(
            query,
            "No character active — tap one to use it.",
            _characters_keyboard(storage.list_characters(chat_id), None),
        )
        return

    if action in ("edit_cancel", "rename_cancel"):
        pending_key = (
            "awaiting_character_edit" if action == "edit_cancel" else "awaiting_character_rename"
        )
        pop_pending(context.chat_data, pending_key, query.message)
        await query.answer("Cancelled.")
        await edit_message_text_safely(
            query, "Cancelled — character unchanged.", InlineKeyboardMarkup([])
        )
        return

    name = parts[2]
    character = storage.get_character(chat_id, name)
    if character is None:
        await query.answer(
            "That character no longer exists — refresh with /characters.", show_alert=True
        )
        return

    if action == "edit":
        pop_pending(context.chat_data, "awaiting_character_rename", query.message)
        set_pending(context.chat_data, "awaiting_character_edit", query.message, name)
        await query.answer()
        lines = [
            f"Send the new prompt for '{name}' as:",
            "<positive prompt> [| <negative prompt>]",
            "",
            f"Current positive: {character['positive_prompt']}",
        ]
        if character["negative_prompt"]:
            lines.append(f"Current negative: {character['negative_prompt']}")
        await query.message.reply_text(
            "\n".join(lines), reply_markup=_character_edit_cancel_keyboard()
        )
        return

    if action == "rename":
        pop_pending(context.chat_data, "awaiting_character_edit", query.message)
        set_pending(context.chat_data, "awaiting_character_rename", query.message, name)
        await query.answer()
        await query.message.reply_text(
            f"Send the new name for '{name}' (letters, digits, '-' and '_' only, max 32 chars).",
            reply_markup=_character_rename_cancel_keyboard(),
        )
        return

    storage.set_active_character(chat_id, name)
    await query.answer(f"Activated '{name}'.")
    await edit_message_text_safely(
        query,
        f"Active character: {name}",
        _characters_keyboard(storage.list_characters(chat_id), name),
    )


async def _resolve_checkpoint_or_default(
    message: Message,
    chat_id: int,
    storage: Storage,
    client: ComfyClient,
    context: ContextTypes.DEFAULT_TYPE,
) -> str | None:
    """This chat's selected checkpoint, or ComfyUI's first available one
    (persisted as the new selection) if none has been picked yet — shared
    by `generate_message` and `stream_command`. Returns None if it already
    replied with an error (ComfyUI unreachable / no checkpoints installed);
    callers should treat that the same as `_run_reporting_errors`: stop
    here."""
    checkpoint = storage.get_checkpoint(chat_id)
    if checkpoint is not None:
        return checkpoint

    try:
        checkpoints = await client.list_checkpoints()
    except (ComfyUIError, OSError) as exc:
        await message.reply_text(f"Couldn't reach ComfyUI: {exc}")
        return None
    if not checkpoints:
        await message.reply_text("ComfyUI reports no checkpoints installed.")
        return None

    checkpoint = checkpoints[0]
    storage.set_checkpoint(chat_id, checkpoint)
    context.bot_data["available_checkpoints"] = checkpoints
    await message.reply_text(
        f"No model selected yet — defaulting to {checkpoint}. Use /model to change it."
    )
    return checkpoint


#: Matches a "-token" where the "-" sits at the very start of the prompt or
#: right after whitespace/a comma — i.e. a delimiter, not a mid-word hyphen
#: like "well-lit" (the char before "-" there is "l", so the lookbehind
#: fails and it's left alone). The token itself stops at the next comma or
#: whitespace, so both tag-style ("1girl, -watermark, -blurry") and
#: space-separated ("a cat -blurry -watermark") prompts work the same way.
_NEGATIVE_TOKEN_RE = re.compile(r"(?<![^\s,])-([^\s,]+)")

#: A "+-weight" prefix — one or more "+" at the very start of a token (after
#: start/whitespace/comma, the same delimiter rule as `_NEGATIVE_TOKEN_RE`, so
#: a mid-token plus like "c++" or a spaced "1 + 2" is left alone) plus the
#: words it weights. A word ends the phrase at a comma, colon or closing
#: bracket, at a `$name`/`<…>` directive, at another token-start "+", or as soon
#: as the token continues past a word boundary — so `+brown hair` weights the
#: whole phrase while `+a +b` weights two tags, and `+a+b` / `+a] b` are left
#: alone entirely. A parenthesised part of the tag is kept inside it, since
#: booru names carry them (`+hammer_(sunset_beach)`). At most nine "+": beyond
#: 1.9 the shorthand stops making sense and the text is left untouched for the
#: user's own ComfyUI `(tag:2.5)` syntax.
_PLUS_WORD_BODY = r"[^\s,:+\])(<$]+"
_PLUS_WORD = rf"{_PLUS_WORD_BODY}(?:\([^()]*\)(?:{_PLUS_WORD_BODY})?)?(?![^\s,])"
_PLUS_WEIGHT_RE = re.compile(rf"(?<![^\s,])(\+{{1,9}})({_PLUS_WORD}(?:[ \t]+{_PLUS_WORD})*)")

#: A "+" run on a tag that already carries its own explicit weight —
#: `+smile:1.5`, or the phrase form `+brown hair:1.5`. Wrapping that again
#: would give the invalid `(smile:1.5:1.1)` (ComfyUI reads a third segment as a
#: token index), so the pluses are dropped and the user's own weight is wrapped
#: on its own. Parentheses are excluded from the tag: an unclosed one
#: (`+a(b:1.5`) would otherwise be wrapped into a group that can't balance.
_PLUS_EXPLICIT_RE = re.compile(
    r"(?<![^\s,])(\+{1,9})"
    r"([^\s,+<()$](?:[^\s,+()<$]|[ \t](?![<$]))*?:[0-9]*\.?[0-9])(?![^\s,])"
)

#: A "+" run sitting directly in front of a `<lora:…>`/`<ra>`/`<ar:…>`
#: directive or a `$name`, with nothing weightable behind it — the leftover of
#: `+<ra>`. Extracting the directive would otherwise leave a bare "+"
#: conditioning the run on nothing. (A `$name` is normally inserted before this
#: runs, so the `$` case only covers a reference that was deleted outright.)
_PLUS_BEFORE_REF_RE = re.compile(r"(?<![^\s,])\+{1,9}(?=[<$])")

#: A "+" run with nothing at all behind it — the leftover of a directive that
#: was stripped before this ran (the "✏️ Detail Prompt" path strips `<ra>` up
#: front). A lone "+" is never a tag, so it's dropped rather than sent to CLIP.
_BARE_PLUS_RE = re.compile(r"(?<![^\s,])\+{1,9}(?=[\s,]|$)")


def expand_plus_weights(text: str) -> str:
    """Rewrite `+`-prefixed weighting into ComfyUI's `(tag:weight)` syntax —
    each "+" adds 0.1 on top of 1.0, so `+smile` becomes `(smile:1.1)` and
    `++smile` becomes `(smile:1.2)`. Brackets and colons are a hunt on a
    mobile keyboard; "+" is one key.

    Runs on the text that will actually condition the run — after `$name`
    expansion, so a "+" in front of a reference weights the tag it inserts
    rather than the whole reference, and so a "+" saved inside a character or
    favorite behaves the same everywhere. Only the "as typed" raw copy is left
    alone, so "✏️ Prompt" round-trips and re-expands identically (same
    contract as `$name`). Already-weighted text passes through untouched: the
    "+" must sit at a token start, and `(smile:1.2)` carries no bare run of
    "+". A "+" left with nothing behind it (in front of a directive, or after
    one was stripped) is dropped instead of wrapping the directive."""
    text = _PLUS_EXPLICIT_RE.sub(lambda m: f"({m.group(2)})", text)
    text = _PLUS_BEFORE_REF_RE.sub("", text)
    text = _PLUS_WEIGHT_RE.sub(lambda m: f"({m.group(2)}:{1 + 0.1 * len(m.group(1)):.1f})", text)
    return _BARE_PLUS_RE.sub("", text)


def _normalize_prompt_block(text: str) -> str:
    """Turn one side of a `NEGATIVE_BLOCK_SEP_RE`-split prompt — tags spread
    across commas, newlines, or both — into a single comma-joined string."""
    parts = [part.strip() for part in re.split(r"[,\n]", text)]
    return join_nonempty(parts)


def _split_negative_prompt(text: str) -> tuple[str, str]:
    """Split a raw prompt message into `(positive, negative)`. A "---" line
    (see `NEGATIVE_BLOCK_SEP_RE`) takes priority — everything above it is
    positive, everything below is negative, letting a whole block of
    negative tags be written plainly instead of "-prefixed" one by one.
    Without one, falls back to pulling out individual "-token" negatives
    (see `_NEGATIVE_TOKEN_RE`), so "1girl, outdoors, -blurry, -watermark"
    still generates with "blurry, watermark" appended to the negative
    prompt instead of ending up literally in the positive one. Either way,
    a bare newline between tags is treated the same as a comma (see
    `_normalize_prompt_block`) — for someone who prefers writing one tag
    per line (CRLF included; `message_text` already normalizes it to
    "\\n") over comma-separating them. The "+"-weight shorthand (see
    `expand_plus_weights`) is *not* applied here — callers expand the side
    that conditions the run, so the "as typed" copy can stay literal."""
    block_match = NEGATIVE_BLOCK_SEP_RE.search(text)
    if block_match:
        positive = _normalize_prompt_block(text[: block_match.start()])
        negative = _normalize_prompt_block(text[block_match.end() :])
        return positive, negative

    negatives = [match.group(1) for match in _NEGATIVE_TOKEN_RE.finditer(text)]
    remainder = _NEGATIVE_TOKEN_RE.sub("", text)
    positive = _normalize_prompt_block(remainder)
    positive = re.sub(r"\s{2,}", " ", positive).strip()
    return positive, join_nonempty(negatives)


def _resolve_effective_prompt(
    prompt_text: str,
    character: dict[str, str] | None,
    references: ReferenceExpander | None = None,
) -> tuple[str, str, str, str]:
    """Combine a raw prompt message with the active character (if any) into
    `(effective_prompt, extra_negative_prompt, raw_positive, raw_negative)`
    for `generate()`: splits the message into positive/negative (a "---"
    block separator, or else "-token" negatives — see
    `_split_negative_prompt`), folds the character's own saved
    positive/negative prompt in around them, and leaves profile-level
    negative defaults for `generate()`/`resolve_generation_params` to layer
    underneath. `raw_positive`/`raw_negative` are that same split, *before*
    the character folding — exactly what the user typed, for "🐛 Show
    Prompt"'s second output (see `GenerationParams.raw_positive_prompt`).
    `references` expands `$name`s (see `prompt_refs`) on both sides — still
    unexpanded in `raw_*`, so Show Prompt's copy re-expands against the
    current definitions — and adds the referenced characters' negatives;
    raises `UnknownReferenceError` for a name that isn't saved. The "+"-weight
    shorthand (see `expand_plus_weights`) is expanded last of all — after the
    `$name` expansion and after the active character is folded in, so a "+"
    reads the same wherever it was saved (`+$alice` weights the tag the
    reference inserts, not the whole reference) — and only on the effective
    side, leaving "+" in the raw copy exactly as typed."""
    raw_positive, raw_negative = _split_negative_prompt(prompt_text)
    positive, negative = raw_positive, raw_negative
    if references is not None:
        positive = references.expand(positive)
        negative = join_nonempty([references.expand(negative), references.negatives])
    effective_prompt, extra_negative = (
        (
            join_nonempty([character["positive_prompt"], positive]),
            join_nonempty([character["negative_prompt"], negative]),
        )
        if character
        else (positive, negative)
    )
    effective_prompt = expand_plus_weights(effective_prompt)
    extra_negative = expand_plus_weights(extra_negative)
    return effective_prompt, extra_negative, raw_positive, raw_negative


def _reference_expander(
    storage: Storage, chat_id: int, user_id: int | None, *, strict: bool = True
) -> ReferenceExpander:
    """`$name` lookup for a prompt typed in `chat_id` by `user_id`: this
    chat's characters, then that user's own favorites (none without a user,
    e.g. an anonymous channel post)."""
    favorites = storage.list_favorites(user_id) if user_id is not None else []
    return ReferenceExpander(storage.list_characters(chat_id), favorites, strict=strict)


def _resolve_profile_and_prompt(
    chat_id: int,
    checkpoint: str,
    prompt_text: str,
    storage: Storage,
    profiles: list[ModelProfile],
    *,
    use_active_character: bool = True,
    references: ReferenceExpander | None = None,
) -> tuple[ModelProfile, str, str, str | None, str | None, dict[str, int], ArtistTags]:
    """This chat's profile (with its `/settings` and `/lora` overrides
    applied) plus the active character folded into `prompt_text` via
    `_resolve_effective_prompt` — the shared setup `generate_message` and
    `_run_stream` both need before calling `generate()`. Returns `(profile,
    effective_prompt, extra_negative, raw_positive, raw_negative,
    size_overrides, artist_tags)`.
    `use_active_character=False` skips the active character — `/rp` places
    characters per region with `$name` instead, and folding one into the
    global prompt would put it on every character at once. `references`
    is passed through to `_resolve_effective_prompt` (`$name` expansion,
    which can raise `UnknownReferenceError`). `<lora:…>` tags are then
    taken out of the prompt and layered onto the profile (see `lora_refs`),
    raising `UnknownLoraError` — itself an `UnknownReferenceError` — for one
    the profile doesn't list. An `<ar:…>` tag (see `aspect_refs`) is taken
    out too and becomes `size_overrides` — `width`/`height` for
    `generate()`'s `overrides`, empty without one — which also keeps
    `/pose` from reshaping it; a bad one raises `InvalidAspectRatioError`,
    also an `UnknownReferenceError`. `<ra>` tags (see `artist_refs`) are
    taken out of both sides and returned as `artist_tags` rather than
    resolved here: the artist is drawn fresh per generation, so a `/stream`
    gets a new one for every image, and only the caller knows how many
    generations it's about to run. A malformed one raises
    `InvalidArtistTagError`, also an `UnknownReferenceError`."""
    profile = resolve_profile(checkpoint, profiles)
    profile = apply_profile_override(profile, checkpoint, storage.get_override(chat_id, checkpoint))
    profile = apply_lora_overrides(profile, storage.get_lora_overrides(chat_id, checkpoint))
    profile = apply_lora_strength_overrides(
        profile, storage.get_lora_strength_overrides(chat_id, checkpoint)
    )

    active_character_name = (
        storage.get_active_character_name(chat_id) if use_active_character else None
    )
    character = (
        storage.get_character(chat_id, active_character_name) if active_character_name else None
    )
    effective_prompt, extra_negative, raw_positive, raw_negative = _resolve_effective_prompt(
        prompt_text, character, references
    )
    # `<lora:…>` tags, read after `$name` expansion so a character or
    # favorite can bring its own LoRA. `raw_*` keep them, so Show Prompt's
    # copy and "as typed" still carry the tag.
    effective_prompt, positive_tags = extract_lora_tags(effective_prompt)
    extra_negative, negative_tags = extract_lora_tags(extra_negative)
    profile = apply_prompt_loras(profile, positive_tags + negative_tags)
    # `<ar:…>`, from either side; the positive's wins. Sized from the
    # profile's resolved size, `/settings` included.
    effective_prompt, aspect = extract_aspect_tag(effective_prompt)
    extra_negative, negative_aspect = extract_aspect_tag(extra_negative)
    aspect = aspect or negative_aspect
    size_overrides = _aspect_size_overrides(checkpoint, profile, aspect) if aspect else {}
    # `<ra>`, last: like `<lora:…>` it has to see the prompt after `$name`
    # expansion, and the artist it names must not be one the prompt already
    # carries — which is only knowable once the character and profile text are
    # in there. Not resolved here, only collected (see the docstring).
    effective_prompt, positive_artists = extract_artist_tags(effective_prompt)
    extra_negative, negative_artists = extract_artist_tags(extra_negative)
    return (
        profile,
        effective_prompt,
        extra_negative,
        raw_positive,
        raw_negative,
        size_overrides,
        ArtistTags(positive_artists, negative_artists),
    )


def _artist_underscores(profile: ModelProfile | None) -> bool:
    """Whether an `<ra>` writes this checkpoint's artists with their booru
    underscores. Off for a chat with no profile for the checkpoint — spaced
    names are the default (`artist_refs.artist_prompt_name`)."""
    return bool(profile.artist_tag_underscores) if profile else False


def _snapshot_artist_settings(
    context: ContextTypes.DEFAULT_TYPE,
    storage: Storage,
    chat_id: int,
    full_params: GenerationParams,
) -> tuple[list[TagSource], bool]:
    """Which dictionary an `<ra>` re-run of a stored snapshot draws from, and
    whether it writes the artist with its booru underscores: both come off the
    checkpoint's profile as this chat currently has it — the same profile
    `_resolve_profile_and_prompt` builds, and the reason a re-roll of a bare
    `<ra>` follows a `/settings` dictionary change the way a fresh prompt
    would."""
    checkpoint = full_params.checkpoint
    profile = apply_profile_override(
        resolve_profile(checkpoint, context.bot_data["profiles"]),
        checkpoint,
        storage.get_override(chat_id, checkpoint),
    )
    return (
        default_tag_sources(profile.tag_dictionary if profile else None),
        _artist_underscores(profile),
    )


def _apply_artist_tags(
    artist_tags: ArtistTags,
    context: ContextTypes.DEFAULT_TYPE,
    profile: ModelProfile | None,
    positive: str,
    negative: str,
) -> tuple[str, str, list[str]]:
    """`positive`/`negative` with a fresh `<ra>` pick appended to each, plus
    the artists chosen — the names, not the weighted spelling, so
    `GenerationParams.random_artists` can be shown and re-used as an
    exclusion. A no-op returning the texts untouched when the prompt has no
    `<ra>` (`artist_tags` is empty), which is also why the tag database is
    looked up inside rather than taken by the caller: a prompt without `<ra>`
    has no business needing one.

    Called once per `generate()`, which is what makes a `/stream` draw a new
    artist per image. The negative side never gets an artist the positive side
    just got: `<ra>` on both sides means "draw like this one, unlike that
    one". Raises `NoArtistCandidatesError`, an `UnknownReferenceError`, for a
    filter that matches nothing in the tag database."""
    if not artist_tags:
        return positive, negative, []
    tags_db: TagDatabase = context.bot_data["tags_db"]
    sources = default_tag_sources(profile.tag_dictionary if profile else None)
    underscores = _artist_underscores(profile)
    positive_fragment, positive_names = roll_artist_tags(
        artist_tags.positive,
        tags_db,
        sources,
        exclude_names=prompt_artist_names(positive),
        underscores=underscores,
    )
    negative_fragment, negative_names = roll_artist_tags(
        artist_tags.negative,
        tags_db,
        sources,
        # The positive side's artists, rolled *or* hand-named: pushing against
        # an artist the positive prompt already draws like is a contradiction
        # either way, and a shared name also makes "which token did `<ra>`
        # add?" ambiguous later (`bake_artist_tags`, `reroll_artist_tags`).
        exclude_names=(
            prompt_artist_names(negative) | prompt_artist_names(positive) | set(positive_names)
        ),
        underscores=underscores,
    )
    return (
        join_nonempty([positive, positive_fragment]),
        join_nonempty([negative, negative_fragment]),
        positive_names + negative_names,
    )


def _aspect_size_overrides(
    checkpoint: str, profile: ModelProfile | None, aspect: AspectRatio
) -> dict[str, int]:
    """`generate()` `overrides` for an `<ar:…>` tag: its shape at the pixel
    count of the size this chat would otherwise generate at."""
    base = resolve_generation_params(checkpoint, "", profile)
    width, height = size_for_aspect(aspect.width, aspect.height, base.width, base.height)
    return {"width": width, "height": height}


async def generate_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a plain-text message as a generation prompt: resolve this
    chat's checkpoint/profile/override/active-character, run `generate()`
    with live progress, then deliver the result. Defaults to ComfyUI's
    first available checkpoint (and remembers it) if none is selected yet.
    A pending "custom value" `/settings` entry (see
    `handle_custom_value_message`), a custom LoRA-strength entry from
    `/lora`'s strength-editing screen (`handle_lora_custom_value_message`),
    a favorite being edited from `/favs` (`handle_fav_edit_message`),
    or an in-progress `/stream` or `/rp` prompt, character-edit/-rename entry, or
    "⚙️ Customize" upscale denoise/tile-strength entry
    (`_consume_awaiting_upscale_custom`) or "✏️ Prompt" upscale prompt entry
    (`_consume_awaiting_upscale_prompt`) takes priority over treating the
    text as a prompt. "✏️ Detail Prompt" has no entry here to take priority
    over — it's a webapp editor now, not a chat follow-up (see
    `DETAIL_PROMPT_CALLBACK_KIND`)."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    if await handle_custom_value_message(update, context):
        return

    if await handle_lora_custom_value_message(update, context):
        return

    if await handle_fav_edit_message(update, context):
        return

    if await _consume_awaiting_stream_prompt(update, context):
        return

    if await _consume_awaiting_rp_prompt(update, context):
        return

    if await _consume_awaiting_character_edit(update, context):
        return

    if await _consume_awaiting_character_rename(update, context):
        return

    if await _consume_awaiting_upscale_custom(update, context):
        return

    if await _consume_awaiting_upscale_prompt(update, context):
        return

    if await _consume_awaiting_redo_denoise(update, context):
        return

    if await _consume_awaiting_pose_strength(update, context):
        return

    if await _consume_awaiting_kontext(update, context):
        return

    message = update.effective_message
    prompt_text = (message_text(message) or "").strip()
    if not prompt_text:
        return

    chat_id = update.effective_chat.id
    if is_regional_prompt(prompt_text):
        await _generate_regional(context, chat_id, message, prompt_text, rearm_on_error=False)
        return

    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]

    checkpoint = await _resolve_checkpoint_or_default(message, chat_id, storage, client, context)
    if checkpoint is None:
        return

    user_id = update.effective_user.id if update.effective_user else None
    try:
        profile, effective_prompt, extra_negative, raw_positive, raw_negative, size, artists = (
            _resolve_profile_and_prompt(
                chat_id,
                checkpoint,
                prompt_text,
                storage,
                profiles,
                references=_reference_expander(storage, chat_id, user_id),
            )
        )
        effective_prompt, extra_negative, artist_names = _apply_artist_tags(
            artists, context, profile, effective_prompt, extra_negative
        )
    except UnknownReferenceError as exc:
        await message.reply_text(f"⚠️ {exc}")
        return

    pose_png = await _pose_for_generation(message, storage, chat_id, profile, size)
    label = _pose_label("Generating", pose_png)
    status_message = await start_reply_status(context.bot_data, message, f"{label}… 0%")

    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "generation",
        generate(
            client,
            checkpoint,
            effective_prompt,
            profile,
            extra_negative_prompt=extra_negative,
            raw_positive_prompt=raw_positive,
            raw_negative_prompt=raw_negative,
            random_artists=artist_names,
            overrides=size or None,
            on_progress=_make_progress_callback(status_message, label=label),
            on_note=_batch_clamp_note(context.bot, chat_id, message.message_thread_id),
            pose_png=pose_png,
            pose_strength=storage.get_pose_strength(chat_id),
        ),
    )
    if images is None:
        return

    await _deliver_generation_result(status_message, message, chat_id, storage, images)


def _result_id_from_message(message: Message) -> str | None:
    """The `pending_result` id a bot result message's keyboard is scoped
    to, read off any `pp:<kind>:<result_id>` button on it (every page of
    `_post_process_keyboard` has some, as does the "📥 Download file"
    copy), or None for a message with no such keyboard."""
    markup = message.reply_markup
    if markup is None:
        return None
    for row in markup.inline_keyboard:
        for button in row:
            data = button.callback_data
            if isinstance(data, str) and data.startswith("pp:"):
                parts = data.split(":", 2)
                if len(parts) == 3:
                    return parts[2]
    return None


async def _link_edit_to_result(
    message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    file_id: str,
    *,
    pending_pose: bool = False,
    stored_filename: str | None = None,
    compression_note: str | None = None,
) -> bool:
    """Attach the settings of the bot result `message` replies to onto the
    image `message` itself carries — the "edited it in another app, sent it
    back" round trip. Returns False (caller carries on as usual) unless
    `message` replies to a bot result.

    Exists because an outside editor typically drops `png_metadata`'s
    chunk, so `document_message`'s own import can't recover anything; the
    reply itself is both the link to the settings and the signal that the
    upload isn't meant to be analyzed, so nothing slow runs. Writes a
    *fresh* `pending_result` from the original's `base_params` — nothing
    else carries over, so the old image's drawn-mask/Kontext redo rows
    (which belong to the old pixels) don't follow — and marks it
    `TELEGRAM_ONLY_FILENAME_PREFIX`, since the original's `filename` on
    ComfyUI is exactly the unedited image this replaces. No file download
    happens here: a `file_id` is all `pending_result` stores.
    `pending_pose` — the caller already knows `/pose` is waiting for this
    upload (`topics.peek_pending`/`_pose_captioned`) — hands the message to
    the pose flow instead of claiming it here. `stored_filename` overrides
    the default tgonly row name when the caller has already put a better
    source somewhere — `sticker_message` uploads the sticker's white-
    flattened PNG to ComfyUI's input dir and passes the marked name, since
    LoadImage composites the raw alpha-bearing sticker WebP over black.
    `compression_note`, when given, is the caller's heads-up that this
    upload path is lossy (photo, sticker) rather than byte-preserving
    (file)."""
    replied = message.reply_to_message
    if replied is None or pending_pose:
        return False
    source_id = _result_id_from_message(replied)
    if source_id is None:
        return False

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(source_id)
    if pending is None:
        await message.reply_text(
            "The image you replied to has expired, so its settings are gone and "
            "can't be attached to this one. Send it without replying to have it "
            "analyzed instead."
        )
        return True

    result_id = uuid.uuid4().hex[:12]
    storage.store_pending_result(
        result_id,
        chat_id,
        file_id,
        stored_filename or f"{TELEGRAM_ONLY_FILENAME_PREFIX}edited_{result_id}.png",
        pending["base_params"],
        # An edit of that picture — "🎨 Paint Regions" over it should start
        # from the original's noise, like painting over the original would.
        noise_index=pending.get("noise_index"),
    )
    params = _deserialize_generation_params(pending["base_params"])
    text = (
        "🔗 Linked to the image you replied to — its settings now apply to this "
        f"edited version.\n\nModel: {params.checkpoint}\n"
        f"Positive:\n{_elide(params.positive_prompt)}"
    )
    if compression_note:
        text += f"\n\n{compression_note}"
    await message.reply_text(text, reply_markup=_post_process_keyboard(result_id))
    return True


async def photo_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a directly-uploaded photo — as opposed to one of the bot's own
    generated images, which get analyzed via `_post_process_keyboard`'s
    "🏷️ Analyze Image" button instead — by running it through both analyzers and
    replying with each, including a "🎨 Generate" button on each so the
    derived prompt can be used right away. The caption side always uses the
    bigger `analyze_caption_deep` model (`_analyze_both_deep`, not the
    `_analyze_both`/`ANALYZE_ONLY_CALLBACK_KIND` cheap default that
    `postprocess_callback` uses for generated images) — an uploaded photo
    isn't on any interactive generation critical path, so there's no reason
    to default to the cheap model here. Resolves this chat's checkpoint the
    same way `generate_message` does (falling back to ComfyUI's first
    available one) only to scope that button's eventual profile/style — the
    analysis itself doesn't depend on it."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]

    if await _consume_pose_upload(update, context, message.photo[-1].file_id):
        return

    if await _link_edit_to_result(
        message,
        context,
        chat_id,
        message.photo[-1].file_id,
        pending_pose=peek_pending(context.chat_data, "awaiting_pose", message) is not None
        or _pose_captioned(message),
        compression_note=(
            "ℹ️ Sent as a photo, so Telegram compressed it (and capped its size). "
            "Send it as a file instead for full quality."
        ),
    ):
        return

    checkpoint = await _resolve_checkpoint_or_default(message, chat_id, storage, client, context)
    if checkpoint is None:
        return

    status_message = await start_reply_status(context.bot_data, message, "Analyzing image…")

    async def _download_and_analyze_both() -> tuple[str | None, tuple[str, str] | None]:
        source_bytes = await _download_telegram_file(context.bot, message.photo[-1].file_id)
        return await _analyze_both_deep(source_bytes, settings)

    result = await _run_reporting_errors(
        status_message, "Analysis", "uploaded-image analyze", _download_and_analyze_both()
    )
    if result is None:
        return
    tags, caption = result
    await status_message.delete()
    await _send_tag_and_caption_prompts(
        message, storage, chat_id, checkpoint, "💬 Qwen-VL caption (deep)", tags, caption
    )


def _flatten_sticker(data: bytes) -> bytes:
    """Re-encode a sticker's WebP as a PNG flattened onto plain white.
    Stickers are usually transparent, and PIL's `convert("RGB")` drops the
    alpha over *black* — WD14 and Qwen-VL then read the black field as part
    of the picture (and a transparent-background skeleton sticker's own
    `convert("RGB")` in `normalize_pose_image` would keep its limb colours
    but turn the transparent field black, failing that check's "skeleton on
    black" look in the confusing direction). White is the neutral field
    both analyzers and DWPose handle best. Opaque stickers pass through
    untouched."""
    image = Image.open(io.BytesIO(data))
    image.load()
    if image.mode == "P":
        image = image.convert("RGBA")
    if "A" not in image.getbands():
        return data
    flat = Image.new("RGB", image.size, "white")
    # `paste(image, (0, 0), image)` — the sticker-halo premultiply pitfall
    # (AGENTS.md) does NOT apply here: it only bites when the *destination*
    # is a transparent RGBA canvas, and this destination is opaque white
    # RGB, so the composite is plain over-white.
    flat.paste(image, (0, 0), image)
    out = io.BytesIO()
    flat.save(out, format="PNG")
    return out.getvalue()


async def sticker_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a sticker sent in the chat — the sticker twin of
    `photo_message`: download it, flatten any transparency onto white
    (`_flatten_sticker`), and run the same `_analyze_both_deep` pairing
    with a "🎨 Generate" button per prompt. Like a photo it also feeds the
    `/pose` flow (`_consume_pose_upload`) and the edited-image reply link
    (`_link_edit_to_result`) — sticker files are downloadable by
    `file_id` like any other Telegram file, so a sticker can *be* the
    chat's pose. Animated (TGS) and video (WebM) stickers are declined:
    their bytes aren't a still image either analyzer or DWPose can read.
    Telegram downscales every sticker to 512px, and that ceiling is
    nothing here can undo — worth remembering when a caption on a tiny
    line-art sticker comes out thin."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    sticker = message.sticker
    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]

    if sticker.is_animated or sticker.is_video:
        await message.reply_text(
            "That's an animated or video sticker — its file isn't a still "
            "image, so there's nothing for me to analyze or detect a pose in. "
            "Static stickers work."
        )
        return

    # Pose intent first, checked *without* consuming: a sticker `/pose` is
    # waiting for (or captioned `/pose`) must reach the pose flow even when
    # it happens to reply to a bot result, so the edit-reply link has to
    # stand down here — `peek_pending` keeps the pending state intact for
    # `_consume_pose_upload`'s own pop below.
    pending_pose = peek_pending(
        context.chat_data, "awaiting_pose", message
    ) is not None or _pose_captioned(message)

    status_message = await start_reply_status(context.bot_data, message, "Reading sticker…")
    source_bytes = await _run_reporting_errors(
        status_message,
        "Sticker",
        "sticker download",
        _download_telegram_file(context.bot, sticker.file_id),
    )
    download_failed = source_bytes is None
    flat_bytes: bytes | None = None
    if source_bytes is not None:
        try:
            flat_bytes = await asyncio.to_thread(_flatten_sticker, source_bytes)
        except Exception:
            logger.warning("Couldn't decode sticker file", exc_info=True)

    if pending_pose:
        if download_failed:
            return  # `_run_reporting_errors` already said why
        if flat_bytes is None:
            await status_message.edit_text(
                "I couldn't read that sticker file — it isn't an image I can decode."
            )
            return
        if await _consume_pose_upload(update, context, sticker.file_id, data=flat_bytes):
            await status_message.delete()
            return

    # The edit-reply link works even when the bytes couldn't be read — the
    # link only stores the `file_id` — but then the row points at the raw
    # alpha-bearing sticker WebP instead of a flattened ComfyUI upload, so
    # post-processing passes on it lose the transparency; the note says so
    # whenever the row ends up pointing at the raw bytes.
    link_note = (
        "ℹ️ Stickers are downscaled to 512×512 by Telegram. For a full-quality "
        "analysis send the image as a photo or file instead."
    )
    raw_source = flat_bytes is None
    stored_filename = None
    link_candidate = (
        not pending_pose
        and message.reply_to_message is not None
        and _result_id_from_message(message.reply_to_message) is not None
    )
    if flat_bytes is not None and link_candidate:
        result_id = uuid.uuid4().hex[:12]
        try:
            upload = await client.upload_image(
                flat_bytes, filename=f"tgsticker_{result_id}.png", overwrite=True
            )
        except (ComfyUIError, aiohttp.ClientError, TimeoutError, OSError):
            # ComfyUI unreachable — the link still works off the `file_id`;
            # it just points at the raw sticker WebP (LoadImage will drop
            # its alpha).
            logger.warning("Couldn't upload flattened sticker for link", exc_info=True)
            raw_source = True
        else:
            stored_filename = INPUT_DIR_FILENAME_PREFIX + upload["name"]
    if not pending_pose and await _link_edit_to_result(
        message,
        context,
        chat_id,
        sticker.file_id,
        stored_filename=stored_filename,
        compression_note=(
            link_note
            if not raw_source
            else link_note + " (I couldn't get a flattened copy of this sticker, "
            "so post-processing buttons on it may mishandle its transparency.)"
        ),
    ):
        await status_message.delete()
        return

    if download_failed:
        return  # already reported
    if flat_bytes is None:
        await status_message.edit_text(
            "I couldn't read that sticker file — it isn't an image I can decode."
        )
        return

    checkpoint = await _resolve_checkpoint_or_default(message, chat_id, storage, client, context)
    if checkpoint is None:
        return

    await status_message.edit_text("Analyzing sticker…")
    result = await _run_reporting_errors(
        status_message, "Analysis", "sticker analyze", _analyze_both_deep(flat_bytes, settings)
    )
    if result is None:
        return
    tags, caption = result
    await status_message.delete()
    await _send_tag_and_caption_prompts(
        message, storage, chat_id, checkpoint, "💬 Qwen-VL caption (deep)", tags, caption
    )


#: Telegram's Bot API can't hand a bot any file over 20MB — `getFile`
#: refuses outright, so an import of, say, a 4x-upscaled PNG simply isn't
#: possible through the bot API no matter how it's sent. Checked up front
#: against `Document.file_size` so the user gets a clear explanation
#: instead of an opaque `getFile` failure.
IMPORT_MAX_FILE_BYTES = 20 * 1024 * 1024

#: How much of a prompt an import summary prints before eliding. The full
#: text is always recoverable from the restored keyboard's "🐛 Show Prompt";
#: this is only about not spending a 4096-character Telegram message on two
#: prompts before any of the actual settings are visible.
_IMPORT_PROMPT_PREVIEW = 400


def _elide(text: str, limit: int = _IMPORT_PROMPT_PREVIEW) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _import_summary(metadata: dict[str, Any], params: GenerationParams) -> str:
    """The human-readable "here's what was in that file" reply for a
    successful import. Deliberately prints the settings rather than just
    "imported ✅" — the whole point of the round trip is that the file
    carries them, so showing them is the confirmation that it worked."""
    lines = ["📥 Imported — this image's own settings are restored.", ""]
    lines.append(f"Model: {params.checkpoint}")
    if params.loader == "split":
        lines.append(f"CLIP/VAE: {params.clip_name or '—'} / {params.vae_name or '—'}")
    lines.append(
        f"{params.steps} steps · cfg {params.cfg} · {params.sampler_name}/{params.scheduler}"
    )
    lines.append(f"Size: {params.width}×{params.height} · clip skip {params.clip_skip}")
    if metadata.get("seed") is not None:
        lines.append(f"Seed: {metadata['seed']}")
    if params.loras:
        lines.append(
            "LoRAs: " + ", ".join(f"{lora.name} @ {lora.strength_model}" for lora in params.loras)
        )
    origin = metadata.get("kind")
    created = metadata.get("created_at")
    if origin or created:
        lines.append(f"Origin: {origin or 'unknown'}{f' · {created}' if created else ''}")
    lines.append("")
    lines.append(f"Positive:\n{_elide(params.positive_prompt)}")
    if params.negative_prompt:
        lines.append(f"\nNegative:\n{_elide(params.negative_prompt)}")
    return "\n".join(lines)


def _foreign_image_summary(summary: dict[str, Any]) -> str:
    """The reply for a PNG that carries ComfyUI's `prompt` chunk but none of
    ours — an export from Krita AI Diffusion, a raw ComfyUI run, another
    bot. Its settings can be read well enough to show and to seed a new
    generation from, but not well enough to restore post-processing
    buttons, since those need a full `GenerationParams` this graph can't
    reconstruct (see `png_metadata`'s module docstring)."""
    lines = ["🔍 No comfytelegram metadata — but this image has a ComfyUI workflow in it.", ""]
    if "checkpoint" in summary:
        lines.append(f"Model: {summary['checkpoint']}")
    detail = " · ".join(
        str(part)
        for part in (
            f"{summary['steps']} steps" if "steps" in summary else "",
            f"cfg {summary['cfg']}" if "cfg" in summary else "",
            summary.get("sampler_name", ""),
            f"seed {summary['seed']}" if "seed" in summary else "",
        )
        if part
    )
    if detail:
        lines.append(detail)
    return "\n".join(lines)


async def document_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Import an image the user uploaded as a *file*, restoring the
    post-processing keyboard from the metadata embedded in it.

    This is the read side of `png_metadata`: download an image the bot may
    never have seen (or generated months ago, on a database since wiped),
    read its `comfytelegram` chunk, write a fresh `pending_result` row from
    the `params` dict it carries, and reply with the standard
    `_post_process_keyboard`. Every button then works — upscale, the
    detailers, "🩹 Fix Artifact", "🔁 Generate Again" — against an image
    with no prior row of its own. That makes "download for archiving,
    re-upload when more work is needed" a complete round trip.

    Registered on `filters.Document.IMAGE`, not `filters.PHOTO`, and that
    distinction is the whole feature: Telegram re-encodes every photo-type
    upload to JPEG, which strips PNG chunks in both directions. A photo
    therefore *cannot* carry metadata and is handled by `photo_message`
    (which analyzes its pixels instead); only the document path preserves
    the bytes. An image sent as a file with no metadata of ours falls back
    to `_foreign_image_summary` plus the same tag/caption analysis
    `photo_message` does, so uploading any image as a file still does
    something useful.
    """
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    document = message.document
    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]

    if document.file_size and document.file_size > IMPORT_MAX_FILE_BYTES:
        await message.reply_text(
            f"That file is {document.file_size / 1_048_576:.1f}MB — Telegram won't let "
            "a bot download anything over 20MB, so I can't read it. (This is a Bot API "
            "limit, not a setting.)"
        )
        return

    if await _consume_pose_upload(update, context, document.file_id):
        return

    if await _link_edit_to_result(message, context, chat_id, document.file_id):
        return

    status_message = await message.reply_text("Reading image…", disable_notification=True)

    async def _download() -> bytes:
        return await _download_telegram_file(context.bot, document.file_id)

    data = await _run_reporting_errors(status_message, "Import", "document import", _download())
    if data is None:
        return

    if not is_png(data):
        await status_message.edit_text(
            "That file isn't a PNG, so it can't carry generation metadata. "
            "Send it as a photo instead if you want it analyzed."
        )
        return

    metadata = extract_metadata(data)
    if metadata is None:
        await _import_without_metadata(message, status_message, context, data, chat_id)
        return

    try:
        params = _deserialize_generation_params(metadata["params"])
    except (KeyError, TypeError, ValueError):
        # a `params` dict this build can't make sense of (hand-edited
        # archive, or fields from a future schema) — treat it like any
        # other metadata-less import instead of dying on untrusted bytes
        logger.warning("Imported image has unreadable generation metadata", exc_info=True)
        await _import_without_metadata(message, status_message, context, data, chat_id)
        return
    result_id = uuid.uuid4().hex[:12]
    # Telegram-only: the uploaded document *is* the lossless PNG, while the
    # embedded `filename` may name a different (or pre-edit) file on this
    # ComfyUI — see TELEGRAM_ONLY_FILENAME_PREFIX.
    storage.store_pending_result(
        result_id,
        chat_id,
        document.file_id,
        TELEGRAM_ONLY_FILENAME_PREFIX
        + (metadata.get("filename") or document.file_name or "imported.png"),
        metadata["params"],
        noise_index=metadata.get("noise_index"),
    )
    await status_message.delete()

    text = _import_summary(metadata, params)
    missing = await _checkpoint_missing_note(client, params.checkpoint)
    if missing:
        text += f"\n\n{missing}"
    await message.reply_text(text, reply_markup=_post_process_keyboard(result_id))


async def _checkpoint_missing_note(client: ComfyClient, checkpoint: str) -> str:
    """A warning line if the imported image's checkpoint isn't installed on
    this ComfyUI — worth saying up front, since the buttons would otherwise
    all look live and then fail at submit time on a model that isn't there.
    Silent (returns "") if ComfyUI can't be reached at all: that's a
    separate problem the buttons will report in their own way, and guessing
    "model missing" from it would be wrong."""
    try:
        available = await client.list_checkpoints()
    except (ComfyUIError, aiohttp.ClientError, TimeoutError, OSError):
        return ""
    if checkpoint in available:
        return ""
    return (
        f"⚠️ This ComfyUI doesn't have “{checkpoint}” installed — generation "
        "buttons will fail until it is."
    )


async def _import_without_metadata(
    message: Message,
    status_message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    data: bytes,
    chat_id: int,
) -> None:
    """A PNG file with no `comfytelegram` chunk: report whatever ComfyUI's
    own `prompt` chunk yields (see `png_metadata.summarize_graph`) and
    otherwise treat it the way `photo_message` treats an uploaded photo —
    run both analyzers and offer their prompts. Post-processing buttons
    are deliberately *not* offered: without a full `GenerationParams` there
    is nothing to rebuild a graph from."""
    settings: Settings = context.bot_data["settings"]
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]

    graph = extract_comfy_graph(data)
    if graph is not None:
        summary = summarize_graph(graph)
        await message.reply_text(_foreign_image_summary(summary))
        positive = summary.get("positive_prompt")
        if positive:
            checkpoint = await _resolve_checkpoint_or_default(
                message, chat_id, storage, client, context
            )
            if checkpoint is not None:
                await _send_derived_prompt(
                    message,
                    storage,
                    chat_id,
                    checkpoint,
                    "🧩 Prompt from the embedded workflow",
                    positive,
                    summary.get("negative_prompt", ""),
                )
            await status_message.delete()
            return

    checkpoint = await _resolve_checkpoint_or_default(message, chat_id, storage, client, context)
    if checkpoint is None:
        return
    await status_message.edit_text("Analyzing the image…")

    result = await _run_reporting_errors(
        status_message, "Analysis", "imported-image analyze", _analyze_both_deep(data, settings)
    )
    if result is None:
        return
    tags, caption = result
    await status_message.delete()
    await _send_tag_and_caption_prompts(
        message, storage, chat_id, checkpoint, "💬 Qwen-VL caption (deep)", tags, caption
    )


#: How long a metadata-bearing archive copy can take to pull back out of
#: ComfyUI and push to Telegram before we give up — an upscaled PNG can be
#: tens of megabytes, but an unbounded wait would leave the user staring at
#: a status message forever if the ComfyUI host has gone away.
ARCHIVE_SEND_TIMEOUT_SECONDS = 300


def _to_png(data: bytes) -> bytes:
    """`data` (any format Pillow reads) re-encoded as PNG, losslessly from
    whatever pixels it decodes to."""
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).save(buf, format="PNG")
    return buf.getvalue()


async def _send_archive_copy(
    message: Message,
    client: ComfyClient,
    bot: Bot,
    result_id: str,
    pending: dict[str, Any],
    full_params: GenerationParams,
) -> None:
    """Re-send a previously generated image as an uncompressed document, with
    its generation metadata embedded (see `png_metadata`).

    The copy has to come back out of *ComfyUI*, not from the stored Telegram
    `file_id`: that file_id points at whatever `_send_result_image` actually
    sent, which for anything under `TELEGRAM_PHOTO_SIZE_LIMIT` is the
    JPEG Telegram re-encoded the photo into — the PNG chunks are already
    gone from it. `pending["filename"]` is the name `SaveImage` wrote in
    ComfyUI's output directory, so `/view` still has the original bytes as
    long as that directory hasn't been cleaned out.

    Metadata gets re-embedded here rather than reused, because the file on
    ComfyUI's disk never had our chunk — `generation._tag_images` stamps
    the copy in memory on its way to Telegram, leaving the server's own
    file untouched. The seed is recovered from ComfyUI's `prompt` chunk on
    the fetched file, which is the only place it survives (see
    `png_metadata.extract_seed`).

    A `TELEGRAM_ONLY_FILENAME_PREFIX` row (an uploaded edit or an import)
    is the exception: ComfyUI never had that image, and the Telegram copy
    is the source of truth. It's converted to PNG if it isn't one (a photo
    upload arrives as JPEG) so the chunk has somewhere to live; the seed
    then only survives if the upload itself still carried our chunk.

    The copy gets the same keyboard as the image it came from, partly so
    it's workable on its own, mostly so `_result_id_from_message` can find
    the settings when an edit of *this* file is sent back as a reply to it.
    """
    status_message = await message.reply_text(
        "Fetching the original file…", disable_notification=True
    )

    async def _fetch_and_send() -> None:
        filename = pending["filename"]
        if filename.startswith(INPUT_DIR_FILENAME_PREFIX):
            data = await client.get_image_bytes(
                filename.removeprefix(INPUT_DIR_FILENAME_PREFIX), "", "input"
            )
            seed = None
            noise_index = pending.get("noise_index")
            filename = Path(filename).with_suffix(".png").name
        elif filename.startswith(TELEGRAM_ONLY_FILENAME_PREFIX):
            data = await _download_telegram_file(bot, pending["file_id"])
            if not is_png(data):
                data = await asyncio.to_thread(_to_png, data)
            own = extract_metadata(data)
            seed = own.get("seed") if own else None
            noise_index = pending.get("noise_index")
            if noise_index is None and own:
                noise_index = own.get("noise_index")
            filename = (
                Path(filename.removeprefix(TELEGRAM_ONLY_FILENAME_PREFIX)).with_suffix(".png").name
            )
        else:
            data = await client.get_image_bytes(filename, "", "output")
            graph = extract_comfy_graph(data)
            seed = extract_seed(graph) if graph else None
            noise_index = pending.get("noise_index")
        stamped = embed_metadata(
            data,
            build_metadata(
                params=pending["base_params"],
                kind="archive",
                filename=filename,
                seed=seed,
                noise_index=noise_index,
                checkpoint=full_params.checkpoint,
            ),
        )
        await message.reply_document(
            document=io.BytesIO(stamped),
            filename=filename,
            caption=(
                "Full-quality PNG — this is the copy to save. Its generation "
                "settings are stored inside the file, so sending it back to me "
                "as a file (not a photo) restores all its buttons. Edited it "
                "elsewhere? Send the edit as a reply to this message."
            ),
            reply_markup=_post_process_keyboard(result_id),
        )

    try:
        await asyncio.wait_for(_fetch_and_send(), timeout=ARCHIVE_SEND_TIMEOUT_SECONDS)
    except ComfyUIError:
        logger.warning("Archive copy unavailable for %s", pending["filename"], exc_info=True)
        await status_message.edit_text(
            "ComfyUI no longer has the original file for this image — its output "
            "directory has probably been cleaned since it was generated."
        )
        return
    except (TimeoutError, aiohttp.ClientError):
        logger.warning("Archive copy failed for %s", pending["filename"], exc_info=True)
        await status_message.edit_text(
            "Couldn't fetch the original file from ComfyUI — see the logs."
        )
        return
    await status_message.delete()


def _detail_prompt_readonly_info(live_profile: ModelProfile | None) -> dict[str, Any]:
    """Read-only reference info sent to the "✏️ Detail Prompt" webapp
    alongside the editable positive/negative/denoise fields — a single flat
    dict, since unlike the old per-image override this replaced, the run
    that follows is always `post_process(kind="hand_drawn")`'s
    `DrawnMaskHandDetailerParams` (see `DETAIL_PROMPT_CALLBACK_KIND`), not
    a choice made later. `sampler_name`/`scheduler` come straight from that
    dataclass's own class-level defaults — static, no profile override
    exists for either. `denoise`/`cfg`/`steps` are the exceptions: each is
    what this exact submission would actually run at (see
    `generation.post_process`'s `effective_denoise` for `denoise`, folded in
    ahead of a blank field; `cfg`/`steps` apply from the profile
    unconditionally, with no one-shot field of their own), which is the
    checkpoint's live `defaults.detailer_denoise`/`detailer_cfg`/
    `detailer_steps` when set, not always `DrawnMaskHandDetailerParams`' own
    hard-coded 0.5/5.0/25 — showing the stale hard-coded values here for a
    checkpoint like Banana Splitz XXL (cfg 4.0, not 5.0) would silently
    mislead what "leave it blank" actually produces. `live_profile` is the
    checkpoint's *current* profile (the same one the caller already resolved
    for the tile-ControlNet checkbox), not whatever's frozen into the
    image's own `full_params`."""
    params = DrawnMaskHandDetailerParams()
    defaults = live_profile.defaults if live_profile is not None else None
    denoise = (
        defaults.detailer_denoise
        if defaults and defaults.detailer_denoise is not None
        else params.denoise
    )
    cfg = defaults.detailer_cfg if defaults and defaults.detailer_cfg is not None else params.cfg
    steps = (
        defaults.detailer_steps
        if defaults and defaults.detailer_steps is not None
        else params.steps
    )
    return {
        "steps": steps,
        "cfg": cfg,
        "sampler_name": params.sampler_name,
        "scheduler": params.scheduler,
        "denoise": denoise,
    }


async def _open_mask_editor(
    query: Any,
    context: ContextTypes.DEFAULT_TYPE,
    *,
    pending: dict[str, Any],
    full_params: GenerationParams,
    result_id: str,
    job_kind: str,
    user_id: int | None,
    meta_overrides: dict[str, Any] | None = None,
    initial_mask_for: Callable[[bytes], Awaitable[bytes]] | None = None,
) -> None:
    """Upload `pending`'s image to inpaint_relay as a `job_kind` job
    ("hand"/"fix"/"detail", see `_DRAWN_MASK_KINDS`) and reply with the
    button that opens the mask editor on it — "🖌️ Draw Mask"/"🩹 Fix
    Artifact"/"✏️ Detail Prompt" (`postprocess_callback`), and
    "🎭 Region LoRAs" picking one region (`region_lora_callback`), which
    also passes `meta_overrides` (merged over the job meta built here — its
    region prompt instead of the image's) and `initial_mask_for`: given the
    source image's bytes, the mask the editor should open with already
    drawn (`_relay_create_job`'s `initial_mask`). "🎨 Paint Regions" uses
    both too, with `job_kind=PAINT_REGIONS_JOB_KIND`: its whole meta comes
    from `meta_overrides` (`_paint_regions_meta`). "🎨 Paint a region"
    Kontext (`job_kind=KONTEXT_JOB_KIND`) passes `meta_overrides=
    {"mode": "mask_prompt"}` — the "✏️ Detail Prompt" editor reused as-is,
    its positive field carrying the edit instruction alongside the mask
    (`_process_one_inpaint_job`); the negative/denoise fields go unused."""
    settings: Settings = context.bot_data["settings"]
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]
    # DETAIL_PROMPT_CALLBACK_KIND is the one caller that wants the
    # editor's prompt fields too (`Job.mode="mask_prompt"` — see
    # `_relay_create_job`); HAND_DRAW_CALLBACK_KIND draws a plain mask
    # (`Job.mode` defaults to "mask" whenever `meta` omits it) but still
    # gets a `meta` dict, for the "Disable LoRAs" checkbox below — only
    # FIX_DRAW_CALLBACK_KIND starts at `meta=None` (until a
    # `segmentation` entry gets added below, if any), since
    # detailer_disable_lora isn't live-refreshed for "fix_drawn" either
    # (see generation.py's `_DETAILER_TUNABLE_KINDS`) and there's no
    # tile-ControlNet checkbox for it. The prompt fields pre-fill with
    # this image's prompt as typed (`_detail_prompt_prefill`) — the usual reason to open this is
    # to cut most of a scene-wide prompt down to what the marked region
    # actually needs, not type one from scratch — but nothing about them
    # is saved anywhere once the editor closes (see
    # `DETAIL_PROMPT_CALLBACK_KIND`'s docstring). Both checkboxes'
    # availability/starting state come off the checkpoint's *current*
    # profile (not `full_params`' own frozen values, which could be
    # stale for an image generated before a profile edit) — same "live,
    # not frozen" reasoning `generation._refresh_detail_prompt_tile_controlnet`/
    # `_refresh_detailer_tunables` apply on the way back in.
    meta = None
    if job_kind in ("hand", "detail"):
        live_profile = resolve_profile(full_params.checkpoint, context.bot_data["profiles"])
        meta = {
            "detailer_disable_lora_available": bool(full_params.loras),
            "detailer_disable_lora_default": bool(
                live_profile and live_profile.defaults.detailer_disable_lora
            ),
        }
        if job_kind == "detail":
            meta.update(
                {
                    "mode": "mask_prompt",
                    **_detail_prompt_prefill(full_params, _artist_underscores(live_profile)),
                    "readonly": _detail_prompt_readonly_info(live_profile),
                    "tile_controlnet_available": bool(
                        live_profile and live_profile.tile_controlnet
                    ),
                    "tile_controlnet_default": bool(
                        live_profile and live_profile.detail_prompt_tile_controlnet
                    ),
                    # For the editor's `$name` autocomplete — the same
                    # characters/favorites `_expand_detail_prompt_references`
                    # will look the submission up against.
                    "references": reference_suggestions(
                        storage.list_characters(pending["chat_id"]),
                        storage.list_favorites(user_id) if user_id is not None else [],
                    ),
                    # `<lora:…>` autocomplete — the live profile's
                    # LoRAs, the same list `post_process` resolves the
                    # submitted tags against — plus what the image was
                    # actually made with, shown read-only, since typed
                    # tags add to those unless "Disable LoRAs" is on.
                    "loras": lora_suggestions(live_profile),
                    "active_loras": [
                        {
                            "name": lora.name,
                            "strength_model": lora.strength_model,
                            "strength_clip": lora.strength_clip,
                        }
                        for lora in full_params.loras
                    ],
                }
            )
    # Uploading a large source image to a remote relay host can take a
    # few seconds, with nothing on screen to show for it in the
    # meantime — long enough that a user unsure whether their tap
    # registered taps "Draw Mask" again. `uploads_in_progress` (checked
    # and set synchronously, no `await` in between, so two concurrently
    # scheduled taps on the same result_id can't both pass the check)
    # turns a repeat tap into a no-op reply instead of a second relay
    # job/editor button; `status_message`, sent before the upload even
    # starts, is the actual "yes, this registered" feedback.
    uploads_in_progress: set[str] = context.bot_data.setdefault(
        "inpaint_uploads_in_progress", set()
    )
    if result_id in uploads_in_progress:
        await query.message.reply_text(
            "Still uploading that image to the mask editor — hang tight."
        )
        return
    uploads_in_progress.add(result_id)
    try:
        status_message = await query.message.reply_text(
            "Uploading image to the mask editor…", disable_notification=True
        )
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(query.message),
        )
        if meta_overrides:
            meta = {**(meta or {}), **meta_overrides}
        segmentation = _segmentation_meta(settings, source_bytes)
        if segmentation is not None:
            meta = {**(meta or {}), "segmentation": segmentation}
        initial_mask = None
        if initial_mask_for is not None:
            await status_message.edit_text("Finding the characters…")
            initial_mask = await initial_mask_for(source_bytes)
            await status_message.edit_text("Uploading image to the mask editor…")
        try:
            token = await _relay_create_job(
                settings, source_bytes, meta=meta, initial_mask=initial_mask
            )
        except Exception:
            logger.exception("Failed to create inpaint_relay job")
            await status_message.edit_text(
                "Couldn't reach the mask editor server — try again later."
            )
            return
        storage.store_inpaint_job(
            token,
            result_id,
            pending["chat_id"],
            query.message.message_thread_id,
            kind=job_kind,
            editor_message_id=status_message.message_id,
        )
        if segmentation is not None:
            # Held in bot_data so the task isn't garbage-collected
            # mid-flight; it removes itself when done.
            background: set[asyncio.Task] = context.bot_data.setdefault("background_tasks", set())
            task = asyncio.create_task(_relay_upload_embedding(settings, token, source_bytes))
            background.add(task)
            task.add_done_callback(background.discard)
        if job_kind == PAINT_REGIONS_JOB_KIND:
            editor_prompt = (
                "Paint one character plus roughly their half, describe both regions, "
                "then tap Done in the editor:"
            )
        elif job_kind == "detail":
            editor_prompt = (
                "Draw over the region to detail, describe what should be there, then "
                "tap Done in the editor:"
            )
        elif job_kind == KONTEXT_JOB_KIND:
            editor_prompt = (
                "Paint the area to change, write the change in the editor's "
                '"Positive" field, then tap Done:'
            )
        else:
            editor_prompt = "Draw over the area to fix, then tap Done in the editor:"
        await status_message.edit_text(
            editor_prompt,
            reply_markup=InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "🎨 Open mask editor",
                            web_app=WebAppInfo(url=f"{settings.inpaint_relay_url}/jobs/{token}"),
                            style=KeyboardButtonStyle.SUCCESS,
                        )
                    ]
                ]
            ),
        )
    finally:
        uploads_in_progress.discard(result_id)


async def postprocess_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `pp:<kind>:<result_id>` tap from `_post_process_keyboard`:
    `kind` is `"analyze_only"` (run *both* analyzers — WD14 tags and
    Qwen-VL caption — and reply with both, no generation, no
    `prompt_style` dispatch; see `ANALYZE_ONLY_CALLBACK_KIND`),
    `"show_prompt"` (reply with the exact positive/negative prompt this
    image was built from, no download or generation and no tag check — see
    `SHOW_PROMPT_CALLBACK_KIND` — followed by a second reply with just what
    the user actually typed, stripped of the profile's prompt prefixes and
    any active character's saved prompt — see
    `GenerationParams.raw_positive_prompt`/`_resolve_effective_prompt` —
    or a "not available" note for a pending_result row stored before that
    field existed. That second reply is plain, label-free text — see
    `_raw_prompt_copy_text` — plus, when it's short enough for Telegram's
    `MAX_COPY_TEXT` cap, a "📋 Copy" button (same gating as
    `_generate_from_prompt_keyboard`'s), so it's reusable as a whole
    without hand-editing out "Positive:"/"Negative:" labels first),
    `"analyze_prompt"` (a `/tagcheck`-style
    tag-health check on that same prompt instead, if this image's
    checkpoint profile is tag-trained and tag data is imported — see
    `ANALYZE_PROMPT_CALLBACK_KIND`), or
    `"upscale"`/`"homogenize"`/`"face"`/`"hand"` (download the source image
    and run that post-processing stage on it). A bare `"upscale"` tap
    doesn't upscale immediately either — it first replies with
    `_upscale_mode_keyboard`'s "use defaults or customize?" choice (showing
    the checkpoint's live `resolve_live_upscale_defaults` numbers), since
    `tile_controlnet_strength`/`upscale_denoise` are tuning knobs worth
    overriding per image sometimes, unlike everything else post-processing
    inherits from the original generation. `UPSCALE_DEFAULTS_CALLBACK_KIND`
    is translated back to plain `"upscale"` right before the block below, so
    it takes the exact path a bare tap used to; `UPSCALE_CUSTOM_CALLBACK_KIND`
    instead sets the `awaiting_upscale_custom` flag and asks for a
    "<denoise> <tile strength>" follow-up message
    (`_consume_awaiting_upscale_custom`), which runs the upscale itself with
    those as a one-shot override — never saved, unlike a profile's own
    defaults. `UPSCALE_PROMPT_CALLBACK_KIND` sits on its own keyboard row and
    sets the matching `awaiting_upscale_prompt` flag instead: it first replies
    with a copiable copy of the prompt — the image's *raw* positive/negative
    (what the user typed, via `_raw_prompt_copy_text`; the effective one only
    as a fallback for rows without raw fields), plus a
    "📋 Copy" button where Telegram's `MAX_COPY_TEXT` cap allows), then
    `_consume_awaiting_upscale_prompt` takes the next message as a
    replacement for it — a whole prompt, split for a `---` negative block the
    same way a generation prompt is, so the copy round-trips back in as-is,
    and `_build_upscale_prompt` re-folds the profile prefixes, character
    prompt and trigger words around it (`_upscale_prompt_is_raw` decides both
    which copy goes out and whether the replacement is rebuilt, so the two
    always agree).
    `-` means "keep the original". The already-large-image gate applies either way: a fresh
    `"upscale"` tap (post-choice) on an image already at or beyond
    `UPSCALE_CONFIRM_THRESHOLD_PX` doesn't upscale immediately either — it
    downloads just far enough to measure the image, then replies with a
    "this is already large — continue?" prompt (`_upscale_confirm_keyboard`)
    instead, which comes back as either `UPSCALE_CONFIRM_CALLBACK_KIND`
    (proceed) or `UPSCALE_CANCEL_CALLBACK_KIND` (abort);
    `_run_upscale_with_overrides`, the shared tail of both typed-override
    paths, runs the exact same check, stashing the overrides in `chat_data`'s
    `awaiting_upscale_custom_confirm` (keyed by result_id, since
    `UPSCALE_CONFIRM_CALLBACK_KIND`'s callback_data has no room for the id
    plus four values) so a confirmed "✅ Upscale anyway" still applies them
    instead of silently falling back to profile defaults — `"homogenize"` has
    no such gate, since it never changes the image's pixel dimensions (see
    `generation.post_process`'s `TiledRefineParams` branch). A `"face"`/`"hand"` result whose
    detector found nothing to refine (`GeneratedImage.unchanged`, see
    `post_process`) isn't sent or stored at all — it's pixel-identical to
    what's already on screen, so re-posting it would just be noise — a
    "⚠️ No face/hand detected" text reply stands in for it instead. `"hand"`
    itself doesn't post-process immediately — the YOLO bbox detector behind
    it often can't find a hand at all, so it instead replies with
    `_hand_mode_keyboard`'s auto/manual choice: `HAND_AUTO_CALLBACK_KIND`
    (translated back to `"hand"` right before the block above, so it takes
    the same path a direct `"hand"` tap used to) or `HAND_MANUAL_CALLBACK_KIND`
    (downloads the source, overlays a tap grid via `_draw_hand_point_grid`,
    and replies with it plus `_hand_point_keyboard` — a grid-cell tap is
    handled by the separate `hand_point_callback`, not this function, since
    it needs a row/col in its callback_data). `HAND_REDO_CALLBACK_KIND`
    ("🔁 Redo (same mask)", attached to every hand-drawn-mask result) skips
    the WebApp editor entirely and re-runs `post_process(kind="hand_drawn")`
    against the exact same source image and mask stored in `storage.py`'s
    `inpaint_redo` — a fresh call gets a fresh seed automatically (see
    `DrawnMaskHandDetailerParams.seed`'s default), so a bad detailer result
    doesn't require redrawing the whole mask just to try again. Alerts
    instead if `result_id` has expired (see `PENDING_RESULT_TTL_SECONDS`).
    `FIX_DRAW_CALLBACK_KIND`/`FIX_REDO_CALLBACK_KIND` ("🩹 Fix Artifact")
    mirror `HAND_DRAW_CALLBACK_KIND`/`HAND_REDO_CALLBACK_KIND` exactly, just
    for `post_process(kind="fix_drawn")` (general-purpose artifact removal)
    instead of a hand — see `_DRAWN_MASK_KINDS`. `SWITCH_MODEL_CALLBACK_KIND`
    ("🔀 Switch Model") doesn't post-process either — it replies with a
    checkpoint picker (same list/labeling `/model` itself uses); picking one
    is handled by `switch_model_pick_callback`, not this function, for the
    same "needs its own callback_data shape" reason `HAND_MANUAL_CALLBACK_KIND`'s
    grid does. `LORA_SWITCH_CALLBACK_KIND` ("🎛 LoRAs") replies with an on/off
    toggle screen for *this image's own current checkpoint*'s LoRAs (see that
    constant's own docstring for why it's a lightweight standalone screen
    rather than the full `/lora` menu); toggle/apply taps are handled by
    `switch_loras_callback`, its own dedicated callback. A `"remove_bg"` tap
    (`BG_REMOVE_CALLBACK_KIND`) runs the BiRefNet cutout immediately,
    gated on the model being staged (`_bg_removal_model_state`); an
    `"outline"` tap first checks the image has alpha (`_has_alpha`, with a
    "run ✂️ Remove BG first" hint if not) and then replies with
    `_outline_width_keyboard`'s Thin/Medium/Thick choice, whose three
    `OUTLINE_WIDTH_CALLBACK_KINDS` taps run the outline pass. Both kinds
    send the transparent-PNG + sticker-preview pair
    (`_run_cutout_and_send`/`_send_cutout_pair`). A `"crop"` tap
    (`CROP_CALLBACK_KIND`) is alpha-gated the same way and then crops the
    transparent margin locally — no ComfyUI graph, so it goes through
    `_run_crop_and_send`, which shares `_send_cutout_pair` with the other
    two."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, POSTPROCESS_CALLBACK_PREFIX, 3)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    kind, result_id = parts[1], parts[2]
    if kind not in POSTPROCESS_CALLBACK_KINDS:
        # a button from an older build of this bot — without this it would
        # fall through to the generic tail and run through post_process()
        # as an unknown kind, ending in a misleading red failure
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    await query.answer()
    client: ComfyClient = context.bot_data["comfy_client"]
    full_params = _deserialize_generation_params(pending["base_params"])

    if kind in (MORE_CALLBACK_KIND, BACK_CALLBACK_KIND):
        await _show_keyboard_page(query, result_id, 2 if kind == MORE_CALLBACK_KIND else 1)
        return

    if kind == REGION_LORAS_CALLBACK_KIND:
        editor_available = bool(settings.inpaint_relay_url)
        await query.message.reply_text(
            (
                "Pick a region: the editor opens with that character masked and the "
                "region's prompt and LoRA filled in — fix the mask if it's off (where "
                "the characters touch, mostly), then Done. Or run them all without "
                "checking."
                if editor_available
                else "Apply every region's LoRA (no mask editor configured to check them)."
            ),
            reply_markup=_region_lora_keyboard(
                result_id, full_params, editor_available=editor_available
            ),
        )
        return

    if kind == ARCHIVE_CALLBACK_KIND:
        await _send_archive_copy(
            query.message, client, context.bot, result_id, pending, full_params
        )
        return

    if kind == SHOW_PROMPT_CALLBACK_KIND:
        negative = full_params.negative_prompt or "(none)"
        regions = "".join(
            f"\n\n[{region.label}]:\n{region.prompt}" for region in full_params.regions
        )
        # Which `<ra>` picked whom: the tag is gone from the stored prompt, so
        # without this an archived image's artist is only guessable from the
        # tag itself sitting in the middle of the positive prompt.
        artists = (
            f"\n\nArtist{'s' if len(full_params.random_artists) > 1 else ''}: "
            + ", ".join(full_params.random_artists)
            if full_params.random_artists
            else ""
        )
        await query.message.reply_text(
            f"Positive:\n{full_params.positive_prompt}{regions}{artists}\n\nNegative:\n{negative}"
        )
        if full_params.raw_positive_prompt or full_params.raw_negative_prompt:
            copy_text = _raw_prompt_copy_text(
                full_params.raw_positive_prompt, full_params.raw_negative_prompt
            )
            keyboard = None
            if len(copy_text) <= InlineKeyboardButtonLimit.MAX_COPY_TEXT:
                keyboard = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("📋 Copy", copy_text=CopyTextButton(copy_text))]]
                )
            await query.message.reply_text(f"As typed:\n\n{copy_text}", reply_markup=keyboard)
        else:
            await query.message.reply_text(
                "As typed (no profile/character prompt): not available — this image "
                "was generated before this existed."
            )
        return

    if kind == ANALYZE_PROMPT_CALLBACK_KIND:
        tags_db: TagDatabase = context.bot_data["tags_db"]
        profiles: list[ModelProfile] = context.bot_data["profiles"]
        profile = resolve_profile(full_params.checkpoint, profiles)
        # Tag-health only makes sense for comma-separated booru tags, not a
        # natural-language caption — gated on prompt_style, same as
        # `_analyze_both`'s own tags-vs-caption pairing.
        if profile is None or profile.prompt_style != "tags" or not any(tags_db.stats().values()):
            await query.message.reply_text(
                "No tag check available for this image — its checkpoint isn't "
                "tag-trained, or no tag data has been imported yet."
            )
            return
        sources, _ = _resolve_tag_sources("", full_params.checkpoint, profiles)
        report = ["🔎 Tag check (positive):"]
        report.extend(_tagcheck_lines(full_params.positive_prompt, sources, tags_db, settings))
        if full_params.negative_prompt:
            report.append("")
            report.append("🔎 Tag check (negative):")
            report.extend(_tagcheck_lines(full_params.negative_prompt, sources, tags_db, settings))
        await query.message.reply_text("\n".join(report))
        return

    if kind == ANALYZE_ONLY_CALLBACK_KIND:
        status_message = await start_reply_status(
            context.bot_data, query.message, "Analyzing image…"
        )
        checkpoint = full_params.checkpoint
        chat_id = pending["chat_id"]

        async def _download_and_analyze_both() -> tuple[str | None, tuple[str, str] | None]:
            source_bytes = await _fetch_source_image(
                client,
                context.bot,
                pending["filename"],
                pending["file_id"],
                on_fallback=_source_fallback_notifier(query.message),
            )
            return await _analyze_both(source_bytes, settings)

        result = await _run_reporting_errors(
            status_message, "Analysis", "analyze-only", _download_and_analyze_both()
        )
        if result is None:
            return
        tags, caption = result
        await status_message.delete()
        await _send_tag_and_caption_prompts(
            query.message, storage, chat_id, checkpoint, "💬 Qwen-VL caption", tags, caption
        )
        return

    if kind == DEEP_ANALYZE_CALLBACK_KIND:
        status_message = await start_reply_status(
            context.bot_data, query.message, "Deep analyzing image…"
        )
        checkpoint = full_params.checkpoint
        chat_id = pending["chat_id"]

        async def _download_and_analyze_deep() -> tuple[str, str]:
            source_bytes = await _fetch_source_image(
                client,
                context.bot,
                pending["filename"],
                pending["file_id"],
                on_fallback=_source_fallback_notifier(query.message),
            )
            return await analyze_caption_deep(source_bytes, settings)

        caption = await _run_reporting_errors(
            status_message, "Deep analysis", "deep-analyze", _download_and_analyze_deep()
        )
        if caption is None:
            return
        caption_positive, caption_negative = caption
        await status_message.delete()

        await _send_derived_prompt(
            query.message,
            storage,
            chat_id,
            checkpoint,
            "🔎 Deep caption",
            caption_positive,
            caption_negative,
        )
        return

    if kind == UPSCALE_CANCEL_CALLBACK_KIND:
        pop_pending(context.chat_data, "awaiting_upscale_custom_confirm", query.message)
        await edit_message_text_safely(query, "Upscale cancelled.", InlineKeyboardMarkup([]))
        return

    if kind == SWITCH_MODEL_CALLBACK_KIND:
        try:
            checkpoints = await client.list_checkpoints()
        except (ComfyUIError, OSError) as exc:
            logger.exception("Failed to list checkpoints for Switch Model")
            await query.message.reply_text(f"Couldn't reach ComfyUI: {exc}")
            return
        if not checkpoints:
            await query.message.reply_text("ComfyUI reports no checkpoints installed.")
            return
        # Same shared list `/model` itself uses (`model_command`/
        # `model_callback`) — a picker index is only ever resolved against
        # whichever list is freshest, so a concurrent `/model` tap in another
        # chat can make this one stale; `switch_model_pick_callback` reports
        # that the same way `model_callback` does rather than resolving
        # against a possibly-outdated snapshot.
        context.bot_data["available_checkpoints"] = checkpoints
        profiles: list[ModelProfile] = context.bot_data["profiles"]
        labels = _checkpoint_labels(checkpoints, profiles)
        buttons = [
            [
                InlineKeyboardButton(
                    label, callback_data=f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}{result_id}:{i}"
                )
            ]
            for i, label in enumerate(labels)
        ]
        buttons.append(
            [
                InlineKeyboardButton(
                    "✖ Cancel",
                    callback_data=f"{SWITCH_MODEL_PICK_CALLBACK_PREFIX}{result_id}:close",
                )
            ]
        )
        await query.message.reply_text(
            "Choose a model — this image's post-processing (and "
            '"🔁 Generate Again") will use it from here on:',
            reply_markup=InlineKeyboardMarkup(buttons),
        )
        return

    if kind == LORA_SWITCH_CALLBACK_KIND:
        profiles: list[ModelProfile] = context.bot_data["profiles"]
        profile = resolve_profile(full_params.checkpoint, profiles)
        if profile is None or not profile.loras:
            await query.message.reply_text(
                "This checkpoint has no LoRAs configured — add them to its entry in "
                "model_profiles/*.json first."
            )
            return
        active_names = {lora.name for lora in full_params.loras}
        mask = sum(1 << i for i, lora in enumerate(profile.loras) if lora.name in active_names)
        await query.message.reply_text(
            f"🎛 LoRAs for {profile.display_name} — tap to toggle, then Apply:",
            reply_markup=_lora_switch_keyboard(result_id, profile.loras, mask),
        )
        return

    if kind == "hand":
        await query.message.reply_text(
            "Auto-detect usually finds it, but you can mark the hand yourself if it keeps missing:",
            reply_markup=_hand_mode_keyboard(result_id, settings),
        )
        return

    if kind == "upscale":
        # Clears any stale "⚙️ Customize"/"✏️ Prompt" text-entry flag —
        # reached either from a fresh tap (nothing pending, a harmless
        # no-op), from those prompts' own "↩ Cancel" button (re-tapping this
        # same result_id, so no notice needed), or from an "🔍 Upscale 4x"
        # tap on a *different* image while another image's entry was still
        # pending — that last case gets an explicit heads-up, since dropping
        # it with no notice could leave the user typing an override for an
        # image that already stopped listening for it. The half-finished
        # "already large — continue?" stash is cleared by the same tap: an
        # override typed for an abandoned confirmation must not resurface on
        # a later, unrelated upscale of the same image.
        pop_pending(context.chat_data, "awaiting_upscale_custom_confirm", query.message)
        stale_result_id = pop_pending(context.chat_data, "awaiting_upscale_custom", query.message)
        stale_prompt_entry = pop_pending(
            context.chat_data, "awaiting_upscale_prompt", query.message
        )
        stale_prompt_id = stale_prompt_entry[0] if stale_prompt_entry else None
        if (stale_result_id is not None and stale_result_id != result_id) or (
            stale_prompt_id is not None and stale_prompt_id != result_id
        ):
            await query.message.reply_text(
                "Cancelled the pending “⚙️ Customize”/“✏️ Prompt” request for the other image."
            )
        profiles: list[ModelProfile] = context.bot_data["profiles"]
        tile_strength, denoise = resolve_live_upscale_defaults(full_params.checkpoint, profiles)
        await query.message.reply_text(
            f"🔍 Upscale 4x — current profile defaults: denoise {denoise:g}, "
            f"tile ControlNet strength {tile_strength:g}.",
            reply_markup=_upscale_mode_keyboard(result_id),
        )
        return

    if kind == UPSCALE_CUSTOM_CALLBACK_KIND:
        # Only one upscale override entry at a time — arming the numbers
        # entry retires any "✏️ Prompt" entry, and any override left over from
        # an abandoned "already large — continue?" confirmation, for the same
        # or another image.
        pop_pending(context.chat_data, "awaiting_upscale_prompt", query.message)
        pop_pending(context.chat_data, "awaiting_upscale_custom_confirm", query.message)
        set_pending(context.chat_data, "awaiting_upscale_custom", query.message, result_id)
        anchor = _dialog_reply_anchor(query.message)
        await _delete_messages(context.bot, query.message.chat_id, [query.message.message_id])
        await anchor.reply_text(
            "Send the denoise and tile ControlNet strength to use for this "
            "upscale, e.g. `0.35 0.3` (denoise, then tile strength — send `-` "
            "for either one to keep it at its live default).",
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton("↩ Cancel", callback_data=f"pp:upscale:{result_id}")]]
            ),
        )
        return

    if kind == UPSCALE_PROMPT_CALLBACK_KIND:
        pop_pending(context.chat_data, "awaiting_upscale_custom", query.message)
        pop_pending(context.chat_data, "awaiting_upscale_custom_confirm", query.message)
        set_pending(
            context.chat_data,
            "awaiting_upscale_prompt",
            query.message,
            (result_id, time.time()),
        )
        anchor = _dialog_reply_anchor(query.message)
        await _delete_messages(context.bot, query.message.chat_id, [query.message.message_id])
        await anchor.reply_text(
            "This upscale runs with the prompt the image was generated with. "
            "Send a prompt to use instead, for this one image (`-` keeps the "
            "original, a `---` line starts a negative). Here's the prompt as "
            "you typed it — copy it, edit, send it back.",
            reply_markup=InlineKeyboardMarkup(
                [[InlineKeyboardButton("↩ Cancel", callback_data=f"pp:upscale:{result_id}")]]
            ),
        )
        # Second reply is the prompt alone, label-free, so grabbing the whole
        # thing (via "📋 Copy" where Telegram's 256-char `copy_text` cap
        # allows, or by selecting the message text) pastes straight back in
        # as a replacement — same shape as "🐛 Show Prompt"'s "as typed"
        # reply: the raw prompt the user typed, not the effective one with the
        # profile prefixes, the character prompt and the LoRA trigger words
        # folded in (`_upscale_prompt_is_raw` says when that's available;
        # regional rows and rows predating the raw fields get the built prompt
        # instead). What runs is still the full prompt — `_build_upscale_prompt`
        # folds those additions back in on the way through, the same way
        # "✏️ Detail Prompt" re-applies them. An image
        # with no prompt to show (imported, or a hand-edited one whose
        # metadata is gone) has nothing to copy, and Telegram rejects an empty
        # message outright — say so instead, same guard "🐛 Show Prompt" has.
        if _upscale_prompt_is_raw(full_params):
            current = _raw_prompt_copy_text(
                full_params.raw_positive_prompt, full_params.raw_negative_prompt
            )
        else:
            current = _raw_prompt_copy_text(
                full_params.positive_prompt, full_params.negative_prompt
            )
        if not current:
            await anchor.reply_text(
                "This image has no prompt to show — send the prompt the upscale should use."
            )
            return
        copy_keyboard = None
        if len(current) <= InlineKeyboardButtonLimit.MAX_COPY_TEXT:
            copy_keyboard = InlineKeyboardMarkup(
                [[InlineKeyboardButton("📋 Copy", copy_text=CopyTextButton(current))]]
            )
        await anchor.reply_text(current, reply_markup=copy_keyboard)
        return

    if kind in (KONTEXT_REDO_CALLBACK_KIND, KONTEXT_REDO_NEW_CALLBACK_KIND):
        redo = storage.get_kontext_redo(result_id)
        if redo is None:
            await query.message.reply_text(
                "That Kontext edit has expired — start a new one with 🪄 Kontext Edit."
            )
            return
        if kind == KONTEXT_REDO_NEW_CALLBACK_KIND:
            await _ask_kontext_instruction(
                query.message,
                context,
                result_id,
                from_original=True,
                previous=redo["instruction"],
                mask_png=redo.get("mask_png"),
            )
            return
        await _run_kontext_and_send(
            query.message,
            context,
            pending["chat_id"],
            redo["source_file_id"],
            redo["source_filename"],
            full_params,
            redo["instruction"],
            mask_png=redo.get("mask_png"),
        )
        return

    if kind == KONTEXT_CALLBACK_KIND:
        await query.message.reply_text(
            "🪄 Kontext Edit — change the whole image, or only a painted area?",
            reply_markup=_kontext_mode_keyboard(
                result_id, allow_painted=bool(settings.inpaint_relay_url)
            ),
        )
        return

    if kind == KONTEXT_WHOLE_CALLBACK_KIND:
        await _ask_kontext_instruction(query.message, context, result_id, from_original=False)
        return

    if kind == KONTEXT_PAINT_CALLBACK_KIND:
        if not settings.inpaint_relay_url:
            await query.message.reply_text("Mask drawing isn't configured on this bot.")
            return
        await _open_mask_editor(
            query,
            context,
            pending=pending,
            full_params=full_params,
            result_id=result_id,
            job_kind=KONTEXT_JOB_KIND,
            user_id=user_id,
            # Reuse the "✏️ Detail Prompt" editor as-is (`Job.mode=
            # "mask_prompt"`, see inpaint_relay/server.py) — its positive
            # field is the Kontext instruction, submitted with the mask in
            # one Done tap; the negative/denoise fields ride along unused
            # (`_process_one_inpaint_job` reads only `positive`), which is
            # the trade for not forking a new editor mode.
            meta_overrides={"mode": "mask_prompt"},
        )
        return

    if kind == BG_REMOVE_CALLBACK_KIND:
        state = await _bg_removal_model_state(client)
        if state == _BG_REMOVAL_UNSTAGED:
            await query.message.reply_text(
                "✂️ Remove BG needs the BiRefNet background-removal model, "
                "and it isn't staged on the ComfyUI side yet — drop "
                "`birefnet.safetensors` (huggingface.co/Comfy-Org/BiRefNet) "
                "into `ComfyUI/models/background_removal/` and tap again."
            )
            return
        if state == _BG_REMOVAL_NODE_MISSING:
            await query.message.reply_text(
                "✂️ Remove BG needs ComfyUI's own background-removal nodes "
                "(`LoadBackgroundRemovalModel`), and this ComfyUI doesn't "
                "have them at all — staging the model won't help, updating "
                "ComfyUI will."
            )
            return
        await _run_cutout_and_send(query, context, pending, full_params, result_id, None)
        return

    if kind == OUTLINE_CALLBACK_KIND:
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(query.message),
        )
        if not await asyncio.to_thread(_has_alpha, source_bytes):
            await query.message.reply_text(
                "⭕ Outline works on the transparency itself, and this image "
                "has none — run ✂️ Remove BG first and tap Outline on its "
                "result."
            )
            return
        await query.message.reply_text(
            "⭕ Outline — draw a white die-cut outline around the transparent "
            "subject. How wide should it be?",
            reply_markup=_outline_width_keyboard(result_id),
        )
        return

    if kind in OUTLINE_WIDTH_CALLBACK_KINDS:
        await _run_cutout_and_send(
            query,
            context,
            pending,
            full_params,
            result_id,
            OUTLINE_WIDTH_CALLBACK_KINDS[kind][0],
        )
        return

    if kind == CROP_CALLBACK_KIND:
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(query.message),
        )
        if not await asyncio.to_thread(_has_alpha, source_bytes):
            await query.message.reply_text(
                "🔲 Crop trims the transparent space around a subject, and this "
                "image has none — run ✂️ Remove BG first and tap Crop on its "
                "result."
            )
            return
        await _run_crop_and_send(query, context, pending, full_params, source_bytes)
        return

    if kind == HAND_MANUAL_CALLBACK_KIND:
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(query.message),
        )
        gridded = await asyncio.to_thread(_draw_hand_point_grid, source_bytes)
        await query.message.reply_photo(
            photo=io.BytesIO(gridded),
            caption="Tap the cell over the hand:",
            reply_markup=_hand_point_keyboard(result_id),
        )
        return

    if kind == POSE_STRENGTH_CALLBACK_KIND:
        current = full_params.pose_controlnet_strength
        await query.message.reply_text(
            f"🦴 Render this image again with other pose strengths (now {current:g}) — "
            "same seed, so only the pose's hold changes. Tick one or more, then ▶ Send; "
            "each becomes its own image. New images keep the chat's "
            "strength — set that with /pose → 🎚 Strength.",
            reply_markup=_pose_strength_keyboard(result_id, current),
        )
        return

    if kind == COPY_POSE_CALLBACK_KIND:
        if not _pose_detection_available(settings):
            await query.message.reply_text(_POSE_DETECTION_UNAVAILABLE)
            return
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(query.message),
        )
        await _set_pose_from_image(
            query.message, context, pending["chat_id"], source_bytes, pending["file_id"]
        )
        return

    if kind == PAINT_REGIONS_CALLBACK_KIND:
        if not settings.inpaint_relay_url:
            await query.message.reply_text("Mask drawing isn't configured on this bot.")
            return
        first_region = full_params.regions[0] if full_params.regions else None

        async def _starting_mask(source_bytes: bytes) -> bytes:
            return await asyncio.to_thread(_paint_regions_initial_mask, source_bytes, first_region)

        await _open_mask_editor(
            query,
            context,
            pending=pending,
            full_params=full_params,
            result_id=result_id,
            job_kind=PAINT_REGIONS_JOB_KIND,
            user_id=user_id,
            meta_overrides=_paint_regions_meta(
                full_params, storage, pending["chat_id"], user_id, context.bot_data["profiles"]
            ),
            initial_mask_for=_starting_mask,
        )
        return

    if kind in (HAND_DRAW_CALLBACK_KIND, FIX_DRAW_CALLBACK_KIND, DETAIL_PROMPT_CALLBACK_KIND):
        if not settings.inpaint_relay_url:
            await query.message.reply_text("Mask drawing isn't configured on this bot.")
            return
        if kind == HAND_DRAW_CALLBACK_KIND:
            job_kind = "hand"
        elif kind == FIX_DRAW_CALLBACK_KIND:
            job_kind = "fix"
        else:
            job_kind = "detail"
        await _open_mask_editor(
            query,
            context,
            pending=pending,
            full_params=full_params,
            result_id=result_id,
            job_kind=job_kind,
            user_id=user_id,
        )
        return

    if kind in (
        HAND_REDO_CALLBACK_KIND,
        FIX_REDO_CALLBACK_KIND,
        DETAIL_REDO_CALLBACK_KIND,
        HAND_REDO4_CALLBACK_KIND,
        FIX_REDO4_CALLBACK_KIND,
        DETAIL_REDO4_CALLBACK_KIND,
    ):
        is_redo4 = kind in (
            HAND_REDO4_CALLBACK_KIND,
            FIX_REDO4_CALLBACK_KIND,
            DETAIL_REDO4_CALLBACK_KIND,
        )
        if kind in (HAND_REDO_CALLBACK_KIND, HAND_REDO4_CALLBACK_KIND):
            redo_kind = "hand"
        elif kind in (FIX_REDO_CALLBACK_KIND, FIX_REDO4_CALLBACK_KIND):
            redo_kind = "fix"
        else:
            redo_kind = "detail"
        await _run_drawn_mask_redos(
            query.message,
            context,
            pending,
            full_params,
            result_id,
            redo_kind,
            DRAWN_MASK_REDO4_COUNT if is_redo4 else 1,
        )
        return

    if kind == HAND_AUTO_CALLBACK_KIND:
        kind = "hand"

    # Where this run's status/result replies go. Normally the tapped image
    # itself; for "✅ Use Defaults" the dialog it was tapped on is deleted
    # first, so replies go to what that dialog was replying to instead.
    anchor = query.message
    if kind == UPSCALE_DEFAULTS_CALLBACK_KIND:
        # "Use Defaults" means exactly that: any override left sitting in the
        # confirm stash from an earlier abandoned "already large — continue?"
        # round trip is dropped rather than riding into this run.
        pop_pending(context.chat_data, "awaiting_upscale_custom_confirm", query.message)
        anchor = _dialog_reply_anchor(query.message)
        await _delete_messages(context.bot, query.message.chat_id, [query.message.message_id])
        kind = "upscale"

    source_bytes: bytes | None = None
    upscale_denoise_override: float | None = None
    tile_controlnet_strength_override: float | None = None
    upscale_prompt_override: str | None = None
    upscale_negative_prompt_override: str | None = None
    if kind in ("upscale", UPSCALE_CONFIRM_CALLBACK_KIND):
        if kind == UPSCALE_CONFIRM_CALLBACK_KIND:
            # A confirmed "⚙️ Customize"/"✏️ Prompt" override (see
            # `_run_upscale_with_overrides`'s already-large-image gate, which
            # stashes it here rather than in callback_data — no room there
            # for the result_id plus every override value) rides along to
            # this confirm tap so the typed values survive the "already
            # large — continue?" round trip too.
            pending_custom = pop_pending(
                context.chat_data, "awaiting_upscale_custom_confirm", query.message
            )
            if pending_custom is not None and pending_custom["result_id"] == result_id:
                upscale_denoise_override = pending_custom["denoise"]
                tile_controlnet_strength_override = pending_custom["tile_strength"]
                upscale_prompt_override = pending_custom["prompt"]
                upscale_negative_prompt_override = pending_custom["negative"]
            await edit_message_text_safely(query, "Upscaling anyway…", InlineKeyboardMarkup([]))
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(anchor),
        )
        if kind == "upscale":
            width, height = Image.open(io.BytesIO(source_bytes)).size
            if max(width, height) >= UPSCALE_CONFIRM_THRESHOLD_PX:
                await anchor.reply_text(
                    f"This image is already {width}×{height} — a 4x upscale would "
                    f"produce a {width * 4}×{height * 4} image. Upscale anyway?",
                    reply_markup=_upscale_confirm_keyboard(result_id),
                )
                return
        kind = "upscale"

    label = POSTPROCESS_STATUS_LABELS.get(kind, kind.title())
    status_message = await start_reply_status(context.bot_data, anchor, f"{label}…")

    async def _download_and_post_process() -> GeneratedImage:
        """Bundle the file download and the post-process call into one
        awaitable so `_run_reporting_errors` covers both — unless the
        upscale size-check above already downloaded the file, in which
        case that's reused instead of hitting Telegram for it twice."""
        data = source_bytes
        if data is None:
            data = await _fetch_source_image(
                client,
                context.bot,
                pending["filename"],
                pending["file_id"],
                on_fallback=_source_fallback_notifier(anchor),
            )
        return await post_process(
            client,
            kind,
            data,
            pending["filename"],
            full_params,
            profiles=context.bot_data["profiles"],
            upscale_denoise_override=upscale_denoise_override,
            tile_controlnet_strength_override=tile_controlnet_strength_override,
            upscale_prompt_override=upscale_prompt_override,
            upscale_negative_prompt_override=upscale_negative_prompt_override,
        )

    result = await _run_reporting_errors(
        status_message, label, "post-processing", _download_and_post_process()
    )
    if result is None:
        return

    await status_message.delete()
    if result.unchanged:
        subject = "face" if kind == "face" else "hand"
        await anchor.reply_text(f"⚠️ No {subject} detected — image unchanged.")
        return
    await _send_and_store_result(anchor, pending["chat_id"], storage, result)


async def _show_keyboard_page(query, result_id: str, page: int) -> None:
    """Swap the tapped image's keyboard to `page` in place — only the reply
    markup is edited, never the message itself, since most of these are
    photo/document messages whose text can't be edited at all (which is why
    `edit_message_text_safely`, an `edit_message_text` wrapper,
    isn't what's used here). Any redo rows the message carries are
    re-appended to the new page (see `_carried_extra_rows`).

    A "message is not modified" BadRequest is swallowed (see
    `safe_edit.edit_reply_markup_safely`): it means the keyboard already
    shows that page, which happens on a double-tap or on a tap replayed
    against a message that was already flipped, and is not worth
    surfacing as an error."""
    markup = _post_process_keyboard_with_extra_rows(
        result_id, _carried_extra_rows(query.message.reply_markup), page
    )
    await edit_reply_markup_safely(query, markup)


async def redo_tweak_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a "🎚️ Redo…" tap (`REDO_TWEAK_CALLBACK_PREFIX`).
    `rt:<mask kind>:<result_id>` replies with the denoise picker
    (`_redo_tweak_keyboard`), showing the value a plain "🔁 Redo" would run
    at; `rt:<mask kind>:<result_id>:<value>` runs one redo at that denoise
    via `_run_drawn_mask_redos`, deleting the picker first — the result's
    own "🎚️ Redo…" opens a fresh one. `REDO_TWEAK_CUSTOM` asks for a typed
    value instead (consumed by `_consume_awaiting_redo_denoise`, which
    deletes the picker and that prompt the same way); `REDO_TWEAK_CLOSE`
    just deletes the picker."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, REDO_TWEAK_CALLBACK_PREFIX, 3)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    mask_kind, result_id = parts[1], parts[2]
    value = parts[3] if len(parts) > 3 else None
    if mask_kind not in _DRAWN_MASK_KINDS:
        await query.answer()
        return

    if value == REDO_TWEAK_CLOSE:
        await query.answer()
        await _delete_messages(context.bot, query.message.chat_id, [query.message.message_id])
        return

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return
    full_params = _deserialize_generation_params(pending["base_params"])

    if value is None:
        redo = storage.get_inpaint_redo(result_id)
        if redo is None:
            await query.answer()
            await query.message.reply_text(
                "That mask has expired — draw a new one with "
                f"{_DRAWN_MASK_START_BUTTON_LABELS[mask_kind]}."
            )
            return
        await query.answer()
        current = resolve_drawn_mask_denoise(
            _DRAWN_MASK_KINDS[mask_kind]["post_process_kind"],
            full_params,
            context.bot_data["profiles"],
            redo.get("detail_denoise"),
        )
        await query.message.reply_text(
            f"🎚️ Redo with the same mask — pick a denoise (currently {current:g}):",
            reply_markup=_redo_tweak_keyboard(result_id, mask_kind, current),
        )
        return

    if value == REDO_TWEAK_CUSTOM:
        await query.answer()
        prompt = await query.message.reply_text("Send the denoise to redo with, e.g. `0.42`.")
        set_pending(
            context.chat_data,
            "awaiting_redo_denoise",
            query.message,
            (mask_kind, result_id, [query.message.message_id, prompt.message_id]),
        )
        return

    denoise = _parse_denoise(value)
    if denoise is None:
        await query.answer()
        return
    await query.answer(f"Redoing at denoise {denoise:g}")
    anchor = _dialog_reply_anchor(query.message)
    await _delete_messages(context.bot, query.message.chat_id, [query.message.message_id])
    await _run_drawn_mask_redos(
        anchor, context, pending, full_params, result_id, mask_kind, 1, denoise
    )


def _dialog_reply_anchor(picker: Message) -> Message:
    """What to reply a status/result into once the dialog it was chosen
    from (the "🎚️ Redo…" picker, the "🔍 Upscale 4x" defaults-or-customize
    choice) is deleted. In a group PTB's `reply_*` quotes the message it's called on,
    which fails for a deleted one, so use whatever the picker itself was
    replying to (the result image) when there is one. In a private chat
    nothing is quoted and the picker has no `reply_to_message`, so the
    deleted picker still works as an anchor — only its chat/topic are read."""
    return picker.reply_to_message or picker


async def _delete_messages(bot: Any, chat_id: int, message_ids: list[int]) -> None:
    """Best-effort cleanup of the "🎚️ Redo…" dialog — Telegram refuses to
    delete a message older than 48h (or one already gone), which shouldn't
    stop the redo itself."""
    for message_id in message_ids:
        try:
            await bot.delete_message(chat_id=chat_id, message_id=message_id)
        except BadRequest:
            logger.debug("Couldn't delete redo dialog message %s", message_id, exc_info=True)


async def _consume_awaiting_redo_denoise(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"✏️ Custom…" denoise entry from the "🎚️ Redo…"
    picker (`redo_tweak_callback`), consume the text as that denoise and run
    the redo, returning True; otherwise False. Same one-field-flag pattern
    as `_consume_awaiting_upscale_custom`. An unparseable value keeps the
    flag set and asks again, rather than silently becoming a prompt. Once
    the redo starts, the picker and every prompt this dialog sent are
    deleted (`dialog_message_ids`)."""
    message = update.effective_message
    pending_entry = pop_pending(context.chat_data, "awaiting_redo_denoise", message)
    if pending_entry is None:
        return False
    mask_kind, result_id, dialog_message_ids = pending_entry

    denoise = _parse_denoise(message_text(message) or "")
    if denoise is None:
        retry = await message.reply_text(
            "Couldn't read that — send a number between 0 and 1, e.g. `0.42`."
        )
        set_pending(
            context.chat_data,
            "awaiting_redo_denoise",
            message,
            (mask_kind, result_id, [*dialog_message_ids, retry.message_id]),
        )
        return True
    await _delete_messages(context.bot, message.chat_id, dialog_message_ids)

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await message.reply_text("That image has expired — nothing to redo.")
        return True
    full_params = _deserialize_generation_params(pending["base_params"])
    await _run_drawn_mask_redos(
        message, context, pending, full_params, result_id, mask_kind, 1, denoise
    )
    return True


async def region_lora_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `rl:<result_id>:<region index>` or `rl:<result_id>:all` tap
    from `_region_lora_keyboard`. A region opens the "✏️ Detail Prompt"
    editor (`_open_mask_editor`, job kind "detail") on this image with:
    the suggested mask already drawn (`generation.region_lora_mask` — the
    people inside the region's box), the region's resolved prompt with its
    LoRAs as `<lora:…>` tags in front, and the regional LoRA denoise preset.
    From there it's an ordinary Detail Prompt submission — the result,
    redo included, goes through `_process_one_inpaint_job` — and the
    result keeps this button, for the next region. `all` runs every
    region unattended (`generation.apply_region_loras`)."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, REGION_LORA_CALLBACK_PREFIX, 3)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    result_id, which = parts[1], parts[2]
    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return
    full_params = _deserialize_generation_params(pending["base_params"])
    if which != REGION_LORA_ALL and (
        not which.isdigit()
        or int(which) >= len(full_params.regions)
        or not full_params.regions[int(which)].loras
    ):
        await query.answer("That region no longer has a LoRA.", show_alert=True)
        return
    await query.answer()
    client: ComfyClient = context.bot_data["comfy_client"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]

    if which == REGION_LORA_ALL:
        status_message = await start_reply_status(
            context.bot_data, query.message, "Finding the characters…"
        )

        async def _download_and_apply() -> GeneratedImage:
            data = await _fetch_source_image(
                client,
                context.bot,
                pending["filename"],
                pending["file_id"],
                on_fallback=_source_fallback_notifier(query.message),
            )
            return await apply_region_loras(
                client,
                GeneratedImage(data=data, filename=pending["filename"], full_params=full_params),
                profiles=profiles,
                on_stage=_make_stage_callback(status_message),
            )

        result = await _run_reporting_errors(
            status_message, "Region LoRAs", "region LoRA pass", _download_and_apply()
        )
        if result is None:
            return
        await status_message.delete()
        await _send_and_store_result(query.message, pending["chat_id"], storage, result)
        return

    if not settings.inpaint_relay_url:
        await query.message.reply_text("Mask drawing isn't configured on this bot.")
        return
    region = full_params.regions[int(which)]

    async def _suggested_mask(source_bytes: bytes) -> bytes:
        people = await detect_people(client, source_bytes, pending["filename"])
        mask, _from_people = region_lora_mask(people, region)
        return mask_to_png(mask)

    tags = " ".join(lora_tag_for_spec(lora) for lora in region.loras)
    await _open_mask_editor(
        query,
        context,
        pending=pending,
        full_params=full_params,
        result_id=result_id,
        job_kind="detail",
        user_id=user_id,
        meta_overrides={
            "positive": f"{tags} {region.prompt}",
            "denoise_default": full_params.regional_lora_denoise or REGION_LORA_DEFAULT_DENOISE,
        },
        initial_mask_for=_suggested_mask,
    )


async def hand_point_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `hp:<result_id>:<grid_size>:<row>:<col>` tap from
    `_hand_point_keyboard` (the "✋ Tap to mark" grid
    `postprocess_callback`'s `HAND_MANUAL_CALLBACK_KIND` branch sends, or
    `hand_point_density_callback`'s finer re-render) — downloads the source
    image, turns the tapped cell into a fractional (x, y) point at its
    center, and runs `post_process(kind="hand_manual")` on it. The marked
    box is scaled down for a denser `grid_size` (see
    `HAND_POINT_BOX_SIZE_FRAC_BASE`) so it stays roughly cell-sized instead
    of covering the same fraction of the image regardless of density.
    Unlike the auto-detect path, a manually marked region is never "nothing
    detected", so there's no `unchanged` check here."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, HAND_POINT_CALLBACK_PREFIX, 5, int_fields=(2, 3, 4))
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    result_id = parts[1]
    grid_size, row, col = parts[2], parts[3], parts[4]
    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    await query.answer()
    client: ComfyClient = context.bot_data["comfy_client"]
    full_params = _deserialize_generation_params(pending["base_params"])
    point_frac = (
        (col + 0.5) / grid_size,
        (row + 0.5) / grid_size,
    )
    box_size_frac = HAND_POINT_BOX_SIZE_FRAC_BASE / grid_size

    status_message = await start_reply_status(context.bot_data, query.message, "Refining hand…")

    async def _download_and_post_process() -> GeneratedImage:
        data = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(query.message),
        )
        return await post_process(
            client,
            "hand_manual",
            data,
            pending["filename"],
            full_params,
            point_frac=point_frac,
            box_size_frac=box_size_frac,
            profiles=context.bot_data["profiles"],
        )

    result = await _run_reporting_errors(
        status_message, "Refining hand", "post-processing", _download_and_post_process()
    )
    if result is None:
        return

    await status_message.delete()
    await _send_and_store_result(query.message, pending["chat_id"], storage, result)


async def hand_point_density_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `hpz:<result_id>:<grid_size>` tap from `_hand_point_keyboard`'s
    "🔍 Finer grid" button — re-downloads the same source image and replies
    with a fresh gridded photo/keyboard at the denser `grid_size`, the same
    way `postprocess_callback`'s `HAND_MANUAL_CALLBACK_KIND` branch renders
    the initial grid."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, HAND_POINT_DENSITY_CALLBACK_PREFIX, 3, int_fields=(2,))
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    result_id, grid_size = parts[1], parts[2]
    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    await query.answer()
    client: ComfyClient = context.bot_data["comfy_client"]
    source_bytes = await _fetch_source_image(
        client,
        context.bot,
        pending["filename"],
        pending["file_id"],
        on_fallback=_source_fallback_notifier(query.message),
    )
    gridded = await asyncio.to_thread(_draw_hand_point_grid, source_bytes, grid_size)
    await query.message.reply_photo(
        photo=io.BytesIO(gridded),
        caption="Tap the cell over the hand:",
        reply_markup=_hand_point_keyboard(result_id, grid_size),
    )


async def switch_model_pick_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `swm:<result_id>:<index|"close">` tap from
    `SWITCH_MODEL_CALLBACK_KIND`'s checkpoint picker: `"close"` just deletes
    the picker message (same as `/model`'s own "✖ Close"); an index resolves
    against `context.bot_data["available_checkpoints"]` — the same shared
    list `/model` itself populates, so it's stale (and rejected the same
    way `model_callback`'s own index is) if a newer `/model` or "🔀 Switch
    Model" tap anywhere refreshed it since this picker was opened. On a
    valid pick, rebuilds `result_id`'s stored `pending_result.base_params`
    via `profiles.apply_checkpoint_switch` and writes it straight back with
    the same `result_id`/`chat_id`/`file_id`/`filename`
    (`storage.store_pending_result` is `INSERT OR REPLACE`, so this is an
    in-place update, not a new row) — every subsequent tap on this image's
    *existing* keyboard (Face/Hand Detail, Upscale, "🔁 Generate Again", a
    later "🎛 LoRAs") re-reads that row fresh and picks up the new
    checkpoint automatically; nothing needs resending."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, SWITCH_MODEL_PICK_CALLBACK_PREFIX, 3)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    result_id, token = parts[1], parts[2]
    if token == "close":
        await query.answer()
        await query.message.delete()
        return

    checkpoints: list[str] = context.bot_data.get("available_checkpoints", [])
    try:
        index = int(token)
    except ValueError:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    if not 0 <= index < len(checkpoints):
        await query.answer("That model list is stale — tap 🔀 Switch Model again.", show_alert=True)
        return

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    new_checkpoint = checkpoints[index]
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    new_profile = resolve_profile(new_checkpoint, profiles)
    full_params = _deserialize_generation_params(pending["base_params"])
    switched = apply_checkpoint_switch(full_params, new_checkpoint, new_profile)
    storage.store_pending_result(
        result_id,
        pending["chat_id"],
        pending["file_id"],
        pending["filename"],
        _serialize_generation_params(switched),
    )

    label = _checkpoint_labels(checkpoints, profiles)[index]
    await query.answer()
    await query.edit_message_text(f"🔀 Switched to {label} for this image.")


async def switch_loras_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `swl:<action>:<result_id>:...` tap from `_lora_switch_keyboard`
    (opened by `LORA_SWITCH_CALLBACK_KIND`): `"c"` (Cancel) just deletes the
    screen with no change; `"t"` (`swl:t:<result_id>:<mask>:<index>`) flips
    bit `index` in the in-progress selection and re-renders the same
    keyboard with the flipped mask baked into every button (see
    `_lora_switch_keyboard`'s own docstring for why the mask lives in
    callback data rather than `chat_data`); `"a"` (Apply,
    `swl:a:<result_id>:<mask>`) resolves `mask` against the checkpoint's
    *current* profile's `loras` (re-resolved fresh, not cached from when the
    screen opened — negligible risk in practice since a profile reload
    mid-toggle is rare, but cheap to get right) and writes the selected
    LoRAs straight into `result_id`'s stored `pending_result.base_params`,
    same in-place-update mechanism `switch_model_pick_callback` uses.
    Defensively re-checks the checkpoint still has a matching profile with
    `loras` at all — it did when the screen was opened, but a `/reload`
    could have changed that in between."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, LORA_SWITCH_TOGGLE_CALLBACK_PREFIX, 3)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    action, result_id, *rest = parts[1:]
    if action == "c":
        await query.answer()
        await query.message.delete()
        return

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    full_params = _deserialize_generation_params(pending["base_params"])
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    profile = resolve_profile(full_params.checkpoint, profiles)
    if profile is None or not profile.loras:
        await query.answer("This checkpoint no longer has any LoRAs configured.", show_alert=True)
        return

    if action == "t":
        if len(rest) != 2:
            await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
            return
        mask_hex, index_str = rest
        try:
            mask = int(mask_hex, 16) ^ (1 << int(index_str))
        except ValueError:
            await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
            return
        await query.answer()
        await query.edit_message_reply_markup(
            reply_markup=_lora_switch_keyboard(result_id, profile.loras, mask)
        )
        return

    # action == "a"
    if len(rest) != 1:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    (mask_hex,) = rest
    try:
        mask = int(mask_hex, 16)
    except ValueError:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    selected = [lora.to_spec() for i, lora in enumerate(profile.loras) if mask & (1 << i)]
    switched = replace(full_params, loras=selected)
    storage.store_pending_result(
        result_id,
        pending["chat_id"],
        pending["file_id"],
        pending["filename"],
        _serialize_generation_params(switched),
    )
    await query.answer()
    names = ", ".join(lora.name.rsplit("/", 1)[-1] for lora in selected) or "none"
    await query.edit_message_text(f"🎛 LoRAs updated for this image: {names}")


async def again_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Backs the "🔁 Generate Again" button — re-runs the base generation
    that *this specific message's* button was created from (same resolved
    settings, fresh seed), scoped by the snapshot_id embedded in
    callback_data (see storage.py's `generation_snapshot`) rather than
    "whatever this chat most recently generated", so an older message's
    button can't be hijacked by a newer generation elsewhere in the chat."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, AGAIN_CALLBACK_PREFIX, 2)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    snapshot_id = parts[1]
    storage: Storage = context.bot_data["storage"]
    snapshot = storage.get_generation_snapshot(snapshot_id)
    if snapshot is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    await query.answer()
    chat_id = snapshot["chat_id"]
    client: ComfyClient = context.bot_data["comfy_client"]
    full_params = _deserialize_generation_params(snapshot["params"])

    status_message = await start_reply_status(context.bot_data, query.message, "Generating… 0%")
    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "repeat generation",
        repeat(
            client,
            full_params,
            on_progress=_make_progress_callback(status_message),
            auto_region_loras=storage.get_region_lora_auto(chat_id),
            on_stage=_make_stage_callback(status_message),
            on_note=_batch_clamp_note(
                context.bot, chat_id, query.message.message_thread_id if query.message else None
            ),
            profiles=context.bot_data["profiles"],
        ),
    )
    if images is None:
        return

    await _deliver_generation_result(status_message, query.message, chat_id, storage, images)


async def reroll_artist_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Backs the "🎨 New Artist" button — what "🔁 Generate Again" should have
    been for a `<ra>` run: the same snapshot and the same frozen settings, but
    with the artist that run drew replaced by a fresh draw instead of repeated.
    The stored prompt is edited rather than re-resolved from the raw text:
    `<ra>` is already expanded in it, and re-running the `$name`/LoRA/profile
    pipeline would let whatever the chat changed since then leak into a
    snapshot that is meant to be frozen. The previous pick is off the table for
    the new draw, so tapping it repeatedly keeps finding new artists."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    # `again:artist:<id>` — stripped rather than split like `again_callback`,
    # since this data has three parts and shares `again:`'s handler pattern.
    snapshot_id = query.data.removeprefix(AGAIN_ARTIST_CALLBACK_PREFIX)
    storage: Storage = context.bot_data["storage"]
    snapshot = storage.get_generation_snapshot(snapshot_id)
    if snapshot is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return
    full_params = _deserialize_generation_params(snapshot["params"])
    if not full_params.random_artists:
        # Only reachable for a snapshot stored before this button existed or a
        # stale tap: the button is only offered when artists were recorded.
        await query.answer("That generation didn't pick a random artist.", show_alert=True)
        return

    await query.answer()
    chat_id = snapshot["chat_id"]
    client: ComfyClient = context.bot_data["comfy_client"]
    try:
        tag_sources, underscores = _snapshot_artist_settings(context, storage, chat_id, full_params)
        positive, negative, artists = reroll_artist_tags(
            full_params.positive_prompt,
            full_params.negative_prompt,
            full_params.random_artists,
            context.bot_data["tags_db"],
            tag_sources,
            raw_positive=full_params.raw_positive_prompt,
            raw_negative=full_params.raw_negative_prompt,
            underscores=underscores,
        )
    except UnknownReferenceError as exc:
        await query.answer(f"⚠️ {exc}", show_alert=True)
        return

    status_message = await start_reply_status(context.bot_data, query.message, "Generating… 0%")
    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "repeat generation",
        repeat(
            client,
            replace(
                full_params,
                positive_prompt=positive,
                negative_prompt=negative,
                random_artists=artists,
            ),
            on_progress=_make_progress_callback(status_message),
            auto_region_loras=storage.get_region_lora_auto(chat_id),
            on_stage=_make_stage_callback(status_message),
            on_note=_batch_clamp_note(
                context.bot, chat_id, query.message.message_thread_id if query.message else None
            ),
            profiles=context.bot_data["profiles"],
        ),
    )
    if images is None:
        return

    await _deliver_generation_result(status_message, query.message, chat_id, storage, images)


async def stream_from_snapshot_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Backs the "▶️ Stream" button on a generation's "Done" message — starts
    a `/stream` run from *this specific message's* snapshot, the same
    snapshot scoping as `again_callback`: the stream repeats that generation
    with its frozen settings (prompt, checkpoint, size, pose, LoRAs all as
    they were then, not the chat's current overrides), one image at a time
    with a fresh seed each, until /stop or `STREAM_HARD_LIMIT`. `batch_size`
    is forced to 1 per iteration regardless of the snapshot's own batch."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    # `again:stream:<id>` — strip the prefix rather than `split(":", 1)`
    # like `again_callback`, since this data has three parts and shares
    # `again:`'s handler pattern.
    snapshot_id = query.data.removeprefix(AGAIN_STREAM_CALLBACK_PREFIX)
    storage: Storage = context.bot_data["storage"]
    snapshot = storage.get_generation_snapshot(snapshot_id)
    if snapshot is None:
        await query.answer("That result has expired — generate a new image.", show_alert=True)
        return

    await query.answer()
    # The stream is keyed and delivered to the chat the *tap happened in*,
    # not `snapshot["chat_id"]`: a forwarded "Done" message tapped elsewhere
    # would otherwise run its images into that other chat while registering
    # under the original one, so `/stop` there would answer "no stream is
    # running" (see `stop_command`) and a second stream could start in
    # parallel. Only the params come from the snapshot.
    chat_id = update.effective_chat.id
    full_params = _deserialize_generation_params(snapshot["params"])
    await _start_snapshot_stream(context, chat_id, query.message, full_params)


async def _start_snapshot_stream(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    message: Message,
    full_params: GenerationParams,
) -> None:
    """Reserve `active_streams[chat_id]` and launch a snapshot-parameter
    stream — the `again:stream:` counterpart of `_start_stream`, with the
    same synchronous reservation so a second tap can't start a parallel
    stream. Each iteration is `repeat()` on the snapshot's params with a
    forced-fresh seed (`seed=None`, which serialization never carried
    anyway) and `batch_size=1`, and re-rolls the snapshot's `<ra>` artists
    the way `_run_stream` does — the snapshot freezes the prompt around the
    artist, not the artist itself."""
    active_streams: dict[int, asyncio.Task] = context.bot_data.setdefault("active_streams", {})
    if chat_id in active_streams and not active_streams[chat_id].done():
        await message.reply_text("A stream is already running in this chat — /stop it first.")
        return

    client: ComfyClient = context.bot_data["comfy_client"]
    storage: Storage = context.bot_data["storage"]
    single_params = replace(full_params, batch_size=1)
    tag_sources, underscores = _snapshot_artist_settings(context, storage, chat_id, full_params)
    # A `/rp` snapshot's artists sit in its region prompts, which a re-roll
    # can't reach, so that stream repeats them like any other repeat does.
    rerollable = _can_reroll_artists(single_params)

    def rerolled_params() -> GenerationParams:
        """This iteration's params: the snapshot's, with a fresh `<ra>` artist
        drawn into the global prompts."""
        if not rerollable:
            return single_params
        positive, negative, artists = reroll_artist_tags(
            single_params.positive_prompt,
            single_params.negative_prompt,
            single_params.random_artists,
            context.bot_data["tags_db"],
            tag_sources,
            raw_positive=single_params.raw_positive_prompt,
            raw_negative=single_params.raw_negative_prompt,
            underscores=underscores,
        )
        return replace(
            single_params,
            positive_prompt=positive,
            negative_prompt=negative,
            random_artists=artists,
        )

    if rerollable:
        # Drawn once here only to report a `<ra>` filter that matches nothing
        # before the stream starts — the tag database refreshes on its own, so
        # a floor that was fine when the snapshot was taken may not be now, and
        # `_stream_images` can only end that as an "unexpected error". Same
        # reason `_run_stream` pre-rolls.
        try:
            rerolled_params()
        except UnknownReferenceError as exc:
            await message.reply_text(f"⚠️ {exc}")
            return

    # Read once, at tap time, rather than per iteration: like the snapshot's
    # params, the whole run should reflect the settings as they were when the
    # button was pressed, so flipping the setting mid-stream doesn't silently
    # change the images still to come.
    auto_region_loras = storage.get_region_lora_auto(chat_id)

    def next_images(status: Status, label: str) -> Awaitable[list[GeneratedImage]]:
        return repeat(
            client,
            rerolled_params(),
            seed=None,
            on_progress=_make_progress_callback(status, label=label),
            auto_region_loras=auto_region_loras,
            on_stage=_make_stage_callback(status),
            profiles=context.bot_data["profiles"],
        )

    active_streams[chat_id] = asyncio.create_task(
        _stream_images(context, chat_id, message, next_images, pose_png=full_params.pose_png)
    )


async def generate_from_prompt_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Backs the "🎨 Generate" button attached to one of "🏷️ Analyze Image"'s two
    standalone prompt messages — generates from *that specific* derived
    prompt (WD14 tags or Qwen-VL caption), scoped by the prompt_id embedded
    in callback_data (see storage.py's `derived_prompt`), including that
    prompt's stored negative — empty for WD14 tags, a Qwen-VL caption's
    suggested negative otherwise (see `analyze_caption`). Uses the chat's
    current `/settings`/`/lora` overrides for the checkpoint the source
    image was generated with, rather than any stale params from that
    original generation."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    parts = parse_callback_data(query.data, GENERATE_FROM_PROMPT_CALLBACK_PREFIX, 2)
    if parts is None:
        await query.answer(STALE_KEYBOARD_TOAST, show_alert=True)
        return
    prompt_id = parts[1]
    storage: Storage = context.bot_data["storage"]
    stored = storage.get_derived_prompt(prompt_id)
    if stored is None:
        await query.answer("That prompt has expired — analyze the image again.", show_alert=True)
        return

    await query.answer()
    chat_id = stored["chat_id"]
    checkpoint = stored["checkpoint"]
    client: ComfyClient = context.bot_data["comfy_client"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    profile = resolve_profile(checkpoint, profiles)
    profile = apply_profile_override(profile, checkpoint, storage.get_override(chat_id, checkpoint))
    profile = apply_lora_overrides(profile, storage.get_lora_overrides(chat_id, checkpoint))
    profile = apply_lora_strength_overrides(
        profile, storage.get_lora_strength_overrides(chat_id, checkpoint)
    )

    pose_png = await _pose_for_generation(query.message, storage, chat_id, profile)
    label = _pose_label("Generating", pose_png)
    status_message = await start_reply_status(context.bot_data, query.message, f"{label}… 0%")
    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "generate-from-prompt",
        generate(
            client,
            checkpoint,
            stored["prompt"],
            profile,
            extra_negative_prompt=stored["negative_prompt"],
            raw_positive_prompt=stored["prompt"],
            raw_negative_prompt=stored["negative_prompt"],
            on_progress=_make_progress_callback(status_message, label=label),
            on_note=_batch_clamp_note(
                context.bot, chat_id, query.message.message_thread_id if query.message else None
            ),
            pose_png=pose_png,
            pose_strength=storage.get_pose_strength(chat_id),
        ),
    )
    if images is None:
        return

    await _deliver_generation_result(status_message, query.message, chat_id, storage, images)


async def stream_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/stream [prompt]` — repeatedly generate a single image (batch_size
    forced to 1 regardless of the checkpoint's own default) from `prompt`
    and send each one immediately as it finishes, until either "/stop"
    cancels it or `STREAM_HARD_LIMIT` is reached. One stream per chat at a
    time; the running task lives in `context.bot_data["active_streams"]`
    keyed by chat_id — in-memory only, since a live asyncio task can't
    survive a bot restart anyway, unlike the sqlite-backed button
    registries in storage.py.

    With no prompt — notably, tapping the bare "/stream" button on
    `_MAIN_KEYBOARD` always sends exactly that, since a reply-keyboard
    button can only ever send fixed text, unlike an inline keyboard's
    `switch_inline_query` — this instead sets `context.chat_data`'s
    `awaiting_stream_prompt` flag, scoped to this message's forum topic via
    `topics.set_pending` (so starting a stream in one topic of a
    topics-enabled group can't be clobbered or wrongly answered by
    unrelated text in another), and asks for the prompt as a follow-up
    message (with a "❌ Cancel" button to back out — see
    `_stream_prompt_cancel_keyboard`/`stream_cancel_callback`), consumed by
    `_consume_awaiting_stream_prompt` (mirrors settings_menu's
    "awaiting_field" custom-value capture)."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    parts = (message.text or "").split(maxsplit=1)
    prompt_text = parts[1].strip() if len(parts) > 1 else ""
    if not prompt_text:
        set_pending(context.chat_data, "awaiting_stream_prompt", message, True)
        await message.reply_text(
            "What should the stream generate? Send the prompt as your next "
            "message (or type /stream <prompt> directly next time).",
            reply_markup=_stream_prompt_cancel_keyboard(),
        )
        return

    await _start_stream(context, update.effective_chat.id, message, prompt_text)


async def _start_stream(
    context: ContextTypes.DEFAULT_TYPE, chat_id: int, message: Message, prompt_text: str
) -> None:
    """Reserve `active_streams[chat_id]` and launch `_run_stream` — shared by
    `stream_command` (prompt given inline) and `_consume_awaiting_stream_prompt`
    (prompt given as a follow-up message)."""
    active_streams: dict[int, asyncio.Task] = context.bot_data.setdefault("active_streams", {})
    if chat_id in active_streams and not active_streams[chat_id].done():
        await message.reply_text("A stream is already running in this chat — /stop it first.")
        return

    # No await between the check above and this assignment — reserves the
    # slot synchronously so a second /stream sent in quick succession can't
    # also pass the check before this one claims it.
    active_streams[chat_id] = asyncio.create_task(
        _run_stream(context, chat_id, message, prompt_text)
    )


async def _consume_awaiting_stream_prompt(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"send the /stream prompt" entry (see
    `stream_command`), consume the incoming text as that prompt and start
    the stream, returning True. Otherwise return False so the caller (
    `generate_message`) treats the text as a normal generation prompt
    instead."""
    message = update.effective_message
    if not pop_pending(context.chat_data, "awaiting_stream_prompt", message):
        return False

    prompt_text = (message_text(message) or "").strip()
    if not prompt_text:
        await message.reply_text("Cancelled — no prompt received.")
        return True

    await _start_stream(context, update.effective_chat.id, message, prompt_text)
    return True


async def rp_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/rp [regional prompt]` — the explain-the-format entry point for
    regional prompts (see `regional.py` for the syntax and
    `GenerationParams.regions` for how it reaches the graph). A plain
    prompt message using the syntax is already regional on its own (see
    `generate_message`), so `/rp`'s job is a bare `/rp` — also what the
    `_MAIN_KEYBOARD` button sends — explaining it, offering the template as
    a copy button, and waiting for the prompt as a follow-up message
    (`awaiting_rp_prompt`, the same topic-scoped pattern as `/stream`'s).
    Text after the command on the same message still generates directly."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    parts = (message.text or "").split(maxsplit=1)
    prompt_text = parts[1].strip() if len(parts) > 1 else ""
    if not prompt_text:
        set_pending(context.chat_data, "awaiting_rp_prompt", message, True)
        await message.reply_text(REGIONAL_HELP, reply_markup=_rp_prompt_keyboard())
        return

    await _generate_regional(context, update.effective_chat.id, message, prompt_text)


async def _consume_awaiting_rp_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """If this chat is waiting for an `/rp` prompt (see `rp_command`),
    consume the incoming text as one and return True. Mirrors
    `_consume_awaiting_stream_prompt`."""
    message = update.effective_message
    if not pop_pending(context.chat_data, "awaiting_rp_prompt", message):
        return False

    prompt_text = (message_text(message) or "").strip()
    if not prompt_text:
        await message.reply_text("Cancelled — no prompt received.")
        return True

    await _generate_regional(context, update.effective_chat.id, message, prompt_text)
    return True


async def _generate_regional(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    message: Message,
    prompt_text: str,
    *,
    rearm_on_error: bool = True,
) -> None:
    """Parse a regional prompt and run it — `generate_message`'s flow with
    regions added. Reached from `/rp` and its follow-up, and from
    `generate_message` itself for a plain message `is_regional_prompt`
    recognizes. A message that doesn't parse (including an unknown `$name`
    — `$name` character/favorite references are expanded by
    `expand_references`)
    gets the reason back; `rearm_on_error` additionally re-arms
    `awaiting_rp_prompt` so the `/rp` follow-up stays open for the
    corrected version. The auto-detected path passes False: a plain
    message never armed that state, and arming it there would make the
    user's next, ordinary prompt fail as a "regional prompt with no
    regions".
    The global part then goes through the same `_resolve_profile_and_prompt`
    as a plain prompt (`-token` negatives) minus the active character; the
    `---` block is handed back to it in the same shape
    `_split_negative_prompt` splits a plain message on. "As typed" keeps the
    unexpanded `$name`s, so Show Prompt's copy re-expands against the
    character's current definition."""
    storage: Storage = context.bot_data["storage"]
    try:
        parsed = parse_regional_prompt(prompt_text)
        user_id = message.from_user.id if message.from_user else None
        references = _reference_expander(storage, chat_id, user_id)
        expanded = expand_references(parsed, references)
    except RegionalPromptError as exc:
        if rearm_on_error:
            set_pending(context.chat_data, "awaiting_rp_prompt", message, True)
        await message.reply_text(
            f"⚠️ {exc}\n\nSend the corrected prompt.",
            reply_markup=_rp_prompt_keyboard(cancel=rearm_on_error),
        )
        return

    client: ComfyClient = context.bot_data["comfy_client"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]

    checkpoint = await _resolve_checkpoint_or_default(message, chat_id, storage, client, context)
    if checkpoint is None:
        return

    negative_block = f"\n---\n{parsed.negative}" if parsed.negative else ""
    expanded_negative_block = f"\n---\n{expanded.negative}" if expanded.negative else ""
    global_text = expanded.global_prompt + expanded_negative_block
    try:
        profile, effective_prompt, extra_negative, _raw_global, raw_negative, size, artists = (
            _resolve_profile_and_prompt(
                chat_id, checkpoint, global_text, storage, profiles, use_active_character=False
            )
        )
        effective_prompt, extra_negative, artist_names = _apply_artist_tags(
            artists, context, profile, effective_prompt, extra_negative
        )
        # A region's own `<lora:…>` is applied after sampling, by a
        # detailer pass over that region (see `generation.apply_region_lora`).
        regions = []
        for region in expanded.regions:
            # The "+"-weight shorthand works inside a region box too; the
            # stored "as typed" layout keeps the pluses (raw formatting
            # works off `parsed`, not these prompts), so a round-trip
            # re-expands identically.
            region_text = expand_plus_weights(region.prompt)
            # The size is the whole image's, so an `<ar:…>` written on a
            # region line counts like one in the global part.
            region_prompt, region_aspect = extract_aspect_tag(region_text)
            if region_aspect is not None and not size:
                size = _aspect_size_overrides(checkpoint, profile, region_aspect)
            # `<ra>` on a region line picks that region's artist — which is
            # the point of a region, one subject per box. Never one the global
            # prompt or an earlier region already got.
            region_prompt, region_artists = extract_artist_tags(region_prompt)
            if region_artists:
                region_fragment, region_names = roll_artist_tags(
                    region_artists,
                    context.bot_data["tags_db"],
                    default_tag_sources(profile.tag_dictionary if profile else None),
                    underscores=_artist_underscores(profile),
                    # The global prompt's own artists are excluded too, not just
                    # the ones rolled so far: a region drawing an artist the
                    # global line already names by hand would put that artist on
                    # both characters, and "🎨 New Artist" would then find it in
                    # the global prompt and delete something the user typed.
                    exclude_names=(
                        prompt_artist_names(region_prompt)
                        | prompt_artist_names(effective_prompt)
                        | prompt_artist_names(extra_negative)
                        | set(artist_names)
                    ),
                )
                artist_names += region_names
                region_prompt = join_nonempty([region_prompt, region_fragment])
            region_prompt, region_loras = resolve_region_loras(region_prompt, profile)
            regions.append(replace(region, prompt=region_prompt, loras=region_loras))
    except UnknownReferenceError as exc:
        if rearm_on_error:
            set_pending(context.chat_data, "awaiting_rp_prompt", message, True)
        await message.reply_text(
            f"⚠️ {exc}\n\nSend the corrected prompt.",
            reply_markup=_rp_prompt_keyboard(cancel=rearm_on_error),
        )
        return
    # The unexpanded global prompt, put through the same split, for "as typed".
    raw_global, _ = _split_negative_prompt(parsed.global_prompt + negative_block)

    pose_png = await _pose_for_generation(message, storage, chat_id, profile, size)
    label = _pose_label("Generating", pose_png)
    status_message = await start_reply_status(context.bot_data, message, f"{label}… 0%")

    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "regional generation",
        generate(
            client,
            checkpoint,
            effective_prompt,
            profile,
            extra_negative_prompt=join_nonempty([extra_negative, references.negatives]),
            raw_positive_prompt=format_regional_prompt(raw_global, parsed.regions),
            raw_negative_prompt=raw_negative,
            random_artists=artist_names,
            regions=regions,
            overrides=size or None,
            on_progress=_make_progress_callback(status_message, label=label),
            auto_region_loras=storage.get_region_lora_auto(chat_id),
            on_stage=_make_stage_callback(status_message),
            on_note=_batch_clamp_note(context.bot, chat_id, message.message_thread_id),
            pose_png=pose_png,
            pose_strength=storage.get_pose_strength(chat_id),
        ),
    )
    if images is None:
        return

    await _deliver_generation_result(status_message, message, chat_id, storage, images)


async def _consume_awaiting_character_edit(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"send the new prompt for '<name>'" entry (see
    `character_callback`'s "✏️ Edit" branch), consume the incoming text as
    that character's new prompt and save it, returning True. Otherwise
    return False so the caller (`generate_message`) treats the text as a
    normal generation prompt instead. Mirrors
    `_consume_awaiting_stream_prompt`."""
    message = update.effective_message
    name = pop_pending(context.chat_data, "awaiting_character_edit", message)
    if name is None:
        return False

    storage: Storage = context.bot_data["storage"]
    chat_id = update.effective_chat.id

    if storage.get_character(chat_id, name) is None:
        await message.reply_text(f"'{name}' no longer exists — nothing to edit.")
        return True

    body = (message_text(message) or "").strip()
    if not body:
        await message.reply_text("Cancelled — no prompt received.")
        return True

    parts = [p.strip() for p in body.split("|")]
    positive_prompt = parts[0]
    negative_prompt = parts[1] if len(parts) > 1 else ""
    if not positive_prompt:
        await message.reply_text("Positive prompt can't be empty — character unchanged.")
        return True

    storage.save_character(chat_id, name, positive_prompt, negative_prompt)
    await message.reply_text(f"Updated character '{name}'.")
    return True


async def _consume_awaiting_character_rename(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"send the new name for '<name>'" entry (see
    `character_callback`'s "🔤 Rename" branch), consume the incoming text
    as that character's new name and apply it, returning True. Otherwise
    return False so the caller (`generate_message`) treats the text as a
    normal generation prompt instead. Mirrors
    `_consume_awaiting_character_edit`."""
    message = update.effective_message
    old_name = pop_pending(context.chat_data, "awaiting_character_rename", message)
    if old_name is None:
        return False

    storage: Storage = context.bot_data["storage"]
    chat_id = update.effective_chat.id

    if storage.get_character(chat_id, old_name) is None:
        await message.reply_text(f"'{old_name}' no longer exists — nothing to rename.")
        return True

    new_name = (message_text(message) or "").strip()
    if not new_name:
        await message.reply_text("Cancelled — no name received.")
        return True

    if not CHARACTER_NAME_RE.match(new_name):
        await message.reply_text(
            "Character names can only use letters, digits, '-' and '_' (max 32 chars) — "
            "character unchanged."
        )
        return True

    if new_name == old_name:
        await message.reply_text(f"'{old_name}' is already named that.")
        return True

    if storage.get_character(chat_id, new_name) is not None:
        await message.reply_text(
            f"A character named '{new_name}' already exists — pick a different name."
        )
        return True

    storage.rename_character(chat_id, old_name, new_name)
    await message.reply_text(f"Renamed '{old_name}' to '{new_name}'.")
    return True


def _parse_upscale_custom_input(
    raw: str, default_denoise: float, default_tile_strength: float
) -> tuple[float, float] | None:
    """Parse "⚙️ Customize"'s follow-up message: exactly two space/comma
    separated numbers, denoise then tile ControlNet strength — either one
    can be `-` to keep it at the live default already shown in the "🔍
    Upscale 4x" prompt (`resolve_live_upscale_defaults`) instead of typing
    it back out. Returns None if the text doesn't parse (wrong token count,
    or a non-numeric, non-`-` token)."""
    tokens = raw.replace(",", " ").split()
    if len(tokens) != 2:
        return None

    def _token(value: str, default: float) -> float | None:
        if value == "-":
            return default
        try:
            return float(value)
        except ValueError:
            return None

    denoise = _token(tokens[0], default_denoise)
    tile_strength = _token(tokens[1], default_tile_strength)
    if denoise is None or tile_strength is None:
        return None
    return denoise, tile_strength


def _upscale_prompt_is_raw(params: GenerationParams) -> bool:
    """Whether "✏️ Prompt" can show and replace `params`' prompt as typed —
    checked both when the copy goes out and when the replacement comes back, so
    the two always agree. Excludes a regional image, whose typed prompt is the
    whole `/rp` layout (its region prompts live in `params.regions`, not in the
    built positive), and a row written before the raw fields existed — same two
    exclusions as `_detail_prefill_is_raw`, which additionally requires the
    positive side specifically because its editor has separate positive and
    negative fields to fill."""
    return not params.regions and bool(params.raw_positive_prompt or params.raw_negative_prompt)


def _build_upscale_prompt(
    storage: Storage,
    chat_id: int,
    full_params: GenerationParams,
    profiles: list[ModelProfile],
    positive: str | None,
    negative: str | None,
) -> tuple[str | None, str | None]:
    """An "✏️ Prompt" replacement built up the way `resolve_generation_params`
    builds a typed prompt — this chat's profile prefixes in front, the active
    character's prompt next, and on the positive side the trigger words of the
    LoRAs this image was generated with (the ones the upscale actually loads) —
    so the pass runs on the *full* prompt even though the copy shown was only
    the user's own text. Mirrors `_build_typed_detail_prompt`.

    Rebuilt from the live profile rather than spliced into the stored built
    prompt: the stored copy has `$name`s expanded and `<lora:…>` tags stripped
    while the raw one has neither, and a tag the user typed can also appear in
    the profile prefix or the character prompt, so no substring of one reliably
    marks the user's part inside the other. `None` on either side means "keep
    the image's own", left untouched."""
    profile = resolve_profile(full_params.checkpoint, profiles)
    profile = apply_profile_override(
        profile, full_params.checkpoint, storage.get_override(chat_id, full_params.checkpoint)
    )
    if profile is None:
        return positive, negative
    active_character_name = storage.get_active_character_name(chat_id)
    character = (
        storage.get_character(chat_id, active_character_name) if active_character_name else None
    )
    if positive is not None:
        # Same "unless already in it" guard `_apply_detail_loras` uses for
        # trigger words: a round-tripped copy can carry `$name`s, which the
        # caller has already expanded to the character's own text.
        folded = positive.casefold()
        by_name = {lora.name: lora for lora in profile.loras}
        trigger_words = join_nonempty(
            [
                by_name[spec.name].trigger_words
                for spec in full_params.loras
                if spec.name in by_name
                and by_name[spec.name].trigger_words
                and by_name[spec.name].trigger_words.casefold() not in folded
            ]
        )
        character_positive = expand_plus_weights(character["positive_prompt"]) if character else ""
        if character_positive and character_positive.casefold() in folded:
            character_positive = ""
        positive = join_nonempty(
            [profile.positive_prompt_prefix, trigger_words, character_positive, positive]
        )
        # Expanded after the join, so a "+" saved in the active character's own
        # prompt reads the same here as one typed by hand. (The character's own
        # text was expanded before the guard above, so both sides of that
        # "already in it" comparison are in the same form.)
        positive = expand_plus_weights(positive)
    if negative is not None:
        folded = negative.casefold()
        character_negative = expand_plus_weights(character["negative_prompt"]) if character else ""
        if character_negative and character_negative.casefold() in folded:
            character_negative = ""
        negative = join_nonempty([profile.negative_prompt_prefix, character_negative, negative])
        negative = expand_plus_weights(negative)
    return positive, negative


async def _run_upscale_with_overrides(
    message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    result_id: str,
    *,
    denoise: float | None,
    tile_strength: float | None,
    prompt: str | None,
    negative: str | None,
) -> bool:
    """Shared tail of both "🔍 Upscale 4x" override flows — measures the
    source, applies the `UPSCALE_CONFIRM_THRESHOLD_PX` already-large-image
    gate `postprocess_callback`'s bare-tap path applies, and otherwise runs
    the upscale with whatever one-shot overrides were collected
    (`None` = keep the live profile default / the image's own prompt for
    that one). Always returns True: the entry was consumed either way.
    `postprocess_callback`'s `UPSCALE_CONFIRM_CALLBACK_KIND` branch picks the
    overrides back up from `awaiting_upscale_custom_confirm` after a "✅ Upscale
    anyway" tap — `callback_data` has no room for the result_id plus four
    values, so they ride through `chat_data` instead."""
    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await message.reply_text("That image has expired — nothing to upscale.")
        return True

    full_params = _deserialize_generation_params(pending["base_params"])
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    client: ComfyClient = context.bot_data["comfy_client"]
    source_bytes = await _fetch_source_image(
        client,
        context.bot,
        pending["filename"],
        pending["file_id"],
        on_fallback=_source_fallback_notifier(message),
    )
    width, height = Image.open(io.BytesIO(source_bytes)).size
    if max(width, height) >= UPSCALE_CONFIRM_THRESHOLD_PX:
        set_pending(
            context.chat_data,
            "awaiting_upscale_custom_confirm",
            message,
            {
                "result_id": result_id,
                "denoise": denoise,
                "tile_strength": tile_strength,
                "prompt": prompt,
                "negative": negative,
            },
        )
        await message.reply_text(
            f"This image is already {width}×{height} — a 4x upscale would "
            f"produce a {width * 4}×{height * 4} image. Upscale anyway?",
            reply_markup=_upscale_confirm_keyboard(result_id),
        )
        return True

    label = POSTPROCESS_STATUS_LABELS["upscale"]
    status_message = await start_reply_status(context.bot_data, message, f"{label}…")

    result = await _run_reporting_errors(
        status_message,
        label,
        "post-processing",
        post_process(
            client,
            "upscale",
            source_bytes,
            pending["filename"],
            full_params,
            profiles=profiles,
            upscale_denoise_override=denoise,
            tile_controlnet_strength_override=tile_strength,
            upscale_prompt_override=prompt,
            upscale_negative_prompt_override=negative,
        ),
    )
    if result is None:
        return True

    await status_message.delete()
    await _send_and_store_result(message, pending["chat_id"], storage, result)
    return True


async def _consume_awaiting_upscale_custom(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"send the denoise/tile strength" entry (see
    `postprocess_callback`'s `UPSCALE_CUSTOM_CALLBACK_KIND` branch), consume
    the incoming text as that one-shot override and run the upscale,
    returning True. Otherwise return False so the caller (`generate_message`)
    treats the text as a normal generation prompt instead. Mirrors
    `_consume_awaiting_stream_prompt`, but runs the post-processing pass
    itself rather than handing off to a shared starter — there's no other
    caller for "upscale with an explicit denoise/tile-strength override" to
    share it with. The already-large-image gate lives in
    `_run_upscale_with_overrides`, shared with "✏️ Prompt"."""
    message = update.effective_message
    result_id = pop_pending(context.chat_data, "awaiting_upscale_custom", message)
    if result_id is None:
        return False

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await message.reply_text("That image has expired — nothing to upscale.")
        return True

    full_params = _deserialize_generation_params(pending["base_params"])
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    tile_default, denoise_default = resolve_live_upscale_defaults(full_params.checkpoint, profiles)

    raw = (message_text(message) or "").strip()
    parsed = _parse_upscale_custom_input(raw, denoise_default, tile_default)
    if parsed is None:
        await message.reply_text(
            "Couldn't read that — send two numbers, e.g. `0.35 0.3` (denoise, "
            "then tile ControlNet strength; `-` keeps a value at its live default)."
        )
        return True
    denoise, tile_strength = parsed

    return await _run_upscale_with_overrides(
        message,
        context,
        result_id,
        denoise=denoise,
        tile_strength=tile_strength,
        prompt=None,
        negative=None,
    )


async def _consume_awaiting_upscale_prompt(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"send the replacement upscale prompt" entry (see
    `postprocess_callback`'s `UPSCALE_PROMPT_CALLBACK_KIND` branch), consume
    the incoming text as that one-shot prompt override and run the upscale,
    returning True; otherwise return False so `generate_message` treats it as
    a normal generation prompt. Unlike every other text-entry consumer here,
    the incoming text is allowed to be a whole multi-line prompt, and gets the
    same treatment a generation prompt gets before it reaches a CLIPTextEncode:
    the "---" negative split (see `_split_negative_prompt`), `$name` reference
    expansion, and `<ar:…>`/`<lora:…>` tags taken out — so the copiable
    as-typed-prompt reply that preceded it round-trips straight back in. That
    reply leaves out the profile prefixes, the character prompt and the LoRA
    trigger words, so `_build_upscale_prompt` folds them back in around the
    incoming text — rebuilt from the live profile rather than matched back
    into the stored built prompt, which has `$name`s expanded and tags
    stripped and so shares no reliable substring with what was shown. The
    entry only stays armed for `UPSCALE_PROMPT_ENTRY_TTL_SECONDS`; after that
    the message is the generation prompt it looks like, not an upscale."""
    message = update.effective_message
    entry = pop_pending(context.chat_data, "awaiting_upscale_prompt", message)
    if entry is None:
        return False
    result_id, armed_at = entry
    if time.time() - armed_at > UPSCALE_PROMPT_ENTRY_TTL_SECONDS:
        # Nobody meant "upscale this old image" when they typed a fresh
        # prompt an hour after tapping "✏️ Prompt" — say the entry expired and
        # let the caller generate from it like any other message.
        await message.reply_text(
            "That “✏️ Prompt” upscale request expired — using your message as a normal prompt."
        )
        return False

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await message.reply_text("That image has expired — nothing to upscale.")
        return True
    full_params = _deserialize_generation_params(pending["base_params"])
    profiles: list[ModelProfile] = context.bot_data["profiles"]

    raw = (message_text(message) or "").strip()
    if not raw:
        # A photo/sticker with no caption, or an empty message — nothing to
        # replace the prompt with. Re-arm and ask again rather than run the
        # upscale conditioned on nothing, which is never what was meant here.
        set_pending(context.chat_data, "awaiting_upscale_prompt", message, (result_id, armed_at))
        await message.reply_text("Send the prompt to upscale with (or `-` to keep the original).")
        return True
    # `<ar:…>` is meaningless for an upscale — the pixel dimensions are the
    # source's times 4, whatever the tag says.
    raw = strip_aspect_tags(raw) or ""
    # An `<ra>` is dropped rather than rolled: this pass refines the image the
    # user is looking at, and sliding some other artist's style into it isn't
    # what a re-upscale asks for. Told out loud like the `<lora:…>` case below,
    # since the tag was typed on purpose.
    raw_artist_tags = has_artist_tags(raw)
    raw = strip_artist_tags(raw) or ""
    if raw_artist_tags:
        await message.reply_text(
            "An upscale keeps the artist the image was made with — ignored <ra>."
        )
    # `<lora:…>` tags are taken out rather than left in the text: this pass
    # reuses the LoRAs the image was generated with (that's what makes the
    # refinement match), and raw "<lora:foo>" sitting in a CLIPTextEncode
    # conditions on nothing but noise. Say so, since the tag was typed on
    # purpose — including one brought back by a round-tripped copy, which the
    # as-typed reply does carry (see `GenerationParams.raw_positive_prompt`).
    raw, lora_tags = extract_lora_tags(raw)
    if lora_tags:
        await message.reply_text(
            "An upscale keeps the LoRAs the image was made with — ignored "
            + ", ".join(f"<lora:{tag.name}>" for tag in lora_tags)
            + "."
        )
    if not raw:
        # Nothing but tags in the message: ask again rather than upscale with
        # an empty prompt.
        set_pending(context.chat_data, "awaiting_upscale_prompt", message, (result_id, armed_at))
        await message.reply_text("Send the prompt to upscale with (or `-` to keep the original).")
        return True
    if raw == "-":
        # Explicit "keep the original prompt" — same upscale the "✅ Use
        # Defaults" tap runs.
        return await _run_upscale_with_overrides(
            message,
            context,
            result_id,
            denoise=None,
            tile_strength=None,
            prompt=None,
            negative=None,
        )

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id if update.effective_user else None
    positive, negative = _split_negative_prompt(raw)
    try:
        references = _reference_expander(storage, chat_id, user_id)
        positive, negative = references.expand(positive), references.expand(negative)
    except UnknownReferenceError as exc:
        # Same "what is saved" listing a generation prompt gets; keep the
        # entry armed so the name can be fixed and resent.
        set_pending(context.chat_data, "awaiting_upscale_prompt", message, (result_id, armed_at))
        await message.reply_text(str(exc))
        return True
    # The "+"-weight shorthand, after the `$name` expansion like every other
    # path; `-+blurry` only reads as a weighted negative because the split has
    # already taken the "-" off it.
    positive, negative = expand_plus_weights(positive), expand_plus_weights(negative)
    # A `---` block is a whole negative written out on purpose, so it replaces
    # the image's own; bare "-tag" tokens are shorthand and are appended to it
    # instead, exactly as they are when generating.
    explicit_block = bool(NEGATIVE_BLOCK_SEP_RE.search(raw))
    as_typed = _upscale_prompt_is_raw(full_params)
    if not positive and not negative:
        # A bare "---" (or nothing readable left of it): treat as "keep the
        # original prompts" rather than conditioning the pass on nothing.
        prompt_override = negative_override = None
    elif not positive:
        if explicit_block:
            # A leading `---` with nothing above it: replace just the
            # negative, keep the image's own positive prompt.
            negative_override = join_nonempty([negative, references.negatives]) or None
            prompt_override = None
        else:
            # "-blurry" alone reads as a token-negative with nothing left
            # over — taken literally instead of blanking the positive prompt.
            # (The "+"-weight expansion above can't reach it: a "+" right after
            # the "-" isn't at a token start, so this one case keeps the raw
            # text, exactly as it did before the shorthand existed.)
            prompt_override, negative_override = raw, None
    else:
        prompt_override = positive
        if explicit_block:
            negative_override = join_nonempty([negative, references.negatives]) or None
        else:
            negative_override = (
                join_nonempty([full_params.negative_prompt, negative, references.negatives])
                if negative or references.negatives
                else None
            )

    if as_typed:
        # The copy shown was only what the user typed, so put back around it
        # what `resolve_generation_params` folds in — profile prefixes, the
        # active character's prompt, this image's LoRA trigger words — and the
        # pass runs on the full prompt again. The bare "-tag" negative is left
        # out of that: it was already appended to the image's own negative,
        # which carries all of those.
        prompt_override, rebuilt_negative = _build_upscale_prompt(
            storage,
            chat_id,
            full_params,
            profiles,
            prompt_override,
            negative_override if explicit_block else None,
        )
        if explicit_block:
            negative_override = rebuilt_negative

    return await _run_upscale_with_overrides(
        message,
        context,
        result_id,
        denoise=None,
        tile_strength=None,
        prompt=prompt_override,
        negative=negative_override,
    )


async def _consume_awaiting_kontext(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """If this chat is mid-"describe the edit" entry (see
    `postprocess_callback`'s `KONTEXT_CALLBACK_KIND` branch), run the incoming
    text as a FLUX.1 Kontext instruction against that image and return True;
    otherwise return False so `generate_message` treats it as a prompt."""
    message = update.effective_message
    pending_entry = pop_pending(context.chat_data, "awaiting_kontext", message)
    if pending_entry is None:
        return False
    # `mask_png` (the 4th slot) is the painted region from the "🎨 Paint a
    # region" flow — see `_ask_kontext_painted_instruction`; `*rest` keeps
    # entries written before that slot existed readable across a restart.
    result_id, prompt_message_id, from_original, *rest = pending_entry
    mask_png = rest[0] if rest else None

    instruction = (message_text(message) or "").strip()
    if not instruction:
        # Keep waiting rather than silently dropping the edit — otherwise
        # the next real instruction would be generated as a prompt instead.
        # The re-prompt replaces the original one, so only one is ever left
        # around to delete.
        await _delete_message_quietly(context.bot, message.chat_id, prompt_message_id)
        reprompt = await message.reply_text(
            "That was empty — describe the edit, or tap ❌ Cancel.",
            reply_markup=_kontext_cancel_keyboard(),
        )
        set_pending(
            context.chat_data,
            "awaiting_kontext",
            message,
            (result_id, reprompt.message_id, from_original, mask_png),
        )
        return True

    await _delete_message_quietly(context.bot, message.chat_id, prompt_message_id)

    storage: Storage = context.bot_data["storage"]
    pending = storage.get_pending_result(result_id)
    if pending is None:
        await message.reply_text("That image has expired — nothing to edit.")
        return True

    source_file_id, source_filename = pending["file_id"], pending["filename"]
    if from_original:
        redo = storage.get_kontext_redo(result_id)
        if redo is None:
            await message.reply_text("That Kontext edit has expired — nothing to redo.")
            return True
        source_file_id, source_filename = redo["source_file_id"], redo["source_filename"]

    await _run_kontext_and_send(
        message,
        context,
        pending["chat_id"],
        source_file_id,
        source_filename,
        _deserialize_generation_params(pending["base_params"]),
        instruction,
        mask_png=mask_png,
    )
    return True


async def _ask_kontext_instruction(
    message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    result_id: str,
    *,
    from_original: bool,
    previous: str | None = None,
    mask_png: bytes | None = None,
) -> None:
    """Ask for a Kontext instruction as a follow-up message. `from_original`
    (the "✏️ New prompt" redo) makes `_consume_awaiting_kontext` edit the
    `kontext_redo` row's pre-edit source instead of `result_id`'s own image;
    `previous` is that row's instruction, shown (and copyable, when it fits
    Telegram's cap) so it can be tweaked rather than retyped. `mask_png` is
    a "🎨 Paint a region" edit's already-drawn mask — carried in the pending
    entry so `_consume_awaiting_kontext` runs the crop-and-stitch edit on
    it, and only changes the wording here."""
    if mask_png is not None:
        if previous is None:
            text = (
                "🪄 Kontext Edit — area painted. Now describe the change to make "
                'there, e.g. "change the jacket to red leather". Only the painted '
                "area will change, and the result comes back at this image's "
                "full size."
            )
        else:
            text = (
                "✏️ Redo with a new prompt — describe the change to make in the "
                "painted area of the original image instead.\n\n"
                f"Previous prompt:\n{previous}"
            )
    elif previous is None:
        text = (
            "🪄 Kontext Edit — describe the change in plain English. Be specific "
            'and say what to keep, e.g. "Change the jacket to red leather while '
            'keeping the face, pose and background unchanged". The result comes '
            "back at ~1MP whatever this image's size."
        )
    else:
        text = (
            "✏️ Redo with a new prompt — describe the change to make to the "
            f"original image instead.\n\nPrevious prompt:\n{previous}"
        )
    prompt_message = await message.reply_text(
        text, reply_markup=_kontext_cancel_keyboard(copy_text=previous)
    )
    # The prompt message's id rides along so `_consume_awaiting_kontext`
    # can delete it once the edit starts — it's served its purpose, and
    # a stale Cancel button left under it would only confuse.
    set_pending(
        context.chat_data,
        "awaiting_kontext",
        message,
        (result_id, prompt_message.message_id, from_original, mask_png),
    )


async def _ask_kontext_painted_instruction(
    application: Application,
    chat_id: int,
    message_thread_id: int | None,
    result_id: str,
    mask_png: bytes,
) -> None:
    """Fallback for a "🎨 Paint a region" Kontext job whose borrowed
    "✏️ Detail Prompt" editor came back with the positive field blank
    (`_process_one_inpaint_job`) — the mask is in hand but the instruction
    isn't, so ask for it in chat and park the mask in the same
    `awaiting_kontext` pending entry the whole-image flow uses, as its 4th
    slot. `chat_data` comes from `application.chat_data` because the poller
    has no `ContextTypes.DEFAULT_TYPE` of its own; it's the same dict
    `generate_message`'s `_consume_awaiting_kontext` pops, and like every
    other pending entry a restart drops it (the mask with it — by then the
    relay's job row is gone too, so redrawing is the only way back either
    way)."""
    prompt_message = await application.bot.send_message(
        chat_id,
        "🪄 Kontext Edit — area painted. Now describe the change to make there, "
        'e.g. "change the jacket to red leather". Only the painted area will '
        "change, and the result comes back at this image's full size.",
        reply_markup=_kontext_cancel_keyboard(),
        message_thread_id=message_thread_id,
    )
    # `Application.chat_data` is a `MappingProxyType` over a `defaultdict` —
    # no `setdefault` on the proxy, but plain `[chat_id]` indexing goes
    # through the defaultdict factory and creates the per-chat dict.
    chat_data: dict[str, Any] = application.chat_data[chat_id]
    set_pending(
        chat_data,
        "awaiting_kontext",
        prompt_message,
        (result_id, prompt_message.message_id, False, mask_png),
    )


async def _run_kontext_and_send(
    message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    source_file_id: str,
    source_filename: str,
    full_params: GenerationParams,
    instruction: str,
    *,
    mask_png: bytes | None = None,
) -> None:
    """Run `instruction` as a Kontext edit on the source image and reply
    with the result plus the "🔁 Same prompt"/"✏️ New prompt" redo row — shared by the first
    edit (`_consume_awaiting_kontext`) and every redo, which always pass
    the original pre-edit source so a redo retries the edit rather than
    stacking a second one on top of it. `mask_png` is a "🎨 Paint a region"
    edit's mask: it selects `generation.kontext_edit`'s crop-and-stitch path
    and is stored on the redo row, so both redo buttons replay the same
    region."""
    settings: Settings = context.bot_data["settings"]
    client: ComfyClient = context.bot_data["comfy_client"]
    storage: Storage = context.bot_data["storage"]

    label = "Kontext editing"
    status_message = await start_reply_status(context.bot_data, message, f"{label}…")

    async def fetch_and_edit() -> GeneratedImage:
        # The source download runs inside `_run_reporting_errors` too, so a
        # failed fetch is reported on this status message like any other
        # Kontext failure rather than as the bot-wide generic error.
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            source_filename,
            source_file_id,
            on_fallback=_source_fallback_notifier(message),
        )
        return await kontext_edit(
            client,
            source_bytes,
            source_filename,
            full_params,
            instruction,
            files=_kontext_model_files(settings),
            params=KontextParams(
                steps=settings.flux_kontext_steps, guidance=settings.flux_kontext_guidance
            ),
            mask_png=mask_png,
            on_progress=_make_progress_callback(status_message, label),
        )

    result = await _run_reporting_errors(
        status_message, "Kontext edit", "Kontext edit", fetch_and_edit()
    )
    if result is None:
        return

    await status_message.delete()
    result_id = uuid.uuid4().hex[:12]
    if mask_png is not None:
        result = _kontext_painted_result(result, result_id)
    await _send_and_store_result(
        message,
        chat_id,
        storage,
        result,
        result_id=result_id,
        extra_keyboard_rows=[_kontext_redo_row(result_id)],
    )
    storage.store_kontext_redo(result_id, source_file_id, source_filename, instruction, mask_png)


def _kontext_painted_result(result: GeneratedImage, result_id: str) -> GeneratedImage:
    """Rename a painted-region Kontext result to a
    `TELEGRAM_ONLY_FILENAME_PREFIX` name. The bytes sent to Telegram are the
    full stitched image, but the `filename` it would otherwise carry is
    ComfyUI's output name for the ~1MP *crop* Kontext ran on — and
    `_fetch_source_image` prefers ComfyUI's `/view` copy, so every later
    post-process / Kontext / mask-editor / download tap on the stitched
    result would silently work on the crop instead. (Uploading the stitched
    PNG wouldn't help either: that lookup only checks ComfyUI's `output`
    folder, never `input` — the Telegram copy is the only complete one.)"""
    return replace(result, filename=f"{TELEGRAM_ONLY_FILENAME_PREFIX}kontext_{result_id}.png")


def _kontext_redo_row(result_id: str) -> list[InlineKeyboardButton]:
    """The "🔁 Same prompt"/"✏️ New prompt" row under every Kontext result —
    shared by the `Message`-based flow and the poller's
    `_run_kontext_and_send_bot`."""
    return [
        InlineKeyboardButton(
            "🔁 Same prompt", callback_data=f"pp:{KONTEXT_REDO_CALLBACK_KIND}:{result_id}"
        ),
        InlineKeyboardButton(
            "✏️ New prompt", callback_data=f"pp:{KONTEXT_REDO_NEW_CALLBACK_KIND}:{result_id}"
        ),
    ]


#: `_bg_removal_model_state` outcomes — plain strings so the tap handler can
#: pick the matching user-facing hint.
_BG_REMOVAL_STAGED = "staged"
_BG_REMOVAL_UNSTAGED = "unstaged"
_BG_REMOVAL_NODE_MISSING = "node-missing"
_BG_REMOVAL_UNKNOWN = "unknown"


async def _bg_removal_model_state(client: ComfyClient) -> str:
    """What the ComfyUI side says about `BG_REMOVAL_MODEL`: the
    `LoadBackgroundRemovalModel` combo is built from
    `models/background_removal/`, so the weights being in that list is the
    staging check. Checked at tap time rather than by gating the keyboard,
    same trade `FIX_DRAW_CALLBACK_KIND` makes with the relay URL: this
    keyboard has no `Settings` to consult, and this isn't a `Settings`
    value at all — it's the other machine's folder.
    `_BG_REMOVAL_UNKNOWN` (a `/object_info` hiccup) is *not* treated as
    missing: we can't tell, and ComfyUI's own queue-time validation would
    say so anyway. `_BG_REMOVAL_NODE_MISSING` is kept apart from
    `_BG_REMOVAL_UNSTAGED` on purpose: staging a file won't help there,
    the node type itself is absent, so the honest answer is "newer
    ComfyUI" instead of a raw queue-time validation error."""
    try:
        options = await client.list_background_removal_models()
    except NodeNotInstalledError:
        logger.warning("This ComfyUI has no LoadBackgroundRemovalModel node", exc_info=True)
        return _BG_REMOVAL_NODE_MISSING
    except (ComfyUIError, aiohttp.ClientError, TimeoutError):
        logger.warning("Couldn't read LoadBackgroundRemovalModel info", exc_info=True)
        return _BG_REMOVAL_UNKNOWN
    return _BG_REMOVAL_STAGED if BG_REMOVAL_MODEL in options else _BG_REMOVAL_UNSTAGED


def _outline_width_keyboard(result_id: str) -> InlineKeyboardMarkup:
    """The Thin/Medium/Thick choice under a "⭕ Outline" tap — one row off
    `OUTLINE_WIDTH_CALLBACK_KINDS`, so labels and callback kinds can't drift
    apart, plus a "↩ Cancel" that re-shows the image's keyboard via
    `BACK_CALLBACK_KIND` like every other back tap here (page 1 — the page
    swap doesn't remember which page the tap came from)."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(label, callback_data=f"pp:{kind}:{result_id}")
                for kind, (_, label) in OUTLINE_WIDTH_CALLBACK_KINDS.items()
            ],
            [
                InlineKeyboardButton(
                    "↩ Cancel", callback_data=f"pp:{BACK_CALLBACK_KIND}:{result_id}"
                )
            ],
        ]
    )


def _to_telegram_sticker(png: bytes) -> bytes | None:
    """Re-encode a transparent PNG as a Telegram sticker file: square WebP,
    both sides exactly 512px (Telegram's spec for static stickers), under
    `TELEGRAM_STICKER_SIZE_LIMIT` — the same 512px square Telegram also
    renders in-chat with the transparency intact, unlike a `sendPhoto`
    copy. The subject is centred by padding the shorter side onto a
    transparent square rather than squashing it; the sticker pass's white
    outline can touch the image edge (the outline grows past the subject,
    and ComfyUI keeps the canvas at the source size), so a plain resize
    would clip it.

    Quality ladder down from 90 until the file fits; if even the lowest
    rung is over the cap the last attempt is returned anyway and the
    caller's send decides. Returns None if Pillow can't decode the PNG at
    all — the caller then skips the sticker copy and the transparent PNG
    document still goes out.

    The centring `paste` must stay mask-less. `paste(im, offset, im)`
    blends the source *through* its own alpha into the canvas, which
    multiplies the RGB by alpha and squares the alpha — a soft edge
    `(200,200,200,128)` arrives as `(100,100,100,64)`. That darkened RGB
    under the surviving alpha is the dark halo around cutout stickers
    (and it thins the soft edge twice over). The canvas starts fully
    transparent, so a plain copy-paste is exact. `resize` then needs no
    manual premultiply either: Pillow resizes RGBA through its
    premultiplied `RGBa` variant internally, so it does not bleed the
    black ComfyUI leaves under transparent pixels."""
    try:
        with Image.open(io.BytesIO(png)) as im:
            im = im.convert("RGBA")
            width, height = im.size
            side = max(width, height)
            canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            canvas.paste(im, ((side - width) // 2, (side - height) // 2))
            canvas = canvas.resize((512, 512), Image.LANCZOS)
        for quality in (90, 75, 60, 45, 30):
            buf = io.BytesIO()
            canvas.save(buf, format="WEBP", quality=quality, method=6)
            if buf.tell() <= TELEGRAM_STICKER_SIZE_LIMIT:
                break
        return buf.getvalue()
    except Exception:
        logger.warning("Couldn't re-encode sticker PNG as WebP", exc_info=True)
        return None


def _has_alpha(data: bytes) -> bool:
    """True when an image is actually see-through — not merely carrying an
    alpha channel (an uploaded screenshot is RGBA and fully opaque, and
    offering Outline for that would outline the whole rectangle). Used by
    the "⭕ Outline" tap to say so *before* queueing: an opaque source's
    `LoadImage` MASK output is all-black (no alpha), the `InvertMask`
    turns that into white-everywhere, and the "border" becomes the full
    canvas."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            if not (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
                return False
            return im.convert("RGBA").getchannel("A").getextrema()[0] < 255
    except OSError:
        return False


async def _run_cutout_and_send(
    query,
    context: ContextTypes.DEFAULT_TYPE,
    pending: dict,
    full_params: GenerationParams,
    result_id: str,
    outline_fraction: float | None,
) -> None:
    """Shared tail of the two transparent-PNG buttons. `outline_fraction`
    None means "✂️ Remove BG" (BiRefNet cutout of the source); a fraction
    means "⭕ Outline" — a white border of that fraction of the shorter
    image side (capped at `_OUTLINE_MAX_PX`, see that constant) grown
    around the source's own alpha, no segmentation.

    Both feed `_send_cutout_pair`; errors are reported through the status
    message like every other post-processing pass."""
    client: ComfyClient = context.bot_data["comfy_client"]
    storage: Storage = context.bot_data["storage"]
    anchor = query.message
    label = "Outline" if outline_fraction is not None else "Background removal"
    status_message = await start_reply_status(
        context.bot_data,
        anchor,
        "Adding outline…" if outline_fraction is not None else "Removing background…",
    )

    async def _download_and_run() -> GeneratedImage:
        source_bytes = await _fetch_source_image(
            client,
            context.bot,
            pending["filename"],
            pending["file_id"],
            on_fallback=_source_fallback_notifier(anchor),
        )
        if outline_fraction is None:
            return await remove_background(
                client,
                source_bytes,
                pending["filename"],
                full_params,
                on_progress=_make_progress_callback(status_message, label),
            )
        with Image.open(io.BytesIO(source_bytes)) as im:
            outline_px = min(_OUTLINE_MAX_PX, max(1, round(outline_fraction * min(im.size))))
        return await add_sticker_outline(
            client,
            source_bytes,
            pending["filename"],
            full_params,
            outline_px,
            on_progress=_make_progress_callback(status_message, label),
        )

    result = await _run_reporting_errors(status_message, label, "cutout", _download_and_run())
    if result is None:
        return

    await status_message.delete()
    await _send_cutout_pair(anchor, pending, storage, result)


async def _run_crop_and_send(
    query,
    context: ContextTypes.DEFAULT_TYPE,
    pending: dict,
    full_params: GenerationParams,
    source_bytes: bytes,
) -> None:
    """The "🔲 Crop" button: cut the transparent margin around an already
    transparent subject while keeping the source's aspect ratio
    (`generation.crop_transparent_margins`).

    Not folded into `_run_cutout_and_send` even though the send is identical:
    that function's reason to exist is the ComfyUI round-trip — fetch,
    upload, queue, collect, progress events — and none of that happens here.
    Cropping a known alpha channel is geometry, so the caller hands over the
    bytes it already needed for the `_has_alpha` gate and this is just the
    Pillow call plus `_send_cutout_pair`. The status message still brackets
    the work (the source fetch above it is the slow part) and errors are
    reported into it like everywhere else — which is why the failure path
    can't share `_run_reporting_errors` here: that returns None for
    "already reported", and this pass has a second, non-error reason to
    return nothing at all.

    The rename below is the one genuinely new thing. Both other cutout passes
    come back with a ComfyUI output filename, and `_fetch_source_image`
    prefers ComfyUI's `/view` copy — for a crop no such file was ever
    written, so the row gets `TELEGRAM_ONLY_FILENAME_PREFIX` (same reasoning
    as `_kontext_painted_result`) and a follow-up Outline tap reads
    Telegram's lossless document copy instead of walking into a failed
    lookup and its fallback notice.

    `source_bytes` is the source's own PNG, alpha intact."""
    storage: Storage = context.bot_data["storage"]
    anchor = query.message
    status_message = await start_reply_status(context.bot_data, anchor, "Cropping…")

    # The prefix is stripped from the *source* name before it is reused in the
    # result name, so cropping an uploaded edit (`tgonly_edited_…`) yields
    # `tgonly_cropped_edited_…` rather than stacking a second prefix — every
    # reader here only checks `startswith`, but the name is what the user sees
    # as the Telegram document filename.
    source_filename = (
        pending["filename"]
        .removeprefix(TELEGRAM_ONLY_FILENAME_PREFIX)
        .removeprefix(INPUT_DIR_FILENAME_PREFIX)
    )
    try:
        cropped = await asyncio.to_thread(
            crop_transparent_margins, source_bytes, source_filename, full_params
        )
    except Exception:
        logger.exception("Unexpected error during crop")
        await status_message.edit_text("Crop failed with an unexpected error.")
        return
    if cropped is None:
        # two different dead ends answer with the same None: nothing in the
        # image to frame at all (a cutout where BiRefNet found no subject), and
        # a subject the aspect lock cannot frame any tighter
        reason = await asyncio.to_thread(crop_block_reason, source_bytes)
        await status_message.edit_text(
            "🔲 Nothing to crop — there is nothing in this image to frame."
            if reason == "empty"
            else "🔲 Nothing to crop — the subject already fills the frame at this aspect "
            "ratio; getting any tighter would mean changing the ratio."
        )
        return

    await status_message.delete()
    await _send_cutout_pair(
        anchor,
        pending,
        storage,
        replace(cropped, filename=f"{TELEGRAM_ONLY_FILENAME_PREFIX}{cropped.filename}"),
    )


async def _send_cutout_pair(
    anchor: Message,
    pending: dict,
    storage: Storage,
    result: GeneratedImage,
) -> None:
    """Send a transparent-PNG result in both shapes: the real Telegram
    sticker (512px WebP, for forwarding and quick visual judging) first,
    then the full-resolution PNG as a document with the usual
    post-processing keyboard below it — preview on top, working buttons
    right under the thumb. That order is safe because the sticker send is
    fully wrapped in a try/except: a failing sticker send must never take
    the PNG or its `pending_result` row down with it, order be damned.
    (The converse is deliberately not handled: if the PNG send itself
    fails, the already-sent sticker is orphaned — same send-then-store
    shape as every other result here, since the row needs the sent
    message's `file_id` and a failed send surfaces through the caller's
    error handler like everywhere else.)

    The PNG deliberately goes through `_send_and_store_result` with
    `force_document=True` — `sendPhoto` would JPEG-flatten the alpha away,
    both in-chat and in the stored `file_id` fallback — and the stored row
    keeps the source's `full_params`, so upscale/detailer/"📥 Download
    file"/the other cutout pass all work on it (against ComfyUI's own PNG
    copy via `_fetch_source_image`, alpha intact). The sticker message
    itself carries no keyboard: a sticker message can't hold the file the
    follow-up buttons need — but since Telegram renders stickers with
    transparency, it doubles as the quick check that a cutout actually
    worked."""
    sticker = await asyncio.to_thread(_to_telegram_sticker, result.data)
    if sticker is not None:
        try:
            await anchor.reply_sticker(sticker=io.BytesIO(sticker))
        except TelegramError:
            # BadRequest covers the likely cause (Telegram's 100KB cap —
            # `_to_telegram_sticker` returns the last ladder attempt even
            # when it can't get under the cap) but also invalid-file and
            # chat-level rejections, and FloodWait/network errors land here
            # too. None of them may cost the user the PNG, which goes out
            # either way below, so this is a note, not a failure.
            logger.warning("Telegram rejected the sticker send", exc_info=True)
            try:
                await anchor.reply_text(
                    "Telegram wouldn't take that as a sticker file (over its "
                    "100KB cap, most likely) — here's the full transparent PNG.",
                    disable_notification=True,
                )
            except TelegramError:
                # the note about the failed sticker must not itself become
                # a failure that eats the PNG below (FloodWait right after
                # the sticker send is exactly when this fires)
                logger.warning("Couldn't even deliver the sticker-failure note", exc_info=True)
    await _send_and_store_result(anchor, pending["chat_id"], storage, result, force_document=True)


async def _run_kontext_and_send_bot(
    application: Application,
    chat_id: int,
    message_thread_id: int | None,
    source_file_id: str,
    source_filename: str,
    full_params: GenerationParams,
    instruction: str,
    mask_png: bytes,
) -> None:
    """`_run_kontext_and_send`'s counterpart for the inpaint poller: a
    "🎨 Paint a region" job that came back with its instruction already in
    the reused "✏️ Detail Prompt" editor's positive field, so this runs
    unattended — no `Message`, no `ContextTypes.DEFAULT_TYPE`, status
    and result sent at `chat_id` directly (with `message_thread_id`
    threaded through, same as `_send_and_store_bot_result` requires). The
    mask is always set here — it came with the submission — and goes onto
    the redo row, so both redo buttons replay the same painted region."""
    settings: Settings = application.bot_data["settings"]
    client: ComfyClient = application.bot_data["comfy_client"]
    storage: Storage = application.bot_data["storage"]

    label = "Kontext editing"
    status_message = await start_chat_status(
        application.bot_data,
        application.bot,
        chat_id,
        f"{label} (painted region)…",
        message_thread_id=message_thread_id,
    )

    async def fetch_and_edit() -> GeneratedImage:
        source_bytes = await _fetch_source_image(
            client,
            application.bot,
            source_filename,
            source_file_id,
            on_fallback=_source_fallback_notifier_bot(application.bot, chat_id, message_thread_id),
        )
        return await kontext_edit(
            client,
            source_bytes,
            source_filename,
            full_params,
            instruction,
            files=_kontext_model_files(settings),
            params=KontextParams(
                steps=settings.flux_kontext_steps, guidance=settings.flux_kontext_guidance
            ),
            mask_png=mask_png,
            on_progress=_make_progress_callback(status_message, label),
        )

    result = await _run_reporting_errors(
        status_message, "Kontext edit", "Kontext edit", fetch_and_edit()
    )
    if result is None:
        return

    await status_message.delete()
    result_id = uuid.uuid4().hex[:12]
    result = _kontext_painted_result(result, result_id)
    await _send_and_store_bot_result(
        application.bot,
        chat_id,
        storage,
        result,
        message_thread_id=message_thread_id,
        result_id=result_id,
        extra_keyboard_rows=[_kontext_redo_row(result_id)],
    )
    storage.store_kontext_redo(result_id, source_file_id, source_filename, instruction, mask_png)


async def _delete_message_quietly(bot: Bot, chat_id: int, message_id: int) -> None:
    """Delete a bot message, ignoring the failure if it's already gone (or
    too old for Telegram to allow deleting) — tidying up is best-effort."""
    try:
        await bot.delete_message(chat_id, message_id)
    except BadRequest:
        logger.debug("Couldn't delete message %s in chat %s", message_id, chat_id)


def _kontext_model_files(settings: Settings) -> KontextModelFiles:
    """The Kontext model files from `Settings` — the one place their
    defaults live (`KontextModelFiles` has none of its own)."""
    return KontextModelFiles(
        unet=settings.flux_kontext_unet,
        clip_l=settings.flux_kontext_clip_l,
        t5xxl=settings.flux_kontext_t5xxl,
        vae=settings.flux_kontext_vae,
    )


def _kontext_mode_keyboard(result_id: str, *, allow_painted: bool) -> InlineKeyboardMarkup:
    """The follow-up to a "🪄 Kontext Edit" tap: whole-image edit or paint a
    region first. `allow_painted` is False when `Settings.inpaint_relay_url`
    isn't configured — unlike `_post_process_keyboard`, this one is built at
    tap time, where `Settings` is right there."""
    rows = [
        [
            InlineKeyboardButton(
                "🖼️ Whole image", callback_data=f"pp:{KONTEXT_WHOLE_CALLBACK_KIND}:{result_id}"
            )
        ]
    ]
    if allow_painted:
        rows.append(
            [
                InlineKeyboardButton(
                    "🎨 Paint a region",
                    callback_data=f"pp:{KONTEXT_PAINT_CALLBACK_KIND}:{result_id}",
                )
            ]
        )
    return InlineKeyboardMarkup(rows)


def _kontext_cancel_keyboard(copy_text: str | None = None) -> InlineKeyboardMarkup:
    """Attached to "🪄 Kontext Edit"'s "describe the change" follow-up, with
    a "📋 Copy previous" button too when `copy_text` fits Telegram's cap."""
    row = []
    if copy_text and len(copy_text) <= InlineKeyboardButtonLimit.MAX_COPY_TEXT:
        row.append(InlineKeyboardButton("📋 Copy previous", copy_text=CopyTextButton(copy_text)))
    row.append(InlineKeyboardButton("❌ Cancel", callback_data=KONTEXT_CANCEL_CALLBACK_DATA))
    return InlineKeyboardMarkup([row])


# --- /pose -------------------------------------------------------------------
#
# A chat's active OpenPose skeleton (`storage.chat_pose`, see `pose.py`), which
# every fresh generation in the chat then follows through the checkpoint
# profile's `pose_controlnet` until it's replaced or cleared. Sent as the next
# photo/file after `/pose`, or as a photo captioned `/pose`. Post-processing
# never uses it (the image already has the pose), and "🔁 Generate Again"
# replays whatever pose the image was made with, not the chat's current one.

_POSE_OFF_ARGS = {"off", "clear", "none", "reset"}

#: The canvas a pose drawn from scratch starts on, when there's no pose to
#: take a size from — SDXL's usual portrait. The editor can change it.
_DEFAULT_POSE_CANVAS = (832, 1216)

_POSE_DETECTION_UNAVAILABLE = (
    "Pose detection isn't set up on this bot (POSE_DETECTOR_PATH/POSE_ESTIMATOR_PATH — "
    "see env.example)."
)


def _pose_detection_available(settings: Settings) -> bool:
    """Whether both DWPose model files are staged (see `pose_detect.py`)."""
    return settings.pose_detector_path.is_file() and settings.pose_estimator_path.is_file()


def _pose_edit_label(settings: Settings, storage: Storage, chat_id: int) -> str | None:
    """The editor button's label for this chat's pose: "✏️ Edit pose" when
    it has keypoints to edit, "🦴 Pose editor" (start a new one — over the
    current skeleton image, if there is one) otherwise. None when there's
    no relay to host the editor."""
    if not settings.inpaint_relay_url:
        return None
    pose_json, _ = storage.get_pose_source(chat_id)
    return "✏️ Edit pose" if pose_json else "🦴 Pose editor"


def _pose_keyboard(
    *,
    has_pose: bool,
    waiting: bool,
    edit_label: str | None = None,
    strength: float | None = None,
) -> InlineKeyboardMarkup:
    """Under `/pose`'s replies: open the editor, set the strength (given
    `strength`, the chat's current one), clear the active pose, and/or stop
    waiting for an upload."""
    row = []
    if edit_label is not None:
        row.append(InlineKeyboardButton(edit_label, callback_data=POSE_EDIT_CALLBACK_DATA))
    if has_pose:
        row.append(
            InlineKeyboardButton(
                "🗑 Clear pose",
                callback_data=POSE_CLEAR_CALLBACK_DATA,
                style=KeyboardButtonStyle.DANGER,
            )
        )
    if waiting:
        row.append(InlineKeyboardButton("❌ Cancel", callback_data=POSE_CANCEL_CALLBACK_DATA))
    rows = [row] if row else []
    if has_pose and strength is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    f"🎚 Strength {strength:g}",
                    callback_data=f"{POSE_STRENGTH_CALLBACK_PREFIX}{POSE_STRENGTH_CHAT_TARGET}",
                )
            ]
        )
    return InlineKeyboardMarkup(rows)


async def pose_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/pose` — wait for the next photo/file as this chat's pose (showing
    the current one, if any); `/pose off` clears it."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    message = update.effective_message
    chat_id = update.effective_chat.id
    storage: Storage = context.bot_data["storage"]
    parts = (message.text or "").split(maxsplit=1)
    arg = parts[1].strip().lower() if len(parts) > 1 else ""

    if arg in _POSE_OFF_ARGS:
        pop_pending(context.chat_data, "awaiting_pose", message)
        had_pose = storage.get_pose(chat_id) is not None
        storage.clear_pose(chat_id)
        await message.reply_text("🦴 Pose cleared." if had_pose else "No pose was set.")
        return

    set_pending(context.chat_data, "awaiting_pose", message, True)
    current = storage.get_pose(chat_id)
    if _pose_detection_available(settings):
        source = (
            "Send a picture of people posing as your next photo or file — I'll find their "
            "poses — or a ready-made OpenPose skeleton (coloured limbs on black)"
        )
    else:
        source = "Send an OpenPose skeleton (coloured limbs on black) as your next photo or file"
    instructions = (
        f"{source}, and every image in this chat will follow it until you clear it with "
        "/pose off. Works with regional prompts too: write [left]/[right] for the "
        "people in the pose. Tip: send a photo with the caption /pose to set it in one go."
    )
    edit_label = _pose_edit_label(settings, storage, chat_id)
    if edit_label is not None:
        instructions += f"\n\nOr tap {edit_label} to place the skeletons by hand."
    if current is None:
        await message.reply_text(
            instructions,
            reply_markup=_pose_keyboard(has_pose=False, waiting=True, edit_label=edit_label),
        )
        return
    strength = _chat_pose_strength(storage, context.bot_data["profiles"], chat_id)
    await message.reply_photo(
        current,
        caption=f"🦴 This is the current pose (strength {strength:g}).\n\n{instructions}",
        reply_markup=_pose_keyboard(
            has_pose=True, waiting=True, edit_label=edit_label, strength=strength
        ),
    )


def _pose_captioned(message: Message) -> bool:
    """Whether `message`'s caption claims it as a pose upload (`/pose`, or
    `/pose <anything>`) — the caption-side twin of the `awaiting_pose`
    pending state, shared by `_consume_pose_upload` and the up-front pose
    checks in `sticker_message`."""
    caption = (message.caption or "").strip().lower()
    return caption == "/pose" or caption.startswith(("/pose ", "/pose@"))


async def _consume_pose_upload(
    update: Update, context: ContextTypes.DEFAULT_TYPE, file_id: str, *, data: bytes | None = None
) -> bool:
    """If this upload is meant as a pose — `/pose` is waiting for one in this
    topic, or it's captioned `/pose` — make it the chat's pose and return
    True. Otherwise False, and `photo_message`/`document_message` carry on
    as usual. A rendered skeleton is used as-is; anything else goes through
    pose detection (`_set_pose_from_image`) when it's set up. `data` skips
    the re-download for callers that already hold the bytes (`sticker_message`
    passes its transparency-flattened copy — the detector needs opaque
    pixels)."""
    message = update.effective_message
    captioned = _pose_captioned(message)
    if not pop_pending(context.chat_data, "awaiting_pose", message) and not captioned:
        return False

    chat_id = update.effective_chat.id
    settings: Settings = context.bot_data["settings"]
    storage: Storage = context.bot_data["storage"]
    if data is None:
        data = await _download_telegram_file(context.bot, file_id)
    try:
        pose_png = normalize_pose_image(data)
    except PoseImageError as exc:
        if _pose_detection_available(settings):
            await _set_pose_from_image(message, context, chat_id, data, file_id)
            return True
        set_pending(context.chat_data, "awaiting_pose", message, True)
        await message.reply_text(
            f"⚠️ {exc}", reply_markup=_pose_keyboard(has_pose=False, waiting=True)
        )
        return True

    storage.set_pose(chat_id, pose_png)
    width, height = pose_size(pose_png)
    text = _pose_set_text(
        storage,
        context.bot_data["profiles"],
        chat_id,
        f"🦴 Pose set ({width}x{height}). Images in this chat now follow it and take its "
        "aspect ratio, until /pose off.",
    )
    await message.reply_text(
        text,
        reply_markup=_pose_keyboard(
            has_pose=True, waiting=False, edit_label=_pose_edit_label(settings, storage, chat_id)
        ),
    )
    return True


def _pose_set_text(storage: Storage, profiles: list[ModelProfile], chat_id: int, text: str) -> str:
    """`text` announcing a new pose, plus a warning if the chat's checkpoint
    can't follow one."""
    checkpoint = storage.get_checkpoint(chat_id)
    if checkpoint is not None:
        profile = resolve_profile(checkpoint, profiles)
        if profile is None or not profile.pose_controlnet:
            text += f"\n\n{_pose_unsupported_note(checkpoint, profile)}"
    return text


def _people_count(pose: Pose) -> str:
    count = len(pose.people)
    return "1 person" if count == 1 else f"{count} people"


def _store_pose(
    storage: Storage, chat_id: int, pose: Pose, background_file_id: str | None
) -> bytes:
    """Render `pose` and make it the chat's pose, keypoints and background
    included (for "✏️ Edit pose"). Returns the rendered skeleton."""
    pose_png = render_pose(pose)
    storage.set_pose(
        chat_id, pose_png, pose_json=pose.to_json(), background_file_id=background_file_id
    )
    return pose_png


async def _set_pose_from_image(
    message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    image_bytes: bytes,
    file_id: str,
) -> None:
    """Detect everyone's pose in an image (an upload to `/pose`, or a
    generated image's "🦴 Copy pose") and make it the chat's pose, replying
    with the skeleton and an "✏️ Edit pose" button. `file_id` is the image
    on Telegram, kept as the editor's background. When nobody is found the
    editor opens straight away over the image with one default figure to
    place by hand, since that's the only way forward (no relay: just say
    so)."""
    settings: Settings = context.bot_data["settings"]
    storage: Storage = context.bot_data["storage"]
    status = await message.reply_text("🦴 Finding poses…", disable_notification=True)
    try:
        pose = await asyncio.to_thread(
            detect_poses, image_bytes, settings.pose_detector_path, settings.pose_estimator_path
        )
    except Exception:
        logger.exception("Pose detection failed")
        await status.edit_text("⚠️ Pose detection failed — see the bot's log.")
        return

    if not pose.people:
        if not settings.inpaint_relay_url:
            await status.edit_text("Couldn't find anyone in that image — the pose is unchanged.")
            return
        start = Pose(pose.width, pose.height, (default_person(pose.width, pose.height),))
        await _open_pose_editor(
            status,
            context,
            chat_id,
            message.message_thread_id,
            start,
            background=image_bytes,
            background_file_id=file_id,
            prompt=(
                "Couldn't find anyone in that image. Drag the skeleton over the person "
                "yourself, then tap Done in the editor:"
            ),
        )
        return

    pose_png = _store_pose(storage, chat_id, pose, file_id)
    await _delete_message_quietly(context.bot, chat_id, status.message_id)
    await message.reply_photo(
        pose_png,
        caption=_pose_set_text(
            storage,
            context.bot_data["profiles"],
            chat_id,
            f"🦴 Pose found ({_people_count(pose)}). Images in this chat now follow it and "
            "take its aspect ratio, until /pose off.",
        ),
        reply_markup=_pose_keyboard(
            has_pose=True, waiting=False, edit_label=_pose_edit_label(settings, storage, chat_id)
        ),
    )


def _blank_pose_background(width: int, height: int) -> bytes:
    """A black image for the editor to draw a pose on when there's nothing
    to trace over."""
    out = io.BytesIO()
    Image.new("RGB", (width, height), "black").save(out, format="PNG")
    return out.getvalue()


async def _open_pose_editor(
    status_message: Message,
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    message_thread_id: int | None,
    pose: Pose,
    *,
    background: bytes | None,
    background_file_id: str | None,
    prompt: str = "Drag the joints into place, then tap Done in the editor:",
) -> None:
    """Upload `pose` (and the image to trace it over, if any) to inpaint_relay
    as a `mode="pose"` job and turn `status_message` into the button opening
    its skeleton editor (`static/pose.html`). The result comes back through
    `poll_inpaint_jobs` -> `_run_pose_job`. The canvas starts at `pose`'s
    size; the editor can change its shape, fitting the background inside
    (black around it, never stretched), so a submitted pose's canvas needn't
    match the background's aspect — the page re-fits it the same way when
    the pose is reopened."""
    settings: Settings = context.bot_data["settings"]
    storage: Storage = context.bot_data["storage"]
    meta = {
        "mode": POSE_JOB_KIND,
        "pose": json.loads(pose.to_json()),
        "pose_has_background": background is not None,
    }
    image = (
        background if background is not None else _blank_pose_background(pose.width, pose.height)
    )
    try:
        token = await _relay_create_job(settings, image, meta=meta)
    except Exception:
        logger.exception("Failed to create inpaint_relay pose job")
        await status_message.edit_text("Couldn't reach the editor server — try again later.")
        return
    storage.store_inpaint_job(
        token,
        "",
        chat_id,
        message_thread_id,
        kind=POSE_JOB_KIND,
        editor_message_id=status_message.message_id,
        background_file_id=background_file_id,
    )
    await status_message.edit_text(
        prompt,
        reply_markup=InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        "🦴 Open pose editor",
                        web_app=WebAppInfo(url=f"{settings.inpaint_relay_url}/jobs/{token}"),
                        style=KeyboardButtonStyle.SUCCESS,
                    )
                ]
            ]
        ),
    )


async def _open_pose_editor_for_chat(message: Message, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/pose`'s editor button: open the chat's current pose in the editor —
    its keypoints over the image they were taken from, when it has them.
    A pose uploaded as a skeleton image has no keypoints, so the editor
    starts a default figure over that skeleton to trace; with no pose at
    all, a default figure on black."""
    settings: Settings = context.bot_data["settings"]
    storage: Storage = context.bot_data["storage"]
    chat_id = message.chat.id
    if not settings.inpaint_relay_url:
        await message.reply_text("The pose editor isn't configured on this bot.")
        return

    pose_json, background_file_id = storage.get_pose_source(chat_id)
    pose: Pose | None = None
    background: bytes | None = None
    if pose_json:
        try:
            pose = parse_pose_json(pose_json)
        except PoseDataError:
            logger.warning("Stored pose for chat %s doesn't parse; starting over", chat_id)
    if pose is not None and background_file_id:
        try:
            background = await _download_telegram_file(context.bot, background_file_id)
        except Exception:
            logger.warning("Couldn't fetch the pose's background image", exc_info=True)
            background_file_id = None
    if pose is None:
        current_png = storage.get_pose(chat_id)
        width, height = canvas_size(
            *(pose_size(current_png) if current_png else _DEFAULT_POSE_CANVAS)
        )
        pose = Pose(width, height, (default_person(width, height),))
        # Trace over an uploaded skeleton; it isn't a Telegram file of its
        # own, so there's nothing to keep as the background afterwards.
        background, background_file_id = current_png, None

    status = await message.reply_text("Opening the pose editor…", disable_notification=True)
    await _open_pose_editor(
        status,
        context,
        chat_id,
        message.message_thread_id,
        pose,
        background=background,
        background_file_id=background_file_id,
    )


async def _run_pose_job(
    application: Application, storage: Storage, job: dict[str, Any], result: dict[str, Any]
) -> None:
    """A submitted pose-editor job (`_process_one_inpaint_job`, after the
    `initData` check): validate the keypoints, make them the chat's pose
    and show the skeleton."""
    chat_id = job["chat_id"]
    message_thread_id = job["message_thread_id"]
    try:
        pose = parse_pose_json(result.get("pose") or "")
    except PoseDataError as exc:
        await application.bot.send_message(chat_id, f"⚠️ {exc}", message_thread_id=message_thread_id)
        return
    if not pose.people:
        await application.bot.send_message(
            chat_id,
            "That pose has nobody in it — kept the previous one.",
            message_thread_id=message_thread_id,
        )
        return

    settings: Settings = application.bot_data["settings"]
    pose_png = _store_pose(storage, chat_id, pose, job.get("background_file_id"))
    await application.bot.send_photo(
        chat_id,
        pose_png,
        caption=_pose_set_text(
            storage,
            application.bot_data["profiles"],
            chat_id,
            f"🦴 Pose set ({_people_count(pose)}, {pose.width}x{pose.height}). Images in this "
            "chat now follow it and take its aspect ratio, until /pose off.",
        ),
        reply_markup=_pose_keyboard(
            has_pose=True, waiting=False, edit_label=_pose_edit_label(settings, storage, chat_id)
        ),
        message_thread_id=message_thread_id,
    )


def _pose_unsupported_note(checkpoint: str, profile: ModelProfile | None) -> str:
    name = profile.display_name if profile else checkpoint
    return (
        f"⚠️ {name} has no pose ControlNet set up (pose_controlnet in its model "
        "profile), so it generates without the pose."
    )


#: How far (as a width/height ratio) an `<ar:…>` size may be from the
#: pose's own shape before `_pose_for_generation` warns about it — 64px
#: snapping alone moves a matching shape by a few percent.
_POSE_ASPECT_TOLERANCE = 0.05


async def _pose_for_generation(
    message: Message,
    storage: Storage,
    chat_id: int,
    profile: ModelProfile | None,
    size_overrides: dict[str, int] | None = None,
) -> bytes | None:
    """The chat's active pose, if the checkpoint about to generate can follow
    it. Says so in the chat when there's a pose it can't — and, when an
    `<ar:…>` tag's `size_overrides` (which win over the pose's shape) don't
    match the pose's shape, that the skeleton will be squeezed to fit."""
    pose_png = storage.get_pose(chat_id)
    if pose_png is None:
        return None
    if profile is None or not profile.pose_controlnet:
        checkpoint = storage.get_checkpoint(chat_id) or ""
        await message.reply_text(_pose_unsupported_note(checkpoint, profile))
        return None
    if size_overrides:
        pose_w, pose_h = pose_size(pose_png)
        ratio = (size_overrides["width"] / size_overrides["height"]) / (pose_w / pose_h)
        if abs(ratio - 1) > _POSE_ASPECT_TOLERANCE:
            await message.reply_text(
                f"🦴 The aspect tag wins over the pose's shape — the image is "
                f"{size_overrides['width']}x{size_overrides['height']}, so the skeleton "
                "gets squeezed or cropped to fit and limbs may come out off."
            )
    return pose_png


def _pose_label(label: str, pose_png: bytes | None) -> str:
    """The progress message's label, flagging a pose so a forgotten sticky
    one doesn't go unnoticed."""
    return f"{label} with pose 🦴" if pose_png is not None else label


async def pose_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/pose`'s "✏️ Edit pose", "🗑 Clear pose" and "❌ Cancel" buttons."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    pop_pending(context.chat_data, "awaiting_pose", query.message)
    if query.data == POSE_EDIT_CALLBACK_DATA:
        await query.answer()
        await _open_pose_editor_for_chat(query.message, context)
        return
    if query.data == POSE_CLEAR_CALLBACK_DATA:
        storage: Storage = context.bot_data["storage"]
        storage.clear_pose(query.message.chat.id)
        await query.answer("Pose cleared.")
        text = "🦴 Pose cleared."
    else:
        await query.answer("Cancelled.")
        text = "Cancelled — no new pose."
    try:
        await query.edit_message_reply_markup(InlineKeyboardMarkup([]))
    except BadRequest:
        pass
    await query.message.reply_text(text)


def _parse_pose_strength(raw: str) -> float | None:
    """A pose strength typed or carried in callback data, or None unless
    it's a number in (0, `POSE_STRENGTH_MAX`]."""
    try:
        value = float(raw.strip().replace(",", "."))
    except ValueError:
        return None
    return value if 0 < value <= POSE_STRENGTH_MAX else None


#: Separates several typed pose strengths: whitespace or ";", or a comma
#: followed by whitespace — a bare comma is a decimal one ("0,5").
_POSE_STRENGTHS_SEP_RE = re.compile(r"[\s;]+|,(?=\s)")


def _parse_pose_strengths(raw: str) -> list[float] | None:
    """One or more pose strengths typed in one message (`0.45 0.65`,
    `0.45, 0.65`), deduplicated lowest first, or None unless every one
    parses (`_parse_pose_strength`)."""
    tokens = [t for t in _POSE_STRENGTHS_SEP_RE.split(raw) if t]
    strengths = [_parse_pose_strength(t) for t in tokens]
    if not strengths or None in strengths:
        return None
    return sorted(set(strengths))


def _chat_pose_strength(storage: Storage, profiles: list[ModelProfile], chat_id: int) -> float:
    """The strength this chat's next image would use: its own pick, else
    the chat checkpoint's profile, else the profile field's default."""
    strength = storage.get_pose_strength(chat_id)
    if strength is not None:
        return strength
    checkpoint = storage.get_checkpoint(chat_id)
    profile = resolve_profile(checkpoint, profiles) if checkpoint else None
    if profile is not None:
        return profile.pose_controlnet_strength
    return ModelProfile.model_fields["pose_controlnet_strength"].default


def _selected_pose_strengths(selected: int) -> list[float]:
    """The `POSE_STRENGTH_PRESETS` ticked in a picker's `selected` bitmask
    (bit i = preset i), lowest first."""
    return [value for i, value in enumerate(POSE_STRENGTH_PRESETS) if selected >> i & 1]


def _parse_pose_strength_selection(raw: str) -> int | None:
    """A `POSE_STRENGTH_TOGGLE`/`POSE_STRENGTH_SEND` bitmask from callback
    data, or None if it isn't one."""
    try:
        selected = int(raw)
    except ValueError:
        return None
    return selected if 0 <= selected < 1 << len(POSE_STRENGTH_PRESETS) else None


def _pose_strength_keyboard(target: str, current: float, selected: int = 0) -> InlineKeyboardMarkup:
    """The "🦴 Pose strength…" picker: `POSE_STRENGTH_PRESETS` (the one
    matching `current` marked), then "✏️ Custom…"/"✖ Close". `target` is a
    `result_id` to re-render, or `POSE_STRENGTH_CHAT_TARGET`.

    The chat has one strength, so its presets apply on tap. An image's are
    checkboxes instead — several strengths to compare side by side — whose
    ticks (`selected`, a bitmask over the presets) ride in each button's
    callback data, like `_post_process_keyboard`'s page: a preset carries
    the mask it would toggle to (`POSE_STRENGTH_TOGGLE`), "▶ Send" the
    current one (`POSE_STRENGTH_SEND`, shown once anything is ticked) and
    "✏️ Custom…" too, so typed values add to the ticked ones."""
    prefix = f"{POSE_STRENGTH_CALLBACK_PREFIX}{target}:"
    multi = target != POSE_STRENGTH_CHAT_TARGET
    buttons = []
    for i, value in enumerate(POSE_STRENGTH_PRESETS):
        is_current = abs(value - current) < 1e-6
        label = f"• {value:g}" if is_current else f"{value:g}"
        if not multi:
            callback_data = f"{prefix}{value:g}"
        else:
            ticked = bool(selected >> i & 1)
            label = f"✅ {label}" if ticked else label
            callback_data = f"{prefix}{POSE_STRENGTH_TOGGLE}:{selected ^ 1 << i}"
        buttons.append(
            InlineKeyboardButton(
                label, callback_data=callback_data, style=_current_style(is_current)
            )
        )
    rows = [
        buttons[i : i + POSE_STRENGTH_PRESETS_PER_ROW]
        for i in range(0, len(buttons), POSE_STRENGTH_PRESETS_PER_ROW)
    ]
    custom_data = f"{prefix}{POSE_STRENGTH_CUSTOM}" + (f":{selected}" if multi else "")
    rows.append(
        [
            InlineKeyboardButton("✏️ Custom…", callback_data=custom_data),
            InlineKeyboardButton("✖ Close", callback_data=f"{prefix}{POSE_STRENGTH_CLOSE}"),
        ]
    )
    count = len(_selected_pose_strengths(selected))
    if multi and count:
        rows.append(
            [
                InlineKeyboardButton(
                    f"▶ Send ({count})",
                    callback_data=f"{prefix}{POSE_STRENGTH_SEND}:{selected}",
                    style=KeyboardButtonStyle.SUCCESS,
                )
            ]
        )
    return InlineKeyboardMarkup(rows)


async def pose_strength_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle a `ps:` tap (`POSE_STRENGTH_CALLBACK_PREFIX`): `ps:chat` (the
    `/pose` reply's "🎚 Strength" button) opens the picker for the chat;
    `ps:<target>:<value>` applies a pick (`_apply_pose_strength`), deleting
    the picker first; an image's multi-select picker instead re-ticks in
    place on `POSE_STRENGTH_TOGGLE` and applies every ticked strength on
    `POSE_STRENGTH_SEND`; `POSE_STRENGTH_CUSTOM` asks for typed value(s)
    (`_consume_awaiting_pose_strength`); `POSE_STRENGTH_CLOSE` just deletes
    the picker."""
    query = update.callback_query
    settings: Settings = context.bot_data["settings"]
    user_id = update.effective_user.id if update.effective_user else None
    if await reject_if_unauthorized_callback(query, user_id, settings):
        return

    storage: Storage = context.bot_data["storage"]
    chat_id = query.message.chat_id
    parts = query.data[len(POSE_STRENGTH_CALLBACK_PREFIX) :].split(":")
    target = parts[0]
    value = parts[1] if len(parts) > 1 else None

    if value == POSE_STRENGTH_CLOSE:
        await query.answer()
        await _delete_messages(context.bot, chat_id, [query.message.message_id])
        return
    if value is None:
        await query.answer()
        if storage.get_pose(chat_id) is None:
            await query.message.reply_text("No pose is set — send one with /pose first.")
            return
        current = _chat_pose_strength(storage, context.bot_data["profiles"], chat_id)
        await query.message.reply_text(
            f"🦴 Pose strength for new images in this chat (now {current:g}). Lower lets "
            "the picture drift from the skeleton; higher holds it tighter.",
            reply_markup=_pose_strength_keyboard(POSE_STRENGTH_CHAT_TARGET, current),
        )
        return
    selected = _parse_pose_strength_selection(parts[2]) if len(parts) > 2 else None
    if value == POSE_STRENGTH_TOGGLE and selected is not None:
        await query.answer()
        pending = storage.get_pending_result(target)
        if pending is None:
            await query.message.reply_text("That image has expired — generate a new one.")
            return
        current = _deserialize_generation_params(pending["base_params"]).pose_controlnet_strength
        await edit_reply_markup_safely(query, _pose_strength_keyboard(target, current, selected))
        return
    if value == POSE_STRENGTH_CUSTOM:
        await query.answer()
        ticked = _selected_pose_strengths(selected or 0)
        if target == POSE_STRENGTH_CHAT_TARGET:
            ask = f"Send the pose strength, e.g. `0.65` (up to {POSE_STRENGTH_MAX:g})."
        else:
            ask = (
                f"Send the pose strength(s), e.g. `0.65` or `0.45 0.65` (up to "
                f"{POSE_STRENGTH_MAX:g})."
            )
            if ticked:
                ask += " They're rendered along with " + ", ".join(f"{v:g}" for v in ticked) + "."
        prompt = await query.message.reply_text(ask)
        set_pending(
            context.chat_data,
            "awaiting_pose_strength",
            query.message,
            (target, [query.message.message_id, prompt.message_id], ticked),
        )
        return

    if value == POSE_STRENGTH_SEND and selected is not None:
        strengths = _selected_pose_strengths(selected)
    else:
        strength = _parse_pose_strength(value)
        strengths = [strength] if strength is not None else []
    if not strengths:
        await query.answer()
        return
    await query.answer("Pose strength " + ", ".join(f"{v:g}" for v in strengths))
    await _apply_pose_strength(
        _dialog_reply_anchor(query.message),
        context,
        chat_id,
        target,
        strengths,
        [query.message.message_id],
    )


async def _consume_awaiting_pose_strength(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> bool:
    """If this chat is mid-"✏️ Custom…" pose strength entry
    (`pose_strength_callback`), consume the text as that strength — for an
    image, possibly several, added to the presets ticked before "✏️
    Custom…" — and apply it, returning True; otherwise False. An
    unparseable value asks again, like `_consume_awaiting_redo_denoise`."""
    message = update.effective_message
    pending_entry = pop_pending(context.chat_data, "awaiting_pose_strength", message)
    if pending_entry is None:
        return False
    target, dialog_message_ids, ticked = pending_entry

    typed = _parse_pose_strengths(message_text(message) or "")
    if typed is None or (target == POSE_STRENGTH_CHAT_TARGET and len(typed) != 1):
        retry = await message.reply_text(
            f"Couldn't read that — send a number above 0 and up to {POSE_STRENGTH_MAX:g}, "
            "e.g. `0.65`."
        )
        set_pending(
            context.chat_data,
            "awaiting_pose_strength",
            message,
            (target, [*dialog_message_ids, retry.message_id], ticked),
        )
        return True
    strengths = sorted({*ticked, *typed})
    await _apply_pose_strength(
        message, context, message.chat_id, target, strengths, dialog_message_ids
    )
    return True


async def _apply_pose_strength(
    anchor: Message,
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    target: str,
    strengths: list[float],
    dialog_message_ids: list[int],
) -> None:
    """Picked pose strength(s): for `POSE_STRENGTH_CHAT_TARGET` the one
    pick becomes the chat's for new images; for a `result_id` target it
    only re-renders that image once per strength, lowest first
    (`_run_pose_strength_redo`), leaving the chat's alone. The picker
    dialog is deleted first."""
    storage: Storage = context.bot_data["storage"]
    await _delete_messages(context.bot, chat_id, dialog_message_ids)
    if target == POSE_STRENGTH_CHAT_TARGET:
        (strength,) = strengths
        if storage.set_pose_strength(chat_id, strength):
            await anchor.reply_text(
                f"🦴 Pose strength {strength:g} for new images in this chat, until /pose off."
            )
        else:
            await anchor.reply_text("No pose is set — send one with /pose first.")
        return

    pending = storage.get_pending_result(target)
    if pending is None:
        await anchor.reply_text("That image has expired — generate a new one.")
        return
    full_params = _deserialize_generation_params(pending["base_params"])
    for strength in strengths:
        await _run_pose_strength_redo(anchor, context, pending, full_params, strength)


async def _run_pose_strength_redo(
    anchor: Message,
    context: ContextTypes.DEFAULT_TYPE,
    pending: dict[str, Any],
    full_params: GenerationParams,
    strength: float,
) -> None:
    """Render `pending`'s image again with pose strength `strength` on the
    same noise, so the strength is the only thing that changed: its seed
    (`_txt2img_seed`) and its whole batch re-run, keeping its slice
    (`noise_index`) — the same reproduction "🎨 Paint Regions" uses, for
    the same reason (ComfyUI draws a batch's noise all at once). Without a
    recoverable seed it falls back to one image on a fresh seed, and says
    so. Region LoRAs are never auto-applied here: this is a comparison."""
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]
    chat_id = pending["chat_id"]
    seed = await _txt2img_seed(client, context.bot, pending)
    keep_index = pending.get("noise_index") or 0
    params = replace(full_params, pose_controlnet_strength=strength)
    if seed is not None:
        params = replace(params, batch_size=max(full_params.batch_size, keep_index + 1))
    else:
        params = replace(params, batch_size=1)
        keep_index = 0

    label = f"Generating with pose strength {strength:g}"
    status_message = await start_reply_status(context.bot_data, anchor, f"{label}… 0%")
    images = await _run_reporting_errors(
        status_message,
        "Generation",
        "pose strength redo",
        repeat(
            client,
            params,
            seed=seed,
            on_progress=_make_progress_callback(status_message, label=label),
            on_note=_batch_clamp_note(context.bot, chat_id, anchor.message_thread_id),
            # frozen-seed: the whole batch re-runs to reproduce this image's
            # noise slice, so the batch size is load-bearing (see
            # `generation._run_txt2img`); the fresh-seed fallback is a batch
            # of one and never clamps anyway
            clamp_batch=seed is None,
        ),
    )
    if images is None:
        return
    image = images[keep_index]
    # Stored as the original's batch size, so this image's own "🦴 Pose
    # strength…" reproduces it again (its slice of the same batch); a
    # fresh-seed fallback was a batch of one, and stays one.
    image = replace(
        image,
        full_params=replace(
            image.full_params, batch_size=full_params.batch_size if seed is not None else 1
        ),
        noise_index=keep_index,
    )
    # "🔁 Generate Again" at the new strength, a full batch like the
    # original's — the comparison is one image, but once a strength looks
    # right the next step is usually more of them.
    snapshot_id = uuid.uuid4().hex[:12]
    storage.store_generation_snapshot(
        snapshot_id,
        chat_id,
        _serialize_generation_params(replace(image.full_params, batch_size=full_params.batch_size)),
    )
    await _send_and_store_result(anchor, chat_id, storage, image)
    await status_message.delete()
    done_text = (
        f"Done — pose strength {strength:g}, same seed. "
        if seed is not None
        # The fallback isn't a like-for-like comparison, so it says so.
        else f"Done — pose strength {strength:g}, but on a new seed: couldn't recover "
        "the original image's, so more than the pose strength changed. "
    ) + f"🔁 Generate Again tries {full_params.batch_size} new one(s) at this strength."
    await anchor.reply_text(
        done_text,
        reply_markup=_again_keyboard(snapshot_id, _can_reroll_artists(image.full_params)),
    )


def _make_cancel_callback(
    pending_key: str, cancelled_text: str
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Awaitable[None]]:
    """Build a "❌ Cancel" callback for a one-shot `awaiting_*` follow-up
    entry (the same pattern `settings_menu.py`'s custom-value capture and
    this file's character-edit/-rename/stream-prompt entries all use):
    clears `pending_key` so the next text message goes back to being treated
    as a normal generation prompt, and edits the button away so a stale tap
    can't be replayed."""

    async def callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        settings: Settings = context.bot_data["settings"]
        user_id = update.effective_user.id if update.effective_user else None
        if await reject_if_unauthorized_callback(query, user_id, settings):
            return

        if not pop_pending(context.chat_data, pending_key, query.message):
            await query.answer("Nothing to cancel.")
            return

        await query.answer("Cancelled.")
        await edit_message_text_safely(query, cancelled_text, InlineKeyboardMarkup([]))

    return callback


#: "❌ Cancel" on "🪄 Kontext Edit"'s "describe the change" follow-up.
kontext_cancel_callback = _make_cancel_callback(
    "awaiting_kontext", "Cancelled — no Kontext edit started."
)


#: "❌ Cancel" on the "What should the stream generate?" follow-up — see
#: `stream_command`'s promptless branch and `_stream_prompt_cancel_keyboard`.
stream_cancel_callback = _make_cancel_callback(
    "awaiting_stream_prompt", "Cancelled — no stream started."
)

#: "❌ Cancel" on `/rp`'s format explanation — see `rp_command`.
rp_cancel_callback = _make_cancel_callback(
    "awaiting_rp_prompt", "Cancelled — no regional prompt started."
)


async def _run_stream(
    context: ContextTypes.DEFAULT_TYPE, chat_id: int, message: Message, prompt_text: str
) -> None:
    """The full body of a "/stream" run, as a single background task so
    `stream_command` can reserve `active_streams[chat_id]` synchronously
    (see the comment there). Resolves checkpoint/profile/active-character
    exactly like `generate_message`, then hands the actual loop to
    `_stream_images` — one image at a time (forcing `batch_size=1` via
    `overrides`), each sent as soon as it's ready."""
    storage: Storage = context.bot_data["storage"]
    client: ComfyClient = context.bot_data["comfy_client"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]

    def release_slot() -> None:
        """Give back the `active_streams` slot `stream_command` reserved when
        bailing out *before* `_stream_images` starts — its own `finally`
        covers the slot from then on, but nothing else does for a pre-loop
        bail-out."""
        context.bot_data.get("active_streams", {}).pop(chat_id, None)

    # The whole pre-loop section used to sit inside `_stream_images`'s own
    # try/except, so a failure here (ComfyUI unreachable while listing
    # checkpoints, a pose-relay hiccup in `_pose_for_generation`, a failed
    # reply) has to keep the same reporting: log it, free the slot, and let
    # the task end quietly rather than as an unretrieved asyncio exception.
    try:
        checkpoint = await _resolve_checkpoint_or_default(
            message, chat_id, storage, client, context
        )
        if checkpoint is None:
            release_slot()
            return

        user_id = message.from_user.id if message.from_user else None
        try:
            profile, effective_prompt, extra_negative, raw_positive, raw_negative, size, artists = (
                _resolve_profile_and_prompt(
                    chat_id,
                    checkpoint,
                    prompt_text,
                    storage,
                    profiles,
                    references=_reference_expander(storage, chat_id, user_id),
                )
            )
            # Rolled once here only to report a bad `<ra>` before the stream
            # starts — an empty result would otherwise surface as a stopped
            # stream, not a prompt error. The roll `next_images` actually uses
            # happens per image below.
            _apply_artist_tags(artists, context, profile, effective_prompt, extra_negative)
        except UnknownReferenceError as exc:
            await message.reply_text(f"⚠️ {exc}")
            release_slot()
            return

        pose_png = await _pose_for_generation(message, storage, chat_id, profile, size)
    except ComfyUIError as exc:
        await message.reply_text(f"⚠️ Stream failed: {exc}")
        release_slot()
        return
    except Exception:
        logger.exception("Unexpected error before stream start")
        await message.reply_text("⚠️ Stream failed — unexpected error starting it.")
        release_slot()
        return

    def next_images(status: Status, label: str) -> Awaitable[list[GeneratedImage]]:
        """`label` is the loop's "Streaming n/100" (plus pose suffix), passed
        in by `_stream_images` so the throttled step edits match it. A `<ra>`
        is re-rolled for every image — the point of a stream is to see
        variations, and one artist for all 100 is the opposite of that."""
        prompt, negative, artist_names = _apply_artist_tags(
            artists, context, profile, effective_prompt, extra_negative
        )
        return generate(
            client,
            checkpoint,
            prompt,
            profile,
            extra_negative_prompt=negative,
            raw_positive_prompt=raw_positive,
            raw_negative_prompt=raw_negative,
            random_artists=artist_names,
            overrides={**size, "batch_size": 1},
            on_progress=_make_progress_callback(status, label=label),
            pose_png=pose_png,
            pose_strength=storage.get_pose_strength(chat_id),
        )

    await _stream_images(context, chat_id, message, next_images, pose_png=pose_png)


async def _stream_images(
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    message: Message,
    next_images: Callable[[Status, str], Awaitable[list[GeneratedImage]]],
    pose_png: bytes | None = None,
) -> None:
    """The shared loop of every stream, however its params were resolved:
    generate one image at a time via `next_images` (given the progress
    `Status` to report into and this iteration's label, so its own step
    edits read the same) and send each as soon as it's ready, up to
    `STREAM_HARD_LIMIT` times or until `stop_command` cancels this task —
    which raises `asyncio.CancelledError` at whatever await this loop is
    currently sitting on (typically inside `generate()`'s `client.watch`
    progress loop). Installs `_STREAMING_KEYBOARD` while running and hands
    the terminal report to `_finish_stream`. `pose_png` (the chat's current
    `/pose`, or the snapshot's baked-in one) only labels the progress line.
    Assumes `active_streams[chat_id]` is already reserved for this task."""
    status_message: Message | None = None
    progress_status: Status | None = None
    count = 0
    try:
        status_message = await message.reply_text(
            f"🔁 Streaming started (up to {STREAM_HARD_LIMIT} images) — "
            "tap /stop below (or send it) to end early.",
            reply_markup=_STREAMING_KEYBOARD,
            disable_notification=True,
        )
        # Progress goes to a draft below the newest image in a private chat;
        # elsewhere it's edited into the "Streaming started" message.
        progress_status = await start_reply_status(
            context.bot_data, message, None, existing=status_message
        )

        for i in range(STREAM_HARD_LIMIT):
            count = i + 1
            label = _pose_label(f"Streaming {count}/{STREAM_HARD_LIMIT}", pose_png)
            await progress_status.update(f"{label}…")
            images = await next_images(progress_status, label)
            await _send_and_store_result(message, chat_id, context.bot_data["storage"], images[0])
            progress_status.message_sent()
        await _finish_stream(
            status_message, f"Stream finished — hit the {STREAM_HARD_LIMIT}-image limit."
        )
    except asyncio.CancelledError:
        await _finish_stream(status_message, f"Stream stopped after {count} image(s).")
        raise
    except ComfyUIError as exc:
        await _finish_stream(
            status_message, f"Stream stopped after {count} image(s) — generation failed: {exc}"
        )
    except Exception:
        logger.exception("Unexpected error during stream")
        await _finish_stream(
            status_message, f"Stream stopped after {count} image(s) — unexpected error."
        )
    finally:
        if progress_status is not None:
            await progress_status.close()
        context.bot_data.get("active_streams", {}).pop(chat_id, None)


async def _finish_stream(status_message: Message | None, text: str) -> None:
    """Report a stream's terminal state and swap `_STREAMING_KEYBOARD` back
    for `_MAIN_KEYBOARD`. Sent as a *new* message replying to
    `status_message` rather than an edit to it, because `editMessageText`
    can only ever set an inline keyboard — changing (or removing) a custom
    reply keyboard requires a newly sent message. A no-op if the stream
    never got far enough to create a status message (e.g. no checkpoint
    available), since `_STREAMING_KEYBOARD` was never installed in that
    case either."""
    if status_message is None:
        return
    await status_message.reply_text(text, reply_markup=_MAIN_KEYBOARD)


async def stop_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/stop` — cancel this chat's running "/stream", if any (typed
    directly, or sent by tapping the "/stop" button `_STREAMING_KEYBOARD`
    installs for the duration of a stream). The actual "Stream stopped
    after N image(s)" confirmation comes from `_run_stream` catching the
    resulting `CancelledError` and reporting via `_finish_stream`; this just
    acknowledges the request."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return

    chat_id = update.effective_chat.id
    active_streams: dict[int, asyncio.Task] = context.bot_data.get("active_streams", {})
    task = active_streams.get(chat_id)
    if task is None or task.done():
        await update.effective_message.reply_text("No stream is running in this chat.")
        return

    task.cancel()
    await update.effective_message.reply_text("Stopping the stream…")


def _resolve_tag_sources(
    args_text: str, checkpoint: str | None, profiles: list[ModelProfile]
) -> tuple[list[TagSource], str]:
    """Split a leading "danbooru:"/"e621:" override off `args_text` if
    present (case-insensitive) and use it as-is; otherwise fall back to the
    resolved checkpoint's profile `tag_dictionary` (both sources if there's
    no checkpoint/profile, or the profile leaves it unset). Shared by
    `tags_command` and `tagcheck_command`. Pure function — no I/O, so it's
    unit-testable without a live checkpoint/profile lookup."""
    match = _TAG_SOURCE_PREFIX_RE.match(args_text)
    if match:
        return [TagSource(match.group(1).lower())], args_text[match.end() :]

    profile = resolve_profile(checkpoint, profiles) if checkpoint else None
    if profile is not None and profile.tag_dictionary is not None:
        return [TagSource(profile.tag_dictionary)], args_text
    return [TagSource.DANBOORU, TagSource.E621], args_text


class _TagMatch(NamedTuple):
    """One `/tags` result: a tag name plus every searched source that knows
    it, so a tag present in both dictionaries is one line and one copy
    button instead of two near-identical ones (see `_merge_tag_results`)."""

    name: str
    entries: tuple[TagResult, ...]


#: How many pages per searched source `tags_command` asks `search` for
#: before merging. `search` ranks and truncates by *per-source* post count,
#: so a tag both dictionaries know can fall below that window on its own and
#: still belong in the top `tag_search_results` once the two counts are
#: added together; a wider window keeps that gap small. It costs nothing but
#: a slightly longer Python sort, since `search`'s own candidate pool is
#: hard-capped at 500 rows per query either way (`tags/db.py`'s
#: `_CANDIDATE_FETCH_LIMIT`, shared between both sources — which also means
#: one source's very common matches can push the other's rows out of the
#: pool, leaving a tag that exists in both displayed as a single-source
#: row).
_TAG_SEARCH_OVERFETCH_PAGES = 4


def _merge_tag_results(results: list[TagResult]) -> list[_TagMatch]:
    """Group `TagDatabase.search` hits by tag name. danbooru and e621 are
    kept as separate sources, so a common tag like "1girl" comes back twice
    — different post counts, occasionally different category numbers. Both
    dictionaries store names in the same normalized form (lowercase,
    underscores), so an exact name comparison is enough to call two rows the
    same tag. Once anything actually merged, groups are ordered by their
    combined post count — the number `_tag_match_line` displays — since
    sorting by the per-source count `search` used would show "4,000,000
    posts" above "6,000,000 posts". With nothing merged that re-rank is
    skipped: `search`'s own order is kept, which matters because its fuzzy
    fallback ranks by closeness of match first and re-sorting by popularity
    would bury the closest match under a popular near-miss. The mixed case
    is the accepted trade-off in that rule: one merged tag anywhere in the
    list re-ranks *all* of it by combined post count, so a fuzzy search
    whose closest match happens to be unmerged can still see a popular
    near-miss float above it. Sorting only the merged groups would keep
    closeness order but interleave two incompatible scales (a per-source
    count next to a combined one), which reads worse than the ranking
    being consistent. The sources
    *within* a group follow `TagSource`'s own order, so a merged line always
    reads "danbooru+e621" rather than whichever dictionary happens to have
    more posts today."""
    groups: dict[str, list[TagResult]] = {}
    for result in results:
        groups.setdefault(result.name, []).append(result)
    source_order = {source: index for index, source in enumerate(TagSource)}
    matches = [
        _TagMatch(name, tuple(sorted(entries, key=lambda r: source_order[r.source])))
        for name, entries in groups.items()
    ]
    if all(len(match.entries) == 1 for match in matches):
        return matches
    return sorted(matches, key=lambda match: -_post_count(match.entries))


def _post_count(entries: list[TagResult] | tuple[TagResult, ...]) -> int:
    """A merged row's post count: both sites' corpora added together, since
    what a checkpoint saw is roughly the union of the two, not either one
    alone."""
    return sum(result.post_count for result in entries)


def _tag_alias_note(entries: tuple[TagResult, ...]) -> str:
    """The ` [via alias "…"]` suffix. One alias shared by a merged line's
    sources reads fine on its own; differing aliases — or an alias hit on
    one source next to a direct name hit on the other — are attributed to
    their own source so the line doesn't imply both dictionaries aliased
    the query."""
    notes = [r.matched_alias for r in entries if r.matched_alias]
    if not notes:
        return ""
    if len(entries) == 1 or (len(notes) == len(entries) and len(set(notes)) == 1):
        return f' [via alias "{notes[0]}"]'
    parts = [f'{r.source.value} via alias "{r.matched_alias}"' for r in entries if r.matched_alias]
    return " [" + ", ".join(parts) + "]"


def _tag_match_line(match: _TagMatch) -> str:
    """`/tags`' one line per result. A tag both dictionaries know gets one
    line naming both sources and their combined post count — the category
    numbers can still disagree (e621's 5 is "species", danbooru's is
    "meta"), so those are spelled out per source when they do."""
    entries = match.entries
    if len(entries) == 1:
        (result,) = entries
        label = category_label(result.source, result.category)
        head = f"{result.name} ({result.source.value}/{label})"
    else:
        labels = {category_label(r.source, r.category) for r in entries}
        if len(labels) == 1:
            sources = "+".join(r.source.value for r in entries)
            head = f"{match.name} ({sources}/{labels.pop()})"
        else:
            parts = ", ".join(
                f"{r.source.value}/{category_label(r.source, r.category)}" for r in entries
            )
            head = f"{match.name} ({parts})"

    return f"{head} — {_post_count(entries):,} posts" + _tag_alias_note(entries)


def _tag_prompt_text(name: str) -> str:
    """Danbooru/e621 tag names are stored with underscores
    (`"blue_eyes"`), but checkpoints are trained on space-separated prompt
    text — pasting the raw underscored form in verbatim is a token
    mismatch the model won't recognize. Swap underscores for spaces for
    the copy-to-clipboard/prompt-insertion text; the display line
    (`_tag_match_line`) still shows the raw stored name, since that's
    what `tags_db.search`/`lookup_exact` actually match against."""
    return name.replace("_", " ")


def _tag_results_keyboard(matches: list[_TagMatch]) -> InlineKeyboardMarkup:
    """One row per match — not per source row, so a tag both dictionaries
    know gets a single button: a native tap-to-copy button
    (`CopyTextButton`, same pattern `_generate_from_prompt_keyboard` uses)
    for pasting the tag straight into the next prompt message. Tag names
    are always well under Telegram's 256-char `copy_text` cap, so unlike
    that keyboard, no length-gating is needed here."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    f"📋 {match.name}", copy_text=CopyTextButton(_tag_prompt_text(match.name))
                )
            ]
            for match in matches
        ]
    )


def _no_tag_data_message() -> str:
    return "No tag data imported yet — run scripts/update_tag_db.py first (see README)."


async def _resolve_tag_query(
    update: Update, context: ContextTypes.DEFAULT_TYPE, usage_text: str
) -> tuple[TagDatabase, Settings, list[TagSource], str] | None:
    """Shared `/tags`/`/tagcheck` setup: auth, the "no tag data imported"
    guard, argument parsing, and `_resolve_tag_sources` resolution — bailing
    out with `usage_text` if the query/prompt ends up empty. Returns None
    after already replying, the same "stop here" convention
    `_run_reporting_errors`/`_resolve_checkpoint_or_default` use elsewhere
    in this file. Returns `(tags_db, settings, sources, query)` on success."""
    settings: Settings = context.bot_data["settings"]
    if await reject_if_unauthorized(update, settings):
        return None

    message = update.effective_message
    tags_db: TagDatabase = context.bot_data["tags_db"]
    if not any(tags_db.stats().values()):
        await message.reply_text(_no_tag_data_message())
        return None

    raw = (message.text or "").split(maxsplit=1)
    args_text = raw[1].strip() if len(raw) > 1 else ""

    storage: Storage = context.bot_data["storage"]
    profiles: list[ModelProfile] = context.bot_data["profiles"]
    checkpoint = storage.get_checkpoint(update.effective_chat.id)
    sources, query = _resolve_tag_sources(args_text, checkpoint, profiles)
    query = query.strip()
    if not query:
        await message.reply_text(usage_text)
        return None
    return tags_db, settings, sources, query


async def tags_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/tags <query>` — search the local danbooru/e621 tag database to
    help build a prompt. Scoped to whichever dictionary the current chat's
    checkpoint profile prefers via `tag_dictionary` (both, if none/unset),
    overridable with a leading "danbooru:"/"e621:" on the query itself.
    Results are ranked purely by post_count (`search(..., by_frequency=True)`)
    since this is a "what are the most-used matching tags" listing capped
    to `tag_search_results` — unlike a "did you mean" hint, there's no
    reason for a rare prefix match to outrank a far more common substring
    one here. Searching both dictionaries merges a tag they both know into
    one line with both post counts (`_merge_tag_results`), so the cap counts
    distinct tags rather than dictionary rows. Each hit gets a native
    tap-to-copy button for pasting straight into the next prompt message.
    Doesn't require ComfyUI to be reachable — this is pure local sqlite
    lookup, so it works even before a model is selected."""
    resolved = await _resolve_tag_query(
        update,
        context,
        'Usage: /tags <query> — optionally prefixed with "danbooru:" or "e621:" '
        'to search a specific dictionary, e.g. "/tags e621:fox"',
    )
    if resolved is None:
        return
    tags_db, settings, sources, query = resolved
    message = update.effective_message

    limit = settings.tag_search_results
    # Over-fetch before merging: a tag both dictionaries know used to take up
    # two of the `limit` slots, so a popular query showed far fewer than
    # `limit` distinct tags. See `_TAG_SEARCH_OVERFETCH_PAGES` for why the
    # window is wider than one page per source.
    results = tags_db.search(
        query,
        sources,
        limit=limit * len(sources) * _TAG_SEARCH_OVERFETCH_PAGES,
        by_frequency=True,
    )
    if not results:
        await message.reply_text(f"No tags found for {query!r}.")
        return

    matches = _merge_tag_results(results)[:limit]
    header = f"Tags matching {query!r} ({'/'.join(s.value for s in sources)}):"
    await message.reply_text(
        header + "\n" + "\n".join(_tag_match_line(m) for m in matches),
        reply_markup=_tag_results_keyboard(matches),
    )


#: ComfyUI/A1111-style emphasis wrapping a whole tag — `(tag)`, `((tag))`,
#: `(tag:1.2)` to raise weight, `[tag]`/`[tag:0.9]` to lower it. Matched
#: separately per bracket kind (rather than one `[(\[]`-class pattern) so
#: mismatched wrapping like `(tag]` is deliberately left alone instead of
#: silently accepted.
_PAREN_WEIGHT_RE = re.compile(r"^\(+(?P<name>.+?)(?::[0-9]*\.?[0-9]+)?\)+$")
_BRACKET_WEIGHT_RE = re.compile(r"^\[+(?P<name>.+?)(?::[0-9]*\.?[0-9]+)?\]+$")

#: `_tagcheck_lines`'s tokenizer: a comma, or a full stop that's acting as a
#: sentence/tag separator rather than as part of a tag name. Plenty of real
#: tags contain literal periods — decimals like "0.05", franchise names like
#: ".hack//", leading-dot tags like ".flow", and the ellipsis tags "...",
#: "...!", "...?" are all real Danbooru/e621 entries — so a bare `\.` would
#: wrongly split every one of those into garbage tokens. What actually marks
#: a delimiter period, as opposed to one of those, is that it stands alone
#: (not adjacent to another period, which rules out the ellipsis tags and
#: mid-run periods like ".hack//g.u.") and is immediately followed by
#: whitespace or the end of the string (which rules out every tag-internal
#: period above, none of which are ever followed by a space).
_TAG_SPLIT_RE = re.compile(r",|(?<!\.)\.(?!\.)(?=\s|$)")


def _strip_prompt_weight(token: str) -> str:
    """Unwrap a comma-split prompt token's emphasis syntax, if any, down to
    the bare tag name — e.g. `"(yellow markings:1.2)"` -> `"yellow
    markings"`, `"+yellow markings"` -> `"yellow markings"` (the "+"-weight
    shorthand, so `/tagcheck +smile` looks up `smile` rather than reporting
    the whole token unknown). Without this, `_tagcheck_lines` looks up the
    wrapper itself, which is never a real tag, and always reports it as
    unknown regardless of whether the tag inside it is valid."""
    match = _PAREN_WEIGHT_RE.match(token) or _BRACKET_WEIGHT_RE.match(token)
    if match:
        return match.group("name").strip()
    return token.lstrip("+") if token.startswith("+") else token


def _tagcheck_lines(
    prompt_text: str, sources: list[TagSource], tags_db: TagDatabase, settings: Settings
) -> list[str]:
    """Split `prompt_text` on commas and sentence-ending full stops (see
    `_TAG_SPLIT_RE` — this codebase's usual booru-prompt convention is
    comma-separated, but a natural-language-style prompt separates tags with
    periods instead, which used to be looked up as one giant unmatched
    token) and check each token against `tags_db`: found & common (✅),
    found but rare — i.e. little training data behind it (⚠️), or not a
    known tag at all (❌, with a "did you mean" hint when a close match
    turns up). Emphasis syntax (see `_strip_prompt_weight`) is stripped
    before lookup but the token is still displayed as the user wrote it.
    `<lora:…>`, `<ra>` and `<ar:…>` aren't tags at all and are skipped —
    they're prompt directives, and checking them only ever produced a bogus
    "❌ <ar:2:3> — not a known tag". Shared by `tagcheck_command` and
    `postprocess_callback`'s `SHOW_PROMPT_CALLBACK_KIND` branch."""
    prompt_text, _ = extract_lora_tags(prompt_text)
    prompt_text = strip_artist_tags(strip_aspect_tags(prompt_text)) or ""
    tokens = [token for token in (t.strip() for t in _TAG_SPLIT_RE.split(prompt_text)) if token]
    omitted = max(0, len(tokens) - TAGCHECK_TOKEN_LIMIT)
    tokens = tokens[:TAGCHECK_TOKEN_LIMIT]

    lines = []
    for token in tokens:
        lookup_token = _strip_prompt_weight(token)
        result = tags_db.lookup_exact(lookup_token, sources)
        if result is None:
            hint = ""
            suggestions = tags_db.search(lookup_token, sources, limit=1)
            if suggestions:
                hint = f' — did you mean "{suggestions[0].name}"?'
            lines.append(f"❌ {token} — not a known tag{hint}")
        elif result.post_count < settings.tag_rare_threshold:
            lines.append(f"⚠️ {token} — rare ({result.post_count:,} posts, {result.source.value})")
        else:
            lines.append(f"✅ {token} — {result.post_count:,} posts ({result.source.value})")
    if omitted:
        lines.append(f"…{omitted} more token(s) omitted (limit {TAGCHECK_TOKEN_LIMIT}).")
    return lines


async def tagcheck_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """`/tagcheck <prompt>` — check each comma-separated tag in `prompt`
    against the tag database (see `_tagcheck_lines`). Same source
    resolution/override as `tags_command`."""
    resolved = await _resolve_tag_query(
        update,
        context,
        "Usage: /tagcheck <prompt> — checks each comma-separated tag against the "
        'tag database. Same "danbooru:"/"e621:" prefix override as /tags.',
    )
    if resolved is None:
        return
    tags_db, settings, sources, prompt_text = resolved
    message = update.effective_message

    lines = _tagcheck_lines(prompt_text, sources, tags_db, settings)
    await message.reply_text("\n".join(lines))
