# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- **`+`-weight shorthand**: `+tag` becomes `(tag:1.1)`, `++tag` becomes
  `(tag:1.2)` — each plus adds 0.1, no brackets or colons needed on a
  mobile keyboard. The weight runs to the next comma (`+brown hair`
  weights the phrase) and keeps a parenthesised booru name whole
  (`+hammer_(sunset_beach)`), stops at nine pluses (past 1.9 use
  `(tag:2.5)`), and ignores mid-word pluses (`c++`). It works on both
  prompt sides, in `/rp` regions, in the prompt editors and inside a saved
  character or favorite — weights are read after `$name`s and the active
  character are folded in. A plus in front of a `<ra>`/`<lora:…>`/`<ar:…>`
  is dropped rather than wrapping the directive in an empty weight group,
  `+smile:1.5` keeps the explicit weight, and `/tagcheck` reads through the
  prefix; "Show Prompt" keeps the pluses as typed.
- **Random artist tag `<ra>`**: a prompt can ask for a style without naming
  one — `1girl, <ra>, forest` draws an artist from the danbooru/e621 tag
  database `/tags` already reads (category "artist"). Everything after the
  name is optional, in order: `<ra:0.8>` sets the prompt weight (an artist
  tag is an ordinary tag, so it lands as `(wlop:0.8)`; a name with
  parentheses of its own gets the `[tsukudani (coke-buta):0.6]` spelling,
  which can't nest), `<ra:0.8:e621>` narrows it to one dictionary, and
  a final number sets the minimum post count — default 1000, because below a
  few hundred posts an artist tag is an account the checkpoint has barely
  seen. `<random_artist:…>` is the long form, and an empty slot keeps its
  default (`<ra:::2000>`). The stored booru name loses its underscores on the
  way into the prompt — `haruyama_kazunari` becomes `haruyama kazunari`, the
  text a checkpoint was actually trained on, the same rule a `/tags` copy
  follows — and a profile's new `artist_tag_underscores` keeps the booru
  spelling for a checkpoint captioned straight off tag strings; either way
  the artist is recorded under its stored name, so the no-repeat rule and
  "🎨 New Artist" are unaffected. Each `<ra>` picks a different artist, never
  one the prompt already names; the negative side gets its own artist, never
  the positive's. The pick is made per generation, so `/stream` draws a new
  artist for every image, and a `/rp` region line can carry one per
  character. Whoever was picked is named in the "Done" reply, in "🐛 Show
  Prompt", and in the downloaded PNG's metadata; an upscale says out loud that
  it's ignoring the tag, and "✏️ Detail Prompt" quietly drops it — both work on
  the image you already have. A run
  that used one gets a "🎨 New Artist" button beside "🔁 Generate Again" —
  same frozen settings, a different artist, and the pick that run already
  made is excluded so tapping it again keeps finding new ones. It edits the
  stored prompt rather than re-resolving the raw text (`reroll_artist_tags`
  finds the old artist and the weight it was drawn at), so nothing the chat
  changed since then leaks into a snapshot that is meant to be frozen;
  "▶️ Stream" on such a snapshot draws a fresh artist per image the same way.
  Backed by a new `TagDatabase.random_artists` and an `idx_tag_artist` index,
  so a draw reads only the qualifying artists instead of all ~370k tag rows.

- **Sticker analysis**: a sticker sent in the chat is now analyzed like a
  photo — WD14 tags + deep Qwen-VL caption, each with its own "🎨 Generate"
  button. Its transparent WebP is flattened onto plain white first (both
  analyzers read black-on-transparent artifacts otherwise), and a sticker
  can also *be* the `/pose` upload or an edited-image reply link, since
  sticker files download by `file_id` like any other Telegram file.
  Animated (TGS) and video (WebM) stickers get a short "not a still image"
  explanation instead of the generic "I didn't understand that". Telegram
  caps every sticker at 512px, and that's the quality ceiling.

- **VRAM-aware batch clamp**: a multi-image generation now asks ComfyUI's
  `/system_stats` how much VRAM is actually free and, when the requested
  `batch_size` is bigger than the GPU can sample at that resolution,
  queues the largest batch that fits instead and posts "⚠️ Batch size
  clamped 100→79 …" in chat — instead of the whole job dying with
  `Allocation on device` (the KSampler can't split a latent batch; only
  VAE decode/detailer/upscale passes self-chunk). The estimate is
  `1 + (vram_free − 1GB) / (model cost × megapixels)`, reading the
  device's real free VRAM in bytes (not `torch_vram_free`, which on a
  `cudaMallocAsync` backend only tracks a tiny allocator pool). The
  per-model cost — the new optional `batch_vram_mb_per_mp` profile key —
  was bisected live on this 24GB 4090: ComfyUI 0.43 samples up to ~115
  total MP of latents (96×1024² yes, 112 no; 48×1536² yes), so the
  Illustrious-family profiles set 250 MB/MP (~2x headroom) and the
  default is 250 — the old community rule of thumb (~2000 SDXL) is off by
  an order of magnitude on current builds.
  `/settings` still accepts any batch size — the clamp only happens at
  queue time, the images keep the *requested* size in their metadata, and
  "🔁 Generate Again" re-runs it (re-clamped against the VRAM free at
  that moment). Frozen-seed re-runs ("🎨 Paint Regions", "🦴 Pose
  strength…") never clamp — their whole batch re-runs to reproduce one
  image's noise slice, so a clamped batch would silently reproduce a
  different image. A failed or VRAM-blind `/system_stats` never clamps.

- **▶️ Stream** (next to "🔁 Generate Again" on every generation's "Done"
  message): starts a `/stream` run from *that message's* generation — the
  same snapshot scoping as Generate Again, so the prompt, checkpoint, size,
  pose and LoRAs are frozen exactly as they were then, not the chat's
  current overrides. Each iteration rolls a fresh seed and forces
  `batch_size=1` regardless of the snapshot's own batch size, so it's the
  same settings arriving as single images, one by one, until `/stop` or the
  100-image cap; the streaming keyboard and `/stop` work exactly as for a
  typed `/stream`.

- **✂️ Remove BG and ⭕ Outline** (post-processing keyboard, page 2): the
  sticker workflow as two separate buttons. ✂️ Remove BG cuts the subject
  out to a transparent PNG (BiRefNet, ComfyUI core nodes — no custom node
  pack); ⭕ Outline draws a white die-cut border around that transparency
  (Thin/Medium/Thick, scaled with the image; tight contour-hugging with a
  slight rounding of the sharpest points, hard edge, and it never cuts
  into the subject itself). Outline works on any already transparent
  result, including ✂️ Remove BG's own output, which it reads from the
  PNG's alpha channel without re-segmenting; the canvas gets a margin
  first, so a subject cropped at an image edge still gets a border there.
  Each comes back twice: a real Telegram sticker (512px WebP, transparency
  intact, the quick way to check a cutout worked) and the full-resolution
  transparent PNG as a document with the usual post-processing keyboard,
  so 📥 Download and the other pass keep working on the result — with one
  caveat: image passes like upscale work on the RGB *under* the alpha, so
  upscaling a bare cutout brings the original background back (in the
  outlined version there's white there instead). Two separate buttons on
  purpose: judge the cutout before outlining it. One one-time model to
  stage: `birefnet.safetensors` from huggingface.co/Comfy-Org/BiRefNet
  into `ComfyUI/models/background_removal/`.

- **🔲 Crop** (post-processing keyboard, page 2, next to ✂️ Remove BG and
  ⭕ Outline): cuts the empty transparent border a cutout leaves around the
  subject, so the sticker isn't mostly air. Keeps the image's aspect ratio —
  the subject's bounding box is grown to the source's ratio rather than the
  picture being cropped to the subject's shape, so the result still fits
  everything downstream. The box is flush with the subject — no margin around
  it — so the sticker gets as big as the source allows; faint alpha halos from
  the cutout don't hold the crop open, and the subject stays where it was in
  the frame. Works on any
  transparent result, including ⭕ Outline's own output, and it's pure
  geometry — no ComfyUI queue, no model, no extra file to stage. Says so when
  there's nothing to cut, and which kind: nothing in the image but the
  cutout's residue, or content that already fills the frame at this ratio.

- **"🔍 Upscale 4x" → ✏️ Prompt**: upscale with your own prompt instead of
  the one the image was generated with. Tapping it first replies with a
  copyable copy of the prompt that pass is currently conditioned on (📋 Copy
  where it's short enough), so editing it means changing a few tags rather
  than retyping everything. Send the replacement and the upscale runs — a
  `---` line replaces the negative outright, `-tag` shorthand adds to it,
  `$name` references expand as usual, and `-` keeps the original. The request
  expires after 10 minutes, so a prompt typed later is still a prompt.
  One-shot, like ⚙️ Customize's denoise/tile-strength values: nothing is
  saved, and the result's own metadata still records the prompt the image
  came from.

- **🪄 Kontext Edit → 🎨 Paint a region**: draw over the part to change in
  the mask editor and write the change into its prompt field (the same
  editor as ✏️ Detail Prompt), then Done. Kontext only ever sees that
  region — its padded crop, never smaller than a 1024px neighborhood so
  the model keeps real context around the mark — scaled to a ~1MP bucket,
  and the result is blended back through the feathered mask, so only the
  painted area changes and the picture comes back at the source's full
  size instead of ~1MP.
  🔁 Same prompt / ✏️ New prompt replay the same region without redrawing;
  if the prompt field is left blank, the bot asks in chat instead.
  🖼️ Whole image is the old flow, unchanged.

- **`<ar:2:3>` in a prompt** picks that image's aspect ratio (also
  `<ar:16x9>`, `<ar:1.5>`, `<aspectratio:…>`). It keeps the model's usual
  pixel count, so `<ar:2:3>` on a 1024×1024 model gives 832×1280. Works in
  plain prompts, `/stream`, `/rp` (global part or any region line) and
  inside a saved favorite; **🔁 Generate Again** keeps the size. It wins
  over a `/pose` skeleton's shape, with a note when the two don't match.
  Ratios past 4:1 are rejected.

- **🦴 Pose strength…** can compare several strengths at once: tick any
  number of presets (✅), then **▶ Send** to render the image once per
  strength, lowest first. **✏️ Custom…** takes several values too
  (`0.45 0.65`), added to the ticked ones. The chat-wide strength under
  `/pose` → **🎚 Strength** still applies one value on tap.

- **Coloured buttons**: green for the button that starts or confirms the
  work (🔁 Generate Again, 🎨 Generate, ✅ Apply/Use Defaults/Upscale
  anyway, the editor buttons), red for delete/clear/reset (and the
  `/stop` key while streaming), blue for the current choice in a picker.
  Older Telegram apps show them as before.

- **🦴 `/pose`**: send an OpenPose skeleton (coloured limbs on black) after
  `/pose`, or as a photo captioned `/pose`, and every image in the chat
  follows it until `/pose off`. Images take the pose's aspect ratio, the
  progress message says "with pose 🦴" while one is active, and
  **🔁 Generate Again** keeps the pose the image was made with. Works with
  regional prompts: write `[left]`/`[right]` for the people in the pose
  and each character lands on their own skeleton. Needs `pose_controlnet`
  in the model profile — set for FurryToonMix and Banana Splitz
  (`illustriousXL_v10_openpose`); other checkpoints say so and generate
  without the pose.
- **🦴 Pose detection and editor**: send `/pose` a photo of people posing
  instead of a skeleton and it finds everyone's pose (DWPose, run locally —
  stage its two model files, see `env.example`). **🦴 Copy pose** (under
  "⋯ More") does the same for a generated image: same pose, new prompt.
  **✏️ Edit pose** opens a touch skeleton editor in the mask-editor relay,
  over the photo the pose came from: drag joints, drag a body to move that
  person, add, remove, mirror, resize and rotate people, hide joints that
  aren't visible, two fingers to zoom. Without a photo it starts from a
  standing figure on a blank canvas. The canvas shape (and so the
  generated image's) can be changed either way — over a photo, the photo
  is fitted inside with black around it, never stretched. If nobody
  is detected, the editor opens over the photo so you can place the
  skeleton yourself. Every person is drawn in the same OpenPose colours on
  purpose — the colour says which limb, the ControlNet tells people apart
  by position.
- **🦴 Pose strength…** under every image generated with a pose: pick a
  strength (0.3–1.0, or type one up to 2) and that image is rendered again
  with the same seed, so only the pose's hold changes. A "Done" message
  follows it with **🔁 Generate Again** for a full new batch at that
  strength. The pick stays
  with that image and what's made from it; new images use the chat's
  pose strength, which `/pose` shows with a **🎚 Strength** button to set
  it (until `/pose off`).
- **🎨 Paint Regions** (under "⋯ More"): paint the two regions of a
  regional prompt instead of splitting the picture into straight halves.
  Generate something like "2boys, cuddling", tap the button, and the mask
  editor opens over that image with the left half already painted. Fix
  the line where the characters meet, write a prompt for the red side and
  one for the blue rest (plus the whole-image prompt), then Done. You get
  one image with the same checkpoint, settings and noise as the image you
  painted over — even if it was the third image of a batch, which takes
  as long as generating that batch again — so it tends to keep that
  layout; **🔁 Generate Again** then tries your usual batch
  with new seeds, same painting. This also works on a "📥 Download file"
  PNG sent back to the bot later: the file now records which image of its
  batch it was, next to the seed. Paint a character *plus roughly their half* —
  the blue side covers everything you didn't paint, background included.
  `$names` and `<lora:…>` work as in `/rp`; a region's LoRA is applied
  afterwards like any region LoRA, and now follows the painted line
  instead of a straight box edge.
- **LoRAs in the prompt**: write `<lora:name>` (or `<lora:name:0.8>`, or
  `<lora:name:0.8:0.5>` for model/clip strength) anywhere in a prompt to
  switch on one of the checkpoint's LoRAs for that image, trigger words
  included. Folders work (`<lora:chars/alice>`), `:0` switches off one
  that's on by default, and a saved character or favorite can carry its
  own tag. Only LoRAs listed under `/lora` for the checkpoint can be used.
- **A LoRA per character in regional prompts**: put a `<lora:…>` in a
  region (`[left] <lora:alice>, red hoodie`) and that character gets its
  own LoRA instead of it bleeding onto everyone. It's applied after the
  image is generated: tap **🎭 Region LoRAs** under the image, pick the
  region, and the mask editor opens with that character already masked
  and the region's prompt and LoRA filled in — fix the mask where it's off
  (mostly where the characters touch), then Done. Do the next region on
  the result. **🤖 All, automatically** skips the checking, and
  `/settings` → "🎭 Region LoRAs: Automatic" does that for every new image
  right away.
- **LoRAs in ✏️ Detail Prompt**: type `<` in the editor's prompt fields to
  pick a LoRA — any part of its name finds it (`<marlow`, even `<mlw3`), no
  need to type its folder. It's added to the ones the image was made with for that one
  detail pass (the editor now lists those); with "Disable LoRAs" checked,
  the typed ones replace them instead. 🔁 Redo keeps the same LoRAs.
- **Bring back an edited image**: edited one of the bot's images in another
  app? Send the edit as a reply to the original (or to its 📥 Download file
  copy) and it gets the original's settings and all its buttons back, even
  if the editor wiped the embedded metadata. Works as a photo or as a file,
  and skips the automatic image analysis. The downloaded copy now has the
  buttons too.
- **✨ Smart select in the mask editor**: tap an object (a hand, a shirt
  print, the sky) and it's masked in one go, edges and all. Tap it again to
  cycle through sizes (finger → hand → arm); with 🧹 Erase on, tap inside
  the selection to cut a part out, or tap elsewhere to remove a whole object
  from the mask. Mixes freely with the brush and undo/redo. Runs MobileSAM:
  the bot encodes the image (needs `mobile_sam_image_encoder.onnx` staged,
  see `env.example`), the decoder runs on your phone.
- **Regional prompting**: give each side of the image its own prompt so two
  characters stop swapping hair, ears and outfits. Any prompt with lines
  starting `[left]`/`[right]` (etc.) is regional, no command needed; `/rp`
  explains the format and offers a 📋 template to copy. The lines above the
  first tag are the global prompt, also added to every region, so scene,
  quality tags and the character count only need writing once. Regions are `[left]`/`[right]` or `[top]`/`[bottom]`,
  plus `[center]`/`[middle]` for three. Needs the ComfyUI-ppm node pack.
  The global/region balance can be tuned per model profile
  (`regional_base_weight`/`regional_region_weight`). Place characters with
  `$name` per region; the active character is not applied to regional
  prompts. Generate Again, Show Prompt and downloaded PNGs keep the
  regions. Post-processing (upscale, detailers) uses the global prompt only.
- **`$name` in prompts**: `$alice` inserts a saved character, `$wlop` one of
  your `/favs`, in any prompt: plain messages, `/stream`, regional prompts and
  the ✏️ Detail Prompt editor. A character's negative prompt joins the
  negatives; a character wins over a favorite with the same name. An
  unknown name gets a reply listing what's saved (in Detail Prompt it's left
  out with a warning instead, so the drawn mask isn't lost). In the Detail
  Prompt editor, typing `$` opens a menu of your characters and favorites
  (needs the updated `inpaint_relay`).
- Mask editor: Alt+click (or Alt+drag) uses the opposite tool for that one
  stroke, erasing in brush mode and painting in erase mode. Works with
  Shift-click lines too. The brush cursor changes colour while Alt is held.

### Changed

- **Upscale keyboard layout**: "✅ Use Defaults" now sits alone on its own
  row so it is the widest button, with "⚙️ Customize" and "✏️ Prompt" sharing
  the row below it.
- **Quiet messages**: the bot no longer buzzes your phone for menus,
  status lines, prompts and other replies. Only finished images
  (generations, post-processing results, `/stream` images) notify.
- **"🔁 x4" keeps ComfyUI busy**: two redos are now queued at a time, so
  the next one is already running while the previous result is still
  being sent. Results arrive in the order they finish. One status line
  covers the whole tap ("Detailing 2/4… 40%") instead of one per redo,
  and drawn-mask jobs (Draw Mask, Fix Artifact, Detail Prompt and their
  redos) now show a percentage.
- **Detailers decode in tiles**: Face/Hand Detail, Draw Mask, Detail
  Prompt, Fix Artifact and the region LoRA pass now use tiled VAE
  encode/decode straight away. On a large (upscaled) image ComfyUI used to
  run out of memory on the full decode first and then retry tiled, which
  cost time on every run.
- **Progress as a live draft**: in a private chat, "Generating… 40%" (and
  every other job's progress) is now Telegram's animated typing-style
  preview instead of a status message that gets edited and deleted. It
  never stays in the chat, shows below the newest image during `/stream`,
  and lists every job at once when several run in parallel. Errors and
  "No faces found"-style outcomes still arrive as normal messages. Groups
  keep the old status message; `PROGRESS_DRAFTS=false` brings it back
  everywhere.
- **✏️ Detail Prompt starts from the prompt as you typed it**: the editor
  now pre-fills the image's prompt without the profile's quality tags, the
  active character's prompt or LoRA trigger words, and the bot adds the
  prefixes and trigger words back when you tap Done (only for LoRAs that
  still run in that pass). They used to be in the text already and got
  added a second time. Regional images still pre-fill the full prompt.
- **✏️ Upscale Prompt shows the prompt as you typed it**: the copiable
  prompt reply before the "send a replacement prompt" entry now shows just
  what you typed — no profile quality tags on the positive, and no negative
  at all if you never wrote one — instead of the full effective prompt with
  the profile's tags, the active character's prompt and LoRA trigger words
  folded in. The upscale still runs with the full prompt: those additions are
  folded back around the edited text, the same way "✏️ Detail Prompt"
  re-applies them. Regional images and images generated before the typed
  prompt was stored keep showing the full one.
- **Mask editor info is folded away**: the detailer settings and LoRA note
  above the prompt fields now sit in a collapsed "Info" dropdown, giving
  the prompts and canvas more room. Needs a relay redeploy.
- **✏️ Detail Prompt's `$` menu lists all your characters and favorites**:
  with a lot saved, the ones at the end of the list used to be left out
  (and some lost their preview). Its search is looser too: letters typed in
  order find a name even with gaps between them. The bot and the mask editor relay need
  updating together for this.
- Mask editor: the brush size is now measured on screen, so it's the same
  in Draw Mask, Fix Artifact and Detail Prompt and on every image. It used
  to depend on the image's resolution and on how much room the editor had
  at load, so Fix Artifact's default brush came out much bigger than Detail
  Prompt's. The slider's default and range changed to match.

- Draw Mask, Fix Artifact and Detail Prompt: the "Draw over the area…, then
  tap Done in the editor" message (with its editor button) is now deleted
  once the drawn mask arrives and generation starts.

- **`/tags` merges a tag both dictionaries know**: searching without a
  `danbooru:`/`e621:` prefix listed a common tag like `1girl` twice, once per
  dictionary, with two copy buttons and two of the `TAG_SEARCH_RESULTS`
  slots. It now takes one line — `1girl (danbooru+e621/general) — 9,100,000
  posts`, the two dictionaries' post counts added together — and one 📋
  button, so a search shows that many *different* tags rather than that many
  rows.

- **⭕ Outline pads only where it must**: the outline pass used to grow the
  canvas by `outline_px` of transparent margin on all four sides, so every
  outlined sticker carried a fresh band of dead border on the edges that
  already had room. It now boxes the subject off its own alpha and pads only
  the edges the grown border would be clipped by, and only by that shortfall —
  plus a small safety band (1.5× the opening blur the outline graph itself
  uses) so the finished border doesn't end exactly on the canvas boundary. A
  subject floating inside the frame keeps the frame it had. The canvas always
  keeps the source's exact aspect ratio: a clipped edge drags its own axis
  and, to hold the ratio, the other axis too, by the smallest amount that
  fits — a 4096² frame that is 70px short at the bottom becomes 4166², never
  4096×4166. (An uploaded PNG whose sides share no divisor gets the nearest
  ratio instead of the exact one, since the exact step there is the whole
  image and would quadruple the canvas.)

### Fixed

- **The mask editors opened a `<ra>` image with the bare tag in the prompt
  box**: "✏️ Detail Prompt" and "🎨 Paint Regions" pre-fill from the prompt *as
  typed* (so the profile prefixes don't come back twice on the way in), which
  meant the editor showed a literal `<ra>` — no hint of whose style the image
  actually has, and nothing to edit — and the tag was then dropped on the way
  back, so a painted re-run lost the artist entirely. The pre-fill writes the
  artist in where the tag was, at the weight it was drawn with, each `/rp`
  region's own artist back in its own box; an image generated before the tag
  existed simply loses the tag there. `<ar:…>` isn't uploaded to those editors
  at all either: they keep the source image's size, so it was only ever
  dropped again on the way back.

- **A `/rp` region's `<ra>` could draw an artist the global line already
  names**: the region roll excluded that region's own tags and the artists
  earlier regions had got, but not the global prompt's — so
  `1girl, wlop` + `[left] red hair, <ra>` could put `wlop` on both characters,
  the opposite of "never one the prompt already names". It showed up twice:
  the "🎨 Artist" credit named the hand-typed one, and the new "🎨 New
  Artist" then deleted the tag the user had written instead of the rolled
  fragment. The global prompt, both sides, is excluded from a region roll now.

- **A `<ar:…>` tag written into a 🎨 Paint Regions box reached the model as
  text**: the two region fields go straight into a region's own
  `CLIPTextEncode`, and only `<lora:…>` was taken out of them — so CLIP
  tokenized the literal `<ar:2:3>` (about six junk tokens) into that region's
  prompt while the size stayed the source image's either way, and Show
  Prompt's region line plus the 📋 copy text carried it back. It also showed
  up without being typed there, since those boxes are prefilled from the
  prompt as typed. Both `<ar:…>` and the new `<ra>` are stripped from the
  region fields now.

- **`/tagcheck` reported its own directives as unknown tags**: a prompt
  containing `<ar:2:3>` came back with "❌ <ar:2:3> — not a known tag" plus a
  "did you mean" hint, since only `<lora:…>` was skipped before the token
  lookup. `<ar:…>` and the new `<ra>` are skipped too now.

- **"🔲 Crop" found nothing to crop on cutouts that had plenty to cut**:
  `build_bg_removal` joins BiRefNet's soft matte straight through, with
  nothing thresholding it, so every cutout carries an invisible haze of alpha
  ~10-60 over the whole frame plus the odd stray speck. The crop boxed the
  subject off its alpha at 8 — frame-wide, so it boxed in the *haze*: the
  result kept most of the frame, and once the aspect lock had to fit that
  inflated box the button reported "nothing to crop" on an image with visible
  margin on all four sides. The subject box is now anchored on the solid core
  (alpha ≥ 128 — the level the outline pass grows from) grown by a fringe
  allowance of 15% of its longer side: an alpha-8 box that stays inside that
  window is the subject, and one that sticks out is re-measured *inside* it,
  tightening its alpha level only as far as the haze forces. So haze is shed
  while the subject's own antialiased edge is kept whole — a faint alpha-20
  edge survives as long as the haze is fainter than it is, which is the usual
  case; where the two alphas overlap, no threshold separates them and the edge
  goes with the haze. "Nothing to crop"
  now also says *why*: a frame with nothing in it, or a subject the aspect
  lock can't frame any tighter. Known limit: a speck at *solid* alpha, far
  from the subject, still widens the box (nothing here labels connected
  regions — noted in TODO).
- **"🔲 Crop" left a 2% margin around what it cut, and on an outlined sticker
  it refused to cut at all**: `_aspect_locked_crop_box` padded the subject box
  by `CROP_PADDING_FRACTION` (2% of its longer side) on every edge before
  locking it to the source ratio. Two harms: the padding re-adds the dead
  transparent border the button exists to remove, which then shrinks the
  subject again inside the 512px Telegram square (on a real 4096² sticker the
  flush box renders the subject at 492px where the padded one would have
  rendered it at 482px — and the padded box never got that far, see below),
  and it inflates the
  box past the canvas whenever the subject already nearly spans a frame —
  which is the *normal* state after ⭕ Outline, since that pass pads exactly
  the shortfall. Live failure: a 4096² sticker whose silhouette spanned 4009
  of 4096 vertically, with ~100px of visible margin left and right, got
  "nothing to crop" — the padding wanted 80px of slack top and bottom and
  there were 44 and 43. The crop is now flush: the box ends on the subject's
  outermost pixel that counts at `CROP_ALPHA_THRESHOLD`, and that same file
  crops to 4009². Nothing visible is lost on the normal path, because
  everything fainter than that threshold already counted as empty canvas.
- Finished images no longer vanish when Telegram has a bad minute: every
  Bot API request is now retried up to 3 times with backoff when Telegram
  answers with a 5xx or the connection drops. Live failure: a completed
  4-image batch died at `sendPhoto` with "Internal Server Error" and the
  chat only got "Something went wrong handling that — check the bot's
  logs." — the generation itself had succeeded, and ~1 minute of GPU work
  was thrown away at the last step. (`python-telegram-bot` 22 removed its
  `auto_retry` option, so the retry is built in now.)
- Post-processing buttons from an older build of the bot (and stale or
  malformed button payloads anywhere: `/settings`, `/lora`, hand-grid,
  LoRA-switch, "Generate Again"…) now answer with a "that button is from
  an older version" toast instead of crashing the handler and surfacing a
  red "something went wrong".
- A ComfyUI job that fails or gets interrupted no longer hangs its chat
  forever: the failure ends the wait immediately even when `/history`
  records it without `completed`, an `execution_interrupted` event counts
  as terminal, and the error text is the same "ComfyUI job <id> failed:
  …" in both the websocket and the polling path. Related: the progress
  watcher survived its own 5s fallback timeout — during a cold model load
  (no websocket traffic for a while) it died, so progress updates went
  quiet for the rest of the run; the watcher now keeps delivering events
  after any amount of socket silence.
- `/character savehouse x | y` shows the usage help instead of saving a
  character called "house" — `save`/`delete` are matched as whole words
  now, like `/fav`.
- "➖" on a LoRA strength stops at 0 (and "➕" at 2.0) instead of storing
  a negative strength; typed-in strengths outside 0–2 are rejected.
- A custom `/settings` value outside a field's bounds ("steps 0", a
  width of 8) is rejected with the reason instead of being stored and
  queued to ComfyUI; the stepper clamps both ends now, not just the floor.
- `/settings` "✏️ Custom value" edits the menu message in place after
  accepting the value — it used to post two fresh messages per change.
- Corrupt stored rows no longer take their whole feature down: a damaged
  pending-result/generation-snapshot/params blob is logged and the row
  reads as expired (or falls back to defaults on import), instead of the
  command dying on a JSON error.

### Security

- Mask/pose editor submissions are only accepted from the user the editor
  was opened for, if they're still on `ALLOWED_USER_IDS`, and only within
  30 minutes of opening it. Before, any validly signed Telegram WebApp
  data was accepted, and it never expired.
- inpaint_relay: rejects malformed submissions (bad or out-of-range
  denoise, oversized masks) with a 400/413 instead of a 500, accepts one
  submission per job, no longer serves FastAPI's `/docs`, and sends
  `Referrer-Policy: no-referrer`, `nosniff` and a Content-Security-Policy
  on the editor pages.
- inpaint_relay: the editor checks onnxruntime-web's files (script,
  `.mjs`, `.wasm`) against pinned SHA-384 hashes before running them.
- inpaint_relay: corrected `docker-compose.example.yml` — it attached a
  `inpaint-relay@docker` headers middleware that was never *defined*, and
  Traefik drops a router with an undefined middleware outright (404, not
  just missing headers). The label is gone; the 0.3.0 note claiming the
  middleware "was defined but unused" had it backwards. Security headers
  come from `server.py` itself either way.
- inpaint_relay: caps the `POST /jobs` image/initial-mask parts (50MB)
  and the embedding upload (10MB) with a 413 instead of buffering bodies
  of any size in RAM, rejects an unknown job `mode` and an empty drawn
  mask with a 400 instead of accepting them.

## 0.2.0 - 2026-10-06

### Added

- **Kontext redo buttons** under every Kontext edit result, both working
  from the original, pre-edit image: **🔁 Same prompt** retries the same
  instruction with a fresh seed, and **✏️ New prompt** asks for a different
  instruction (showing the previous one, with a copy button) instead. Redo
  results get the same buttons.
- **Favorites**: a personal library for tags, artist names and short prompt
  phrases you want to reuse.
  - `/fav <category> <name> | <text> [| <note>]` saves one, and
    `/fav delete <name>` removes it. Names and categories are short
    lowercase handles, and saving under an existing name replaces it.
  - When you save a single tag, the reply shows its tag-database entry
    (source, category, post count) as a typo check.
  - `/favs` browses favorites by category. Each favorite can be copied,
    edited or deleted. Edit changes text, note, category or name one at a
    time; category can be picked from your existing categories.
  - Favorites are stored per Telegram user, not per chat, so they follow you
    across chats and topics and nobody else sees them.
- `/favs` on the main command keyboard.

## 0.1.0 - 2026-10-06

Everything the bot could do when this changelog was started. It was
reconstructed from the git history (commit messages, diffs and the tests each
commit added), one section per day, newest first.

### 2026-10-06

- Added "🪄 Kontext Edit": describe a change in plain English and FLUX.1
  Kontext edits the image. It uses its own Kontext model, not the image's
  checkpoint, and first resizes the source to about 1 megapixel because
  Kontext repeats the scene at larger sizes.
- Reorganized the README.

### 2026-10-01

- Added "🎚️ Redo…" on drawn-mask results: redo with the same mask at a
  different denoise, picked from presets or typed. Later redos keep the
  chosen value.
- Mask editor: the options under the canvas fold away to give the canvas
  more room. They start folded on phones, the editor remembers your choice,
  and a one-line summary shows what "Done" will submit.

### 2026-09-30

- Added "🔀 Switch Model" and "🎛 LoRAs" on an image. They change which
  checkpoint and LoRAs that image's later buttons (detailers, upscale,
  "🔁 Generate Again") use, keeping the prompt.
- Model profiles can skip LoRAs during detailer passes
  (`detailer_disable_lora`), and the mask editor has a toggle for it.
- Model profiles can load a separate VAE with a checkpoint.

### 2026-09-29

- Added the Banana Splitz XXL model profile.
- LoRA discovery adds LoRAs that were already identified to profiles that
  opt in later.
- Detailers use the profile's own denoise, CFG and steps, read from the
  current profile rather than the values saved with the image.
- "✏️ Detail Prompt" can condition the detailer on the tile ControlNet. A
  profile sets the default, and the mask editor has a checkbox for it.
- Fixed: renaming a forum topic and other service messages no longer get an
  "I didn't understand that" reply.

### 2026-09-28

- Mask editor: undo/redo, and Shift-click to draw a straight line from the
  last point.
- Fixed: the "🩹 Fix Artifact" crop could pull away from the image edge.

### 2026-09-27

- LoRA trigger words: set `trigger_words` on a LoRA in a model profile and
  it is added to the prompt whenever that LoRA is active. Missing keys are
  filled in automatically so they're easy to find in the JSON.

### 2026-09-26

- Added LoRA support.
  - `/lora` turns a model's LoRAs on or off and sets their strengths, per
    chat.
  - "ℹ️ Info" looks up a LoRA's trigger words and base model on CivitAI.
    Results are cached.
  - New LoRA files are found at startup, identified on CivitAI, and added to
    matching profiles.
  - `/reload` and "🔁 Reload profiles" pick up edited profiles without a
    restart.
- `docker-compose.yml` became `docker-compose.example.yml`.
- Fixed: `/tagcheck` now splits on sentence-ending periods but keeps tags
  that contain a period intact.
- Fixed: "⚙️ Customize" upscale values were lost when the "already large"
  confirmation came up. Starting an upscale on another image while one was
  waiting for custom values now tells you the first one was dropped.

### 2026-09-25

- "🔍 Upscale 4x" asks whether to use the profile defaults or "⚙️ Customize"
  (denoise and tile ControlNet strength).
- Images are sent as compressed JPEGs by default. A "🖼️ Display" toggle in
  `/settings` switches a chat back to lossless PNG.
- "✏️ Detail Prompt" moved into the mask editor: you mark the region and
  write its prompt and denoise in one place. The prompt is used once and is
  only kept for "🔁 Redo (same mask)".

### 2026-09-23

- Added "✏️ Detail Prompt", a prompt override for detailer passes.
- The post-processing buttons are split over two pages ("⋯ More" /
  "‹ Back").
- Added "📥 Download file", which sends the image as a PNG file with the
  generation settings embedded. Sending that file back to the bot restores
  all its buttons, even without a database entry. Other ComfyUI PNGs show
  their workflow; images without metadata are analyzed.
- Uploads to the mask editor are much smaller (a JPEG at full resolution)
  and have their own, longer timeout.
- Longer Telegram upload timeouts, so large upscales no longer fail at the
  final send.

### 2026-09-22

- "🩹 Fix Artifact" works more like Krita's inpainting: it crops context
  around the mask and runs a second refining pass. Profiles can set their
  own Fix Artifact prompts.
- Mask editor: "🪣 Fill" fills areas you have fully enclosed with the brush.
- Fixed: the CLIP type in the Anima profiles.

### 2026-09-21

- Added "🩹 Fix Artifact": paint over anything unwanted in the mask editor
  to remove or repaint it. Anima models use a dedicated pipeline, and a
  profile can name a different checkpoint for this.
- Added "🔁 x4" to redo a drawn-mask result four times in one tap.
- Added "🧵 Homogenize", a tiled refine pass at the image's own resolution.
- Mask editor: zoom and pan on desktop, and a sharper image when zoomed in.
- Fixed: when ComfyUI signalled "finished" too early (for example on a
  mostly cached job), the bot stopped waiting before the image existed. It
  now confirms completion against ComfyUI's history.

### 2026-09-20

- Added "🖌️ Draw Mask" for hand detailing: a mask editor that opens inside
  Telegram, backed by the separate `inpaint_relay` service. It has a brush,
  an eraser, a brush-size cursor, and two-finger zoom and pan on phones.
- Added "🔁 Redo (same mask)".
- Upscaling can use a tile ControlNet, set per profile.
- Fixed: a fast job could finish before its progress events arrived and wait
  forever; the bot now falls back to asking ComfyUI's history.

### 2026-09-19

- "🖐️ Hand Detail" offers "🤖 Auto-detect" or "✋ Tap to mark" (pick a cell on
  a grid), with "🔍 Finer grid" for small hands.
- A face or hand detailer that finds nothing now says so instead of sending
  back an unchanged image.
- "🐛 Show Prompt" shows exactly what you typed, with a copy button. The tag
  check moved to its own "🔬 Analyze Prompt" button.
- `/model` labels tell apart several versions of one model.
- Added the AutismMix SDXL model profile.
- Fixed: the hand grid preview failed for very large images.

### 2026-09-18

- Added a local tag database with `/tags` search and `/tagcheck`. It updates
  itself monthly from the danbooru/e621 archive. Search ranks by
  popularity and falls back to fuzzy matching; `/tagcheck` sees through
  weight syntax like `(tag:1.2)`.
- Fixed: in forum groups, a reply in one topic could be taken as the answer
  to a question asked in another.
- Progress messages are sent silently.

### 2026-09-17

- Characters can be edited and renamed from `/characters`.
- Line breaks in a prompt are treated like commas.
- Commands show up in Telegram's "/" menu.
- "🔁 Generate Again" now appears below the new images instead of above them.
- Added a confirmation before upscaling an image that is already large.

### 2026-09-13

- Fixed: multi-paragraph messages from newer Telegram clients were silently
  ignored.
- Unknown commands and unsupported messages (stickers, voice notes) now get
  a reply instead of silence.
- The image caption also suggests a negative prompt.

### 2026-09-12

- Added a "---" line to separate a block of negative prompt from the
  positive prompt.
- Added a "📋 Copy" button on analyzed prompts.
- Added the Anima Aesthetic and Anima Turbo model profiles.
- Fixed: when several post-processing buttons were tapped quickly, only the
  first one completed.

### 2026-09-11

- Support for models shipped as separate UNET, text encoder and VAE files
  (Anima).
- Added "🔎 Deep Analyze" with a larger vision model. Photos you upload use
  it automatically.

### 2026-09-10

- Added `/stream` and `/stop` for generating images back to back, with a
  command keyboard at the bottom of the chat.
- Negative prompts with `-tag`.
- Upload a photo to get prompts from it, each with a "🎨 Generate" button.
- Added "🖐️ Hand Detail".

### 2026-09-09

- Added "🏷️ Analyze Image": WD14 tags and a Qwen-VL caption.

### 2026-09-08

- First version: generate images from a prompt through ComfyUI, with live
  progress, `/model`, `/settings`, model profiles, "🔍 Upscale 4x" and
  "✨ Face Detail".
- Saved characters (`/character`, `/characters`).
- "🔁 Generate Again" with a new seed.
- Buttons keep working after a restart.
- Allowlist of Telegram users.
- Docker setup.
