# Hackathon write-up and video

Submission for the AI Alignment Hackathon in Brazil (December 2026): "Even AI saints reward hack, but at least they
know it's wrong". It summarises EA-2, EA-3 and EA-5 (see `experiments/` for the reports behind every number).

## Two-pager

- `main.tex`: the two-pager, with author line. `main_anon.tex` builds the anonymous version (no name or affiliation),
  which is what the hackathon receives. Build each with `tectonic main.tex` / `tectonic main_anon.tex`.
- `figures/fig1_setup.tex`, `figures/fig2_results.tex`: TikZ sources of both figures, built the same way
  (then `pdftoppm -png -r 200 -singlefile figN.pdf figN` for the PNGs). Every quote in them is verbatim from the
  models' replies.

## Video

- `video_script.txt`: the narration (351 words). `video_script_by_beat.txt` splits it by clip and beat, for recording.
  `video_script_v1.txt` is the first draft.
- `video/`: a Matinee project (Claude Code's `matinee` plugin), one folder per clip (`01-why`, `02-setup`,
  `03-results`, `04-close`), shared drawings in `assets/assets.js`, and the brief the clips were built from in
  `BRIEF.md`. Open it with `/matinee:continue` to change or re-export a clip.
- `video/audio/mix_voice.sh` lays a voiceover recording over an exported clip: it denoises, sets the level and turns
  down the Space-bar clicks of the Record take (with `find_clicks.py` and `duck_clicks.py`). The comments at its
  top record what was tried and why it ended up this way, and the start offset used for each recording.

The recordings and exported videos are not in git. They are in S3 at
`s3://retreat-2026/emergent-alignment/writeup/video/`: `audio/` (raw Voice Memos recordings), `renders/` (silent
clip exports), `renders/voiced/` (clips with voice) and `renders/even-ai-saints-reward-hack.mp4`, the submitted video.
To rebuild the video from them: export each clip, run `audio/mix_voice.sh <clip> audio/<recording> <offset>` from
`video/` for each, then join the four voiced clips with ffmpeg's concat demuxer (`-c copy`).
