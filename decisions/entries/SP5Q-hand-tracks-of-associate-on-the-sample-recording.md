# SP5Q — Tracks of the node `associate` on the public sample recording: the cost gate starts most tracks

**Status:** evidence, 2026-12-02 (measured by the session of the hands-only pipeline; repeated by this session).

## Evidence

[`sp5q_hand_tracks_on_the_sample_recording.py`](https://github.com/domisjustanumber/skellytracker/blob/bfa18c86500a244cb8bb5bf21f65eade9575ab2f/decisions/scripts/sp5q_hand_tracks_on_the_sample_recording.py)
runs the `hand` variant of the node `mediapipe_tasks` (`max_instances: 4`, the running mode `video`,
the model `hand_landmarker.task`) one time on each frame, and then the node `associate` on the kept
values for each param set. The recording is the public freemocap sample recording: one person, 3
cameras, 222 frames for each camera, image 720x1280. It has no ground truth of the hand identity.

Run: Windows 11, CPU, Python 3.13.18, mediapipe 1.2.2, opencv 5.1.0, numpy 2.5.5, skellytracker at
`053ed39c`. Command: `uv run --no-sync python -B <script>`, about 1 minute. 3 runs gave the same
output: 2 by the first session and 1 by this session. The script has no random value, so the spread
is 0.

1. **The landmarker.** The values are for Cam1, Cam2 and Cam3.

   | | Cam1 | Cam2 | Cam3 |
   |---|---|---|---|
   | Median hand box, px | 58 | 80 | 69 |
   | Frames with 0 hands | 68 | 39 | 51 |
   | Runs of frames with no hand | 24 | 11 | 13 |
   | Runs longer than `max_age` 10 | 1 | 0 | 1 |

2. **Why a new track starts, with the defaults.**

   | | Cam1 | Cam2 | Cam3 |
   |---|---|---|---|
   | Tracks | 28 | 39 | 38 |
   | A live track is free, cost above `max_match_cost` 0.8 | 22 | 35 | 34 |
   | No live track | 3 | 2 | 3 |
   | Each live track matched | 3 | 2 | 1 |
   | Cost to the nearest free track, median | 0.93 | 0.99 | 0.95 |

3. **Param sets.** Tracks for Cam1 / Cam2 / Cam3, and the changes of `side` inside a track.

   | Param set | Tracks | Side changes |
   |---|---|---|
   | defaults | 28 / 39 / 38 | 12 / 9 / 6 |
   | `side_vote_frames: 1` | 28 / 39 / 38 | 36 / 34 / 13 |
   | `predict_max_gap_ms: 0` | 34 / 44 / 41 | 13 / 9 / 5 |
   | `keypoint_distance_px: 400` | 16 / 16 / 16 | 18 / 9 / 7 |
   | `keypoint_distance_px: 800` | 10 / 7 / 11 | 18 / 10 / 5 |
   | `max_match_cost: 0.95` | 20 / 26 / 24 | 16 / 10 / 6 |
   | `max_match_cost: 1.0` | 11 / 6 / 8 | 20 / 9 / 8 |
   | `max_age: 30` | 16 / 32 / 29 | 12 / 13 / 7 |

## What the numbers show, and their limits

- On this recording the cost gate starts most tracks. A gap of the landmarker starts few: 2 runs of
  3 cameras are longer than `max_age`.
- `keypoint_distance_px` is a pixel value. Thus its default depends on the image size and on the
  hand size. The hands of this recording are small: 58 to 80 px.
- A lower track count does not show correct joins, because the recording has no ground truth. The
  side changes inside a track rise when the gate is wider.
- The 5-frame vote of the side removes side changes: 12 / 9 / 6 with it, 36 / 34 / 13 without it.
- The hand tracker of upstream `development` has the same defaults in its code. It did not run on
  this recording.

The user decided on 2026-12-02 that `associate` keeps these defaults
([ADR-H3PV](H3PV-associate-node-gives-rows-an-identity.md)). The work on the defaults waits for a
recording with large hands and a known hand identity. The implementation plan holds it under "Later
item A".
