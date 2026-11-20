# Step 5: live app test (before the hat camera)

Date: 2026-11-08. App: `app.py` (Tkinter) with `src/app/pipeline.py`, `decide.py`, `speech.py`, `source.py`;
settings in `config/app.yaml`. CPU only (no GPU, see docs/gpu_options.md).
The hat camera arrives tomorrow, so today the app ran on **test photos, a video made from them, and a 30-second
check that the laptop camera path opens**. The walking test is the last section, still empty.

```
python app.py                      the hat webcam (camera_index in config/app.yaml), same as --camera
python app.py --video walk.mp4     a video file, every frame once (since 2026-11-17: played in real time)
python app.py --images <folder>    photos, each held image_hold_frames (40) frames, so "3 of the last 5" can work
                                   (since 2026-11-17: each photo image_hold_s = 2 s at 30 frames per second)
```

![the app window during the photo run](live_gui.png)

## Models loaded (printed at startup)

```
obstacles: YOLO11n models/yolo11n.pt (COCO, 15 classes kept)
stairs head: SVM, models/stairs_svm.joblib (trained 2026-11-07 19:39); chosen by results/stairs_metrics.json
             (round 2, val accuracy), because no results/stairs_choice.json (run 14_choose_model.py --head stairs)
place head:  SVM, models/place_svm.joblib (trained 2026-11-07 19:44); chosen by results/place_metrics.json
             (round 2, val accuracy), because no results/place_choice.json (run 14_choose_model.py --head place)
```

- The app reads the same model choice as `17_evaluate.py` (`src/models/heads.py`). After tomorrow's
  `14_choose_model.py` it takes the cross-validated choice; until then, the round-2 models (SVM for both heads).
- Every head runs with **onnxruntime**: about twice as fast as PyTorch on our CPU (12.7 ms against 27.4 ms per
  ResNet-18 pass). The SVM heads use an ONNX copy of the frozen ImageNet ResNet-18 (`models/resnet18_features.onnx`,
  made automatically the first time). Check against the PyTorch path on all test photos: same answer for 148 of
  148 place photos and 102 of 103 stairs photos (one borderline photo flips; accuracy unchanged, 0.922 / 0.858).

## What was tested today

| test | how | result |
|---|---|---|
| photos | `--images`: all 251 test photos (103 stairs, 148 place) in a fixed random order, plus one darkened copy; 40 frames each = 10 080 frames, voice off | runs to the end; 489 messages; see below |
| video | `--video`: 72 s, 1280x720, 10 FPS, made from 24 test photos (corridor, elevator, stairs, rooms; cropped to fill the frame like a camera), 3 s per photo; the switches turned off and on during the run | 13.3 FPS; 22 messages |
| laptop camera | `--camera`, 30 s, voice off, nothing saved | opens, 289 frames, 9.6 FPS |
| voice | 3 messages sent quickly through the background speaker | see "Voice" |
| Save frame / Record | pressed during the photo run | `frame_*.jpg` (960x540) and `record_*.mp4` (150 frames, 10 FPS) both readable; the privacy reminder is printed ("check that no face is recognisable ... before committing it") |

Example of a saved frame (boxes with confidence and zone, stable stairs / place / light at the top):
![saved frame](live_frame.jpg)

## Speed (CPU)

| source | frame size | FPS with the window | pipeline per frame (median / 90 %) |
|---|---|---|---|
| video | 1280x720 | **13.3** | 52 / 79 ms |
| laptop camera | 1280x720 | **9.6** | 67 ms |
| photos | 227 to 640 px, mostly square | 8.3 (10.4 without the stalls, see below) | 77 / 117 ms |

Per frame type in the photo run: YOLO only 70 ms (6 096 frames), + stairs head 82 ms (2 988), + place head
89 ms (664), both heads 106 ms (332). The step-1 estimate was 10.5 FPS; the camera-size frames reach 10 to 13.
Square photos are slower because YOLO pads them to 640x640 (a 1280x720 frame only to 640x384).
During the photo run 192 frames took over 0.5 s each (198 s in total), in two blocks while the window was
hidden (the screenshots taken then show a minimized window); without them the median loop is 96 ms.

## The decision rules, seen working

- **Stable in 3 of the last 5 checks**: after a change, the old value stays for a moment: stairs (checked every
  3rd frame) about 1 s, place (every 10th frame) 2 to 3 s. The saved frame above is an office photo 20 frames
  in, and the place shown is still the previous photo's "bathroom". When the photo changes, a stable "stairs
  going ..." was carried into the first frames of the next photo 9 times (in a real walk the scene changes
  slowly, so this matters less).
- **Priority** stairs > obstacle ahead > obstacle left / right > place: with stairs and a chair both stable,
  "stairs going up" comes first and the chair only in the gaps when stairs is blocked by the 3-second rule
  (photo 059: stairs going up 0.0 s, chair ahead 0.1 s, office 1.9 s, chair ahead 3.2 s).
- **Never the same message within 3 s**: 0 of 489 messages broke it; a stable staircase is repeated about every
  3 s ("stairs going up" at 09:28:10, :13, :18, :21 in the screenshot).
- **Place only when it changes**: of the 118 place photos (not "other"), 26 correctly got no place message
  because the place was already the current one. "other" is never spoken (0 times).
- **"too dark" once, heads skipped**: the darkened copy and two very dark test photos: "too dark" was said once
  each, and the heads did not run on those 120 frames.
- **Switches** (video run): no obstacle message while obstacles were off (frames 90 to 180), no stairs message
  while stairs was off (300 to 390), no place message while place was off (500 to 590). A switched-off part
  forgets its old checks, so it needs 3 fresh checks after switching on (stairs: 7 frames later).

## End to end on the test photos (what was said while each photo was on screen)

| photos | right | wrong | nothing |
|---|---|---|---|
| stairs up (44) | 41 "stairs going up" | 2 only "going down" | 1 |
| stairs down (15) | 11 "stairs going down" | 3 only "going up" | 1 |
| place, not "other" (118) | 107: 81 said + 26 already the current place | 6 another place said | 5 |
| no up / down stairs (192: 148 place + 44 none) | 169 no stairs message | 14 false "stairs going ..." | (+ 9 carried over from the photo before) |

The wrong answers come from the models (the stairs SVM finds 11 of 15 down photos on the test set too), not from
the decision rules. 489 messages in 20 minutes is about 24 per minute, with a new photo every 5 s; a real walk
changes more slowly, but whether this is too chatty can only be judged in the walking test.

## Voice

pyttsx3 with a **fresh engine for every message** in the background thread (`src/app/speech.py`; the shared engine
goes silent on Windows from the second message on). Three messages sent quickly: `say()` returned at once;
"test one" spoken (2.5 s, includes starting the engine), "test two" dropped (still waiting when "test three"
came: the newest replaces the old unspoken one), "test three" spoken (1.6 s, so not silent).

## Problems found today

1. **"too dark" on a video with black bars**: the first test video had the photos letterboxed in black; the light
   check averages the whole frame, so dim photos fell under the "dark" limit (0.20) and the heads were skipped (a
   "down" staircase got "too dark" instead). Made again cropped to fill the frame: no "too dark", both down
   staircases found. The hat camera has no black bars, but the limit 0.20 must be checked in a real dim corridor.
2. **Overlay text was garbled**: OpenCV draws thick text wider than thin text, so the black outline drifted away
   from the white letters. Now white text on a black box.
3. **Messages lag a scene change** by about 1 s (stairs) and 2 to 3 s (place): the price of "3 of the last 5".

## Walking test (hat camera)

### Walk 1: home, before fixes (2026-11-11)

Camera: **Thronmax Stream Go X1 Pro**, held in the hand at head height, tilted a little down (not yet on the
hat). Route: hallway, a room, the bathroom, up the stairs, down the stairs (about 2 minutes). Models: fine-tuned
stairs and place heads (chosen by 5-fold cross-validation, trained 2026-11-11). Command:
`python app.py --camera --log results/walk_test_1_log.txt --seconds 130`, voice on. Only text was saved (family
in view): no frames, no video.

**Camera check (before the walk)**

| | |
|---|---|
| camera index | **1** (0 = the laptop's own camera); set in config/app.yaml |
| asked / real size | 1280x720 / 1280x720, MJPG |
| capture speed alone | 15.2 FPS over 20 s (8.9 FPS in a darker spot): the camera lowers its frame rate in dim light (auto exposure), asking for 30 FPS does not change it |
| 720p or 1080p | 720p shows the **full view** (scaled down), not a crop: the same objects fill the same part of the width at 1280x720 and 1920x1080, feature matching gives a scale of 1.49 (1.5 = same view). So the QU photos (1920x1080, resized to 1280x720) and the live 1280x720 frames see the same field of view |
| camera_hfov_deg | **82** (spec: 90 degrees diagonal; 16:9 -> about 82 horizontal), also right at 720p |

**Speed during the walk**: 7.6 to 13.0 FPS (median 11.3, from the status line every 2 s), the lowest (about 8)
on the dim stairs, where the camera itself slows down.

**What it said** (40 messages in 106 s, full log in `walk_test_1_log.txt`; the times of the route are not known,
so the matching below is from the order of the route and the status lines):

| time | it said / showed | where (most likely) | right? |
|---|---|---|---|
| 07:16 to 07:37 | "office", "person on the right / ahead / left" (8 times), "couch on the right" | start: living room with family | place wrong (a living room is not in our classes, closest is "other"); persons and couch right, but too often |
| 07:32, 07:39 | "stairs going down", then "stairs going up" | living room / hallway (the stairs are visible from the living room) | probably stairs in view at a distance, direction flips |
| 07:42 to 07:51 | "corridor", "potted plant on the right / ahead / left" | hallway | right |
| 07:52 to 07:57 | "bathroom", then "corridor" | bathroom | **right** (said within about 1 s of entering) |
| 08:03 to 08:21 | "stairs going down", then "stairs going up" (4 times), "too dark" | up the stairs (dim stairwell) | mostly right; one wrong "down" at the bottom; "too dark" once in the darkest part (heads skipped there) |
| 08:21 to 08:38 | "person ahead / left / right" (8 times), "stairs going down" (3 times) | top of the stairs, then down the stairs, a family member in view | stairs down right; persons right |
| 08:45 to 08:52 | "chair ahead", "office", "stairs going down", "corridor" | back downstairs | "office" and "stairs going down" probably wrong |
| 09:03 | (app stopped) | | camera read failed, see below |

**What went wrong or was missed**

1. **The app stopped after 106 s**: one failed camera read ("the camera stopped giving frames", probably the USB
   cable moving while walking) ends the app. It should try again for a moment and only then give up.
2. **It talks too much**: 40 messages in under 2 minutes (about 23 per minute). The worst part is a moving
   person: "person on the left", "person ahead", "person on the right" are different messages, so the 3-second
   rule does not stop them (16 person messages). Stable stairs are repeated every 3 s while in view (6 times
   "stairs going down").
3. **Place "office" for the living room** (2 times): a home living room is not one of our classes; "other" would
   be the honest answer. Not a problem at QU, but it shows the place head guesses confidently outside its classes.
4. **Stairs direction flips** at the bottom and top of the stairs ("down" then "up" within 4 to 7 s), and
   "stairs going down" twice where there were probably no stairs in front.
5. **"too dark" once** on the dim stairwell: the light limit (mean V 0.20) was reached for a moment; the heads
   were skipped there, which could hide stairs in a dark stairwell.
6. Start-up: once (before the walk) the app failed to start with a torchvision import error ("operator
   torchvision::nms does not exist"); the next three starts were fine.

**What worked**: the camera at index 1 with 1280x720 MJPG; corridor and bathroom said at the right moments;
"stairs going up" while walking up and "stairs going down" while walking down; obstacles (persons, couch,
plants, chair) with the right side; voice and the log ran the whole time.

### App fixes after walk 1 (2026-11-11, no retraining)

All settings in `config/app.yaml`.

| problem in walk 1 | fix |
|---|---|
| one failed camera read ended the app | a failed read is tried again (camera reopened after 0.5 s); after `camera_retry_s` (3 s) the screen shows "camera lost" and it is said once; it keeps trying and continues by itself when frames come back |
| too many "person ..." messages | one obstacle class at most once per `obstacle_repeat_s` (5 s), whatever its side; ahead always spoken; left / right only when close: box at least `side_min_height` (0.5) of the frame height, about a standing person 3.5 m away (the camera sees about 52 degrees vertically); low things to the side (chairs) then only when very near, which the distance sensors cover anyway |
| stairs direction flipping | after "stairs going up/down", the other direction only when it has held `stairs_flip_hold_s` (1.5 s) and comes `stairs_flip_gap_s` (4 s) after the last stairs message |
| "too dark" skipped the stairs head | the stairs head always runs; in the dark only the place head is skipped; "too dark" at most once per `too_dark_repeat_s` (30 s) |
| fixed frame intervals, "3 of the last 5" | stairs head on every frame; place head as often as the speed allows (more often above `min_fps` 8, less often below, at least once per second); an answer counts when it holds the majority of the checks in its time window (stairs 0.6 s, place 2 s, obstacles 0.6 s, light 1 s; at least 2 checks) |

Order of messages: stairs > obstacle ahead > close obstacle on the side > "too dark" > new place ("too dark" after
the obstacles: a person ahead in the dark matters more; before the place, which is not guessed in the dark).
For the doctor: `docs/what_the_hat_detects.md`.

**Tests** (the rules on simulated results; the camera loss with a fake camera; the whole app on the test video
and on 30 test photos):

- a far person walking left -> ahead -> right: only "person ahead", once; a close one: "person on the left",
  "person ahead" 5 s later, "person on the right" 5 s later;
- 5 s "up" then "down": "stairs going down" at 7.2 s (hold 1.5 s and 4 s after the last "up"); a 0.5 s "up"
  blip inside a "down" staircase: ignored;
- 70 s in the dark with stairs from 20 s: "stairs going down" still said, "too dark" at 0, 30 and 60 s;
- camera gone for 6 s: "camera: trying again" on screen, "camera lost" said once after 3 s, video back by
  itself;
- 30 test photos (`--images`): 44 messages, none for things on the side.

**Speed and reaction on the test video** (72 s, 1280x720, 24 photos; old and new app run one after the other,
both **on battery with other programs open**, so slower than plugged in):

| | before (every 3rd / 10th frame, 3 of 5) | after (every frame, time windows) |
|---|---|---|
| FPS | 9.9 | 6.8 |
| stairs head runs / place head runs (720 frames) | 240 / 72 | 720 / 108 |
| "stairs going down", first down staircase found (no "up" before) | 6 frames, about 0.6 s | 3 frames, about 0.4 s |
| "stairs going down", 24 s after an "up" message | 6 frames, about 0.6 s | 13 frames, about 1.9 s (flip rule: 1.5 s hold) |

The stairs head on every frame costs about 3 FPS on battery; the place head already runs only once per second,
so 8 FPS is not reached on battery (times per frame: YOLO 124 ms, stairs head 18 ms, place head 27 ms, picture
preparation 11 ms).

**Plugged in, after the v2 retrain** (2026-11-12, the same video, final app): **8.3 FPS**, the place head on 431
of the 720 frames (the speed rule lets it run about every 0.2 s instead of once per second). The new stairs model
(QU weight 3, down rule, direction share) says "stairs going up" for the two down photos at frames 151 to 210
(the old model said "down" for the second one); the second down staircase gets "stairs going down" after 16
frames (1.9 s, the flip rule after the earlier "up" messages). New message: "stairs ahead, careful" when the stairs
head sees stairs but is not sure of the direction (see `results/accuracy.md`). Note: the flip rule also delays a
"down" warning at the NEXT staircase if the last stairs message was "up" (here 24 s earlier): it could be
limited to a few seconds after the last stairs message.

### Walk 2: QU, free walk (no planned route) (2026-11-12)

**What this test was**: three runs at QU in which the wearer walked around freely to try the hat as a whole,
**not** aimed at stairs. The log files were named for a stairs test that was planned first; they are kept as
they are:

| run | log file | time | length |
|---|---|---|---|
| free_walk_1 | `uni_walk_stairs_down_1.txt` | 14:17:41 | 60 s |
| free_walk_2 | `uni_walk_stairs_down_1b.txt` | 14:19:14 | 120 s |
| free_walk_3 | `uni_walk_stairs_down_1c.txt` | 14:22:25 | 120 s |

**We cannot mark each message right or wrong**: the route was not planned and nobody noted what was in front of
the camera when, so there is no ground truth per message (and no "steps before the stairs edge"). What the logs
DO show is speed, how much the hat talks, how steady its answers are, and two rule problems that are wrong
whatever was in front of the camera (marked **rule problem** below).

Setup: app after the walk 1 fixes and the v2 retrain (stairs: fine-tuned, down rule P(down) >= 0.141, direction
only with >= 0.93 share; place: fine-tuned), `python app.py --camera --seconds 60/120 --log ...`, voice on.
Camera: Thronmax on index 1, on the hat or held at head height (not noted which). Camera check before the runs:
1280x720 MJPG, **30.0 FPS** capture over 10 s, no failed reads. Laptop **on battery** (97 %). Only text was
saved (people around): no frames, no video.

**Numbers from the logs** (the status line every 2 s shows the stable answer at that moment)

| | free_walk_1 | free_walk_2 | free_walk_3 | walk 1 (home, before fixes) |
|---|---|---|---|---|
| FPS on average (on battery) | 7.9 | 8.2 | 8.1 | 11.3 median (old app: heads not on every frame) |
| messages | 25 in 60 s | 29 in 120 s | 48 in 120 s | 40 in 106 s |
| **messages per minute** | **25** | **14.5** | **24** | 23 |
| stairs messages | 13 (3 down, 8 up, 2 careful) | 13 (1 down, 12 careful) | 33 (21 up, 12 careful, **0 down**) | 11 |
| place messages | 11 | 9 | 13 | 6 |
| obstacle messages | 1 | 7 | 2 | 22 |
| stable stairs answer changed (between 2-s status lines) | 10 of 27 | 10 of 57 | 30 of 57 | |
| "camera lost" / "too dark" | 0 / 0 | 0 / 0 | 0 / 0 | app stopped / 1 |

**What worked**

- The camera ran the whole 5 minutes with no lost frames; the app closed by itself at the end of each run.
- Speed: about **8 FPS on battery** with every head on every frame (the `min_fps` 8 target is just reached;
  5.0 to 10.1 FPS in the status lines, the lowest in the first seconds).
- Obstacles: the fix from walk 1 works: 10 obstacle messages in 5 minutes (walk 1: 22 in under 2 minutes), the
  same person class not repeated within 5 s.
- Nothing was said in the dark and no "too dark" (QU corridors are bright).

**Clear problems in the logs**

1. **"going down" blocked by the flip rule (rule problem, safety).** In free_walk_3 the stable stairs answer was
   "down" 6 times (status lines at 50, 66, 87, 95, 101, 103 s), but "stairs going down" was **never** said:
   after a "going up", the flip rule needs 4 s since the last stairs message, and "going up" or "careful" was
   said about every 3 s, so the 4 s never came. Whether there really was a down staircase is not known, but if
   there had been, the hat could not have warned. This is the risk noted after the v2 retrain above, now seen
   live.
2. **The same stairs message every 3 s.** As long as stairs stay in view, "stairs going up" is repeated every
   3 s (free_walk_1: 8 times, free_walk_3: 21 times) and "stairs ahead, careful" too (free_walk_2: 11 times
   from 1 to 36 s, nearly all 3 s apart). Stairs are 59 of the 102 messages.
3. **Two stairs messages back to back (rule problem).** "stairs ahead, careful" and then "stairs going up" in
   the same second (free_walk_3, 84 s and 105 s; also 1 s apart at 87 s): "careful" and "going up" have
   separate repeat keys, so neither blocks the other.
4. **"going up" repeated in free_walk_1**: "stairs going down" 3 times in the first 12 s, then "stairs going up"
   8 times (32 to 53 s). If the wearer was facing one staircase all the time, one of the two is wrong; not
   known without a planned route.
5. **Place names switch**: corridor > elevator > corridor > elevator ... (33 place messages in 5 minutes, 11 per
   minute in free_walk_1), with "bathroom" 3 times and "classroom" once in between. A real change of room every
   few seconds is unlikely in a free walk, so most of these are probably wrong.
6. **The place is said again after a short "other" (rule problem)**: "other" resets the remembered place, so one
   short "other" makes the hat say "corridor" again (free_walk_1: "corridor" 5 times in a row, 29 to 46 s).
7. **A stairs message on the first frames**: free_walk_1 said "stairs going down" in its first second and
   free_walk_2 "careful" + "going down" in its first 2 s: two checks are enough at the start, when the window
   is not yet full.

Compared with **walk 1 (home, before fixes)**: the person flood is gone (fix 2), the app no longer stops (fix 1;
no read failed today), stairs are checked on every frame; but the hat **still talks about as much** (14 to 25
messages per minute against 23), now because of stairs and place messages instead of persons, and the stairs flip
rule from fix 3 turned out to be able to block "down" completely.

**Changes we would make (not made yet; to decide with the team)**

1. **Never let the flip rule block "down"**: the flip hold/gap only for a switch TO "up"; a switch to "down"
   needs only its normal 0.6 s majority. And count the 4 s gap from the last "going up/down" message, not from
   "careful". Safety first, as in the model choice.
2. **A longer repeat time for the same stairs message**: e.g. `stairs_repeat_s: 10` while the answer stays the
   same, and say it again at once only when the stairs were gone ("none") for a few seconds and come back.
3. **One gap for all stairs messages**: no two stairs messages within e.g. 2 s, except that "going down" may
   always come (it is the warning that matters).
4. **Steadier place names**: a longer place window (e.g. 4 s instead of 2 s) and a clearer majority (e.g. 60 %
   instead of more than 50 %); optionally only when the place head's mean probability in the window is above a
   limit (e.g. 0.6), otherwise stay silent.
5. **Do not say the place again after a short "other"**: "other" resets the place only when it has held e.g.
   10 s; and the same place not again within e.g. 30 s.
6. **Quiet start**: no message in the first 1 s (the windows are not full yet).

These are app settings (config/app.yaml) and rules (src/app/decide.py), no retraining. Their values should be set
on the test video and the planned walk below and then checked on another walk, not tuned on one log.

### Plan for walk 3: QU, planned test

**Frames** (added 2026-11-15): `python app.py --camera --seconds 90 --log results/uni_walk_<name>.txt
--frames-dir <scratchpad folder>` saves **one frame per second** (`frames_every_s` in config/app.yaml), named by
the time like the log lines, to a folder OUTSIDE the project (the app refuses a folder inside it, so frames never
get into git), and **skips every frame in which YOLO sees a person** (any confidence >= 0.25; with the obstacle
switch off nothing is saved, nobody checked). Tested on the test video: 13 frames saved, 1 skipped (a person),
a folder in the project refused. Even so, a teammate looks at every saved frame and deletes any with a face
before anyone else sees them; the folder is deleted after the analysis. The frames are only for us to see what
the camera saw at each message.

**The runs** (one app run each, 60 to 90 s, laptop plugged in if possible, camera ON the hat):

| run | what the wearer does | where |
|---|---|---|
| stairs_down_1, _2, _3 | stands 5 s, walks at normal pace to the top of a staircase, stops at the edge, stands 10 s | 3 different staircases (note the QU place id, e.g. stairE; at least one not in our photos) |
| stairs_up_1, _2 | the same toward the bottom of a staircase | 2 staircases |
| stairs_pass | walks along a corridor past the top of a staircase without facing it | false alarms |
| corridor | walks along a corridor, no stairs in view | |
| classroom | walks from the corridor into an empty classroom | |
| elevator | stands at closed doors 10 s, doors open 10 s, goes inside | |
| bathroom | only if empty and with permission | |

**What a teammate notes** (one sheet per run; the app's log has the clock time, so the teammate notes clock
times, e.g. the phone clock with seconds):

- the clock time of start, of each change (turn, door opens, enters the room, first step down the stairs) and of
  the stop at the edge;
- what was in front of the camera in each part (and the QU place id);
- how many steps before the edge the first stairs message came (counted out loud by the walker);
- any message that was wrong or missing, and if it talked too much;
- hat or hand, light (bright / dim), people around.

**Afterwards**: per run a table time / said / what was in front / right or wrong; steps before the edge;
false stairs messages per minute; messages per minute; FPS. Compared with walk 2 and with the app before the
changes (same logs replayed are not possible, so the changes are first checked on the test video).

### Voice: speak only when certain (2026-11-15, after the QU free walk; no retraining)

The team's notes from the QU walk: the voice talks far too much; it must speak only when there is really something
it was trained for, and only when it is almost certain; stairs messages only "stairs going up" / "stairs going
down". Changes (src/app/decide.py, settings in config/app.yaml):

| rule | before | now |
|---|---|---|
| when a class is spoken | it held the majority of the checks in its time window | its probability, **averaged over the time window** (stairs 0.6 s, place 2 s), reaches its `speak_min_prob` (table below) |
| stairs messages | "stairs going up / down", "stairs ahead, careful" (down rule P(down) >= 0.141, direction share 0.93) | only "stairs going up" / "stairs going down"; "careful", the down rule and the direction share are gone |
| repeating stairs | the same message every 3 s while in view | **once** when it becomes certain; again only when it was gone for more than 5 s |
| up / down switch | the other direction only after 1.5 s hold and 4 s since the last stairs message (could block "down" for ever, walk 2) | only a switch to "up" right after "down" on the same staircase waits (1.5 s, 4 s); **"down" is never held back** |
| place | when it changed; "other" reset it (so "corridor" again after a short "other") | only when **entering a new place**: certain for at least 2 s and not the last place said; "other" never said and never resets |
| obstacles | ahead always; left / right when the box was at least half the frame high; once per type per 5 s | only **ahead and close**, YOLO confidence averaged over 0.6 s >= **0.6**, once per type per **10 s** |
| amount | one message at a time | at most **one message every 2 s**, most important first: stairs > obstacle > "too dark" > place |
| "too dark" | once per 30 s | once per **60 s** |
| screen | the stable answers | every answer with its % (averaged), marked when certain; boxes grey (too weak), orange, red (ahead and close) |

**Speak thresholds** (scripts/2_training/14_choose_model.py `--thresholds-only`, from the held-out predictions of the 5-fold
cross-validation of the kept models, never the test set): per class the smallest probability at which a spoken
message is right on at least 95 % of the held-out photos (`speak_min_precision` in config/train.yaml). "Silent" =
real photos of the class the voice says nothing about; "as another class" = a wrong message.

| class | threshold | real held-out photos | spoken right | silent | as another class | precision | on the QU held-out photos alone |
|---|---|---|---|---|---|---|---|
| stairs up | 0.758 | 431 | 347 (81 %) | 79 | 5 | 0.951 | 20 of 37 spoken, 13 silent; 22 spoken, precision 0.91 |
| stairs down | 0.96 | 166 | 100 (60 %) | 52 | 14 | 0.952 | 16 of 32 spoken, 14 silent; 20 spoken, precision **0.80** |
| corridor | 0.893 | 303 | 251 (83 %) | 47 | 5 | 0.951 | 13 of 24 spoken, 11 silent; precision 1.0 |
| elevator | 0.886 | 83 | 57 (69 %) | 21 | 5 | 0.950 | no QU photos in train |
| classroom | 0.805 | 251 | 185 (74 %) | 62 | 4 | 0.954 | 14 of 24 spoken, 6 silent; precision 1.0 |
| office | 0.974 | 217 | 79 (36 %) | 124 | 14 | 0.952 | 4 QU classroom photos said "office" (all wrong: QU has no offices) |
| bathroom | 0.345 | 247 | 226 (91 %) | 19 | 2 | 0.954 | no QU photos in train |

Stairs: v2 fine-tuned model (QU weight 3); place: fine-tuned (QU weight 1). The place cross-validation was run
again today (its held-out predictions had not been saved in v2): same folds and settings, every fold gave exactly
the v2 numbers. The thresholds hold for **single photos**; the app averages over 0.6 s / 2 s, which makes a
spoken message more reliable, not less. On the hat-camera photos alone the precision is lower for stairs (down
0.80: 4 of 20 "down" messages were wrong); the thresholds are set on all held-out photos because there are only
114 QU ones. **The price**: 4 of 10 down photos and 2 of 10 up photos stay silent, on the QU photos half of them;
job 2 (training the stairs head better) is meant to lower this.

**Obstacles**: YOLO11n is ready-made and we have no labelled obstacle photos of our own, so its threshold could not
be chosen by cross-validation like the heads: 0.6 as asked (averaged over 0.6 s). "Close" = the bottom of the box
in the lowest 10 % of the frame (`obstacle_close_bottom: 0.9`): with the camera at about 1.7 m, tilted 10 to 15
degrees down and 52 degrees of vertical view, a point on the floor is at the bottom edge of the frame at about 2.0
to 2.3 m and at 90 % of its height at about 2.3 to 2.8 m. So an obstacle is said when it stands within about
2.5 m (or nearer, when its foot is already out of view). The rule does not depend on the kind of object (a
box-height rule would: a chair is never as tall as a person). On the test photos (taken with other cameras) it is
only roughly right.

**Rule tests** (simulated frame results, 10 per second): down for 10 s -> said once; down at 80 % -> silent; down,
gone 3 s, back -> not again; gone 6 s -> again; down then up -> "up" 4 s after "down"; up then down -> "down" at
once (only the 2 s gap); corridor -> said after 2 s, a 1 s "other" in between -> not again, then elevator -> said
(3.8 s after entering: 2 s average + 2 s certain); place at 70 % -> silent; a close chair ahead at 0.7 for 25 s ->
at 0, 10, 20 s; on the left, far away, at 0.5 confidence, or seen in only half the frames -> silent; stairs +
chair + corridor at once -> 2 s apart in that order; dark for 130 s -> "too dark" at 0, 60, 120 s; stairs "none"
and place "other" -> never said. All as intended.

**Before / after** (the same test sources, voice off, laptop plugged in; before = the app of 2026-11-12):

| | test video, before | test video, after | 30 test photos, before | 30 test photos, after |
|---|---|---|---|---|
| messages | 29 | 16 | 40 | 29 |
| **messages per minute** | **20.8** | **11.1** | **16.9** | **12.2** |
| stairs messages on stairs photos: right / wrong | 4 / 2 | 2 / 1 | 8 / 1 | 5 / 0 |
| stairs messages on photos without stairs | 3 | 0 | 4 | 1 |
| place on place photos: right / wrong | 11 / 1 | 5 / 0 | 8 / 3 | 8 / 1 |
| obstacle messages | 5 | 4 | 6 | 4 |
| FPS | 8.6 | 8.3 | 8.5 | 8.4 |

(Test video: 72 s, 24 test photos, 3 s each; 30 test photos: 40 frames each.) Both sources change the scene every
3 to 5 s, far more often than a walk, and every new photo is a "new place", so the drop is smaller here than it
will be on a walk (in walk 2 most messages were the same stairs message every 3 s and switching place names, which
the new rules stop). Stairs on the test video: the up staircase is said at once (frame 364); the first down
staircase (frames 151 to 210) is not said, and its second photo is said "up" (the model is sure and wrong there,
as before); the last down staircase is **certain at frame 635 but said at frame 650**: "corridor" had been said at
frame 633 (the 2 s place window still held the corridor photo before it), and the 2 s gap between messages held
"stairs going down" back for about 2 s. That is rule 4 exactly as asked, but it delays the most important message.

**Open points**
1. The 2 s gap can delay "stairs going down" by up to 2 s (seen above). Letting "stairs going down" skip the gap
   (one line in decide.py) would remove that; not done, because the rule was asked as it is. **Done 2026-11-16**
   (asked at QU before walk 3): "stairs going down" now skips the gap. Rule tests: up then down -> "down" at
   1.6 s (was 2.1 s, now as soon as the 0.6 s average is certain); "corridor" then down 0.8 s later -> said at
   once (was 2 s later); everything else still waits 2 s (up after a chair, a chair after "down").
2. Many real stairs stay silent (60 % of the down photos spoken on the held-out photos, 50 % on the QU ones), and
   on the hat-camera photos the down precision is 0.80, not 0.95. Job 2 retrains the stairs head for this.
3. The "close" rule for obstacles is computed from the camera geometry, not measured: check it on the next walk
   (a chair at 3 m and at 2 m).

### Walk 3: QU quick (2026-11-16): two exploratory runs

Two **exploratory** runs of 120 s with the hat camera, voice on, **no planned route**: the tester walked freely to
see how the hat behaves and what has to improve. So right / wrong below is judged only from the saved frames, and
nothing was changed after the runs. Models v3 (= the v2 weights), the speak thresholds of 2026-11-15, and "stairs
going down" skipping the 2 s gap (changed the same day). With `--frames-dir` 1 frame per second went to the
scratchpad (never a frame in which YOLO saw a person); the frames were looked at after each run to see what was in
front, then deleted. A first start used the laptop's own camera (`camera_index` was 1, but today index 0 is the hat
camera: checked with DirectShow, 1920x1080 only on index 0); it was closed after 19 s and its frames (not looked
at) and log were deleted. `camera_index` is now 0.

#### Run 1: 16:11:48 to 16:13:48 (`results/uni_walk3_quick.txt`; 70 frames saved, 40 skipped: a person)

Route (from the frames): elevator lobby, a large open hall, the bottom of a wide staircase going up (stood there
about 25 s), up the stairs, at the top a flight going down, then a few steps seen close.

| time | in front (from the saved frames) | the hat said | right? |
|---|---|---|---|
| 16:11:48 | the first frame after the camera opened: all white (exposure not settled) | stairs going up | **wrong** |
| 16:11:55 | not saved: a person in view (close ahead, person) | person ahead | probably right (no frame to check) |
| 16:12:06 | elevator doors with the floor display above (16:12:04 to 16:12:07) | elevator | right |
| 16:12:21 | large open hall with pillars (16:12:19, 16:12:20) | corridor | right (halls are labelled corridor) |
| 16:12:27 | not saved (a person in view); from 16:12:30 the bottom of a wide staircase going up | stairs going up | right |
| 16:12:31 to 16:12:56 | still at the bottom of that staircase (up certain most of the time) | nothing (not repeated) | right |
| 16:13:19 | not saved: a person in view (close ahead, person 65 %) | person ahead | probably right (no frame to check) |
| 16:13:22 | motion-blurred ceiling and wall (the camera turning), no stairs | stairs going up | **wrong** |
| 16:13:30 | the top of a flight going down: the first frame that shows it | stairs going down | right, at once |
| 16:13:31 to 16:13:34 | the same flight | nothing (not repeated) | right |
| 16:13:38 to 16:13:45 | a few steps seen close (the direction is not clear from the frames) | nothing (up 54 to 72 %, not certain) | ? |

**Numbers**: 8 messages in 120 s = **4.0 per minute** (walk 2: 102 in 300 s = 20.4 per minute). 4 right (elevator,
corridor, stairs up, stairs down), 2 wrong (both "stairs going up" without stairs in view), 2 person messages that
cannot be checked (frames with a person are not saved, on purpose). No staircase was missed: the up staircase was
said as it came into view, "down" on the first frame that showed the flight. Place: "other" reached 99 % and was
never said; "bathroom" counted as certain for single moments at 16:12:29, 16:12:36 and 16:12:42 (its threshold
is low, 0.345) but never for 2 s, so it was never said. FPS 7.0 on average (4.8 to 10.1). This was a quick test:
no steps before the edge were counted.

**The two wrong messages** came on frames without any detail: the white start frame (sharpness = variance of the
Laplacian 0, mean brightness 252 of 255) and the blurred ceiling at 16:13:22 (sharpness 9). The frames with the
stairs in view (16:12:30 to 16:12:34, 16:13:30 to 16:13:34) had 43 to 354. Possible changes, not made yet:
ignore the first 2 s after the camera opens; skip the heads on frames that are too blurred (own Laplacian or
Sobel filter from src/scratch/, the threshold chosen on the saved frames of a planned walk, not on this one only).

#### Run 2: 16:21:07 to 16:23:07 (`results/uni_walk3_quick2.txt`; 42 frames saved, 43 skipped: a person)

**The laptop was too slow: 182 frames in 121 s = 1.5 FPS on average** (run 1: 7.0). It was on battery (24 %,
discharging, Balanced power plan), and a video render of another project (ffmpeg) had started at 16:17:36 and used
about 76 % of the CPU. About 3 to 4 FPS until 16:21:43, then about 1 FPS to the end (the FPS in the status lines
is smoothed, each frame counts 10 %, so it falls slowly: 3.0 at 16:21:43, 2.6, 2.2, ... 0.9 from 16:22:16).

Route (from the frames): a large hall (vending machine, printer, pillars, a staircase far off), a corridor with
glass doors, the hall again. No stairs near, no obstacle close.

| time | in front (from the saved frames) | the hat said | right? |
|---|---|---|---|
| 16:21:06 to 16:21:35 | the large hall and a corridor with glass doors | nothing | **missing "corridor"** |
| 16:21:36 to 16:22:04 | not saved: a person in view | nothing (place "other" up to 100 %) | right ("other" is never said) |
| 16:22:05 to 16:22:21 | the hall, people far away | nothing (place "other") | ok |
| 16:22:30 to 16:22:34 | the camera tilted up at the balconies | nothing | right |
| 16:22:37 to 16:23:00 | the hall again, the staircase far off | nothing (corridor 54 to 86 %, not certain) | ok |

**0 messages in 120 s.** "Corridor" was certain at the status lines of 16:21:11, 16:21:13, 16:21:28 and 16:21:30
(97 to 100 %), but never for 2 s without a break (77 % at 16:21:15, 59 % at 16:21:32; the log has only one line
per 2 s, so a weaker check in between cannot be seen), so it was not said.

**Finding: below about 1.7 frames per second the stairs model gives no answer.** The stairs head runs on every
frame, but the decision averages it over `stairs_window_s` (0.6 s) and needs at least `min_checks` (2) checks in
that window: when two frames are more than 0.6 s apart there is only 1 check and no stairs answer at all. In the
log: "stairs -" from 16:21:45 to the end (one exception at 16:22:47), when the app ran at about 1 FPS. A staircase
in front would have been missed, and that silence sounds the same as "nothing there". Checked afterwards with
decide.py on simulated frames (a clear "up" staircase): no stairs answer on any frame at 1.0, 1.5 and 1.6 FPS, an
answer on 98 % of the frames from 1.7 FPS. The place is not affected the same way: the place head runs about once
per second whenever the app is slow (in run 1 too), and in the same simulation a steady corridor was said even at
1 FPS. So the missing "corridor" above is the model not staying certain for 2 s, not the low frame rate.

**What to improve** (no changes for now): plug the laptop in and close heavy programs before a test; the app
could warn on the screen, and once by voice, when it is too slow for the stairs answer.

### Final version before the camera test (2026-11-17): speed, no silent failures, DINOv2

The team's decisions on `results/improvement_plan.md` (removed at the v1.0 cleanup, still in git:
`git show 029da42:results/improvement_plan.md`) were implemented one step at a time, each tested and
committed: step 1 YOLO11n as ONNX at 416 x 256 and onnxruntime spinning off (30a5dd6); step 2 no silent failures
(1d225fa); step 3 DINOv2 + an SVM per head, speak thresholds at precision 0.90 / down 0.85 (32353e6,
`results/accuracy.md`); step 4 optional GPU with DirectML (ddff9ab); step 6 the threaded app (a4e6919); step 5
YOLO on every 2nd frame (413dcbf). The stairs window stays 0.6 s; a shorter window and a blur check will be tested
on the team's walking videos first.

**How it was measured.** The test video (72 s, 24 test photos of 3 s each, 10 FPS) was turned into a 30 FPS
video (every frame 3 times) and played by the app in real time, like a 30 FPS camera (`python app.py --video ...`;
frames the models are too slow for are skipped, as with the camera). Voice at volume 0 (people around), the
whole video, 2 runs per setting, other programs open as usual (CPU load before each run 7 to 17 %). Charger runs
12:19 to 12:23, battery runs 12:26 to 12:30 (battery 100 % -> 94 %). "Answers" = stairs answers per second (the
model loop's frames; the place head runs on the same frames, YOLO on every 2nd).

| | CPU, charger | GPU (DirectML), charger | CPU, battery | GPU (DirectML), battery |
|---|---|---|---|---|
| camera FPS | 29.9 / 29.9 | 29.9 / 29.9 | 29.8 / 29.9 | 29.9 / 29.9 |
| screen FPS | 29.9 / 29.9 | 29.9 / 29.9 | 29.5 / 29.8 | 29.8 / 29.9 |
| stairs answers per s (whole run) | 13.3 / 13.2 | 29.9 / 29.9 (every frame) | 11.4 / 11.7 | 29.8 / 29.9 (every frame) |
| lowest 2 s status line | 10.9 / 11.7 | 29.4 / 29.5 | 8.9 / 11.0 | 29.4 / 29.0 |
| reaction to the down staircase at 63 s | 0.46 / 0.39 s | 0.32 / 0.32 s | 0.36 / 0.32 s | 0.30 / 0.31 s |
| before (2026-11-16, the app of then) | 10.3 FPS screen, 10.3 answers, 0.66 s | - | 6.6 FPS screen, 6.6 answers, 1.01 s | - |

- The screen now shows every camera frame (about 30 FPS) on the CPU and the GPU, also on battery.
- On the GPU the models answer on every camera frame: **the camera is the limit** (the hat camera gave 15.2 FPS in
  good light and 8.9 FPS in dim light on walk 2; the laptop camera gave 10 FPS in the room today). On the CPU the
  DINOv2 network (about 65 ms) is the slow part: 11 to 13 answers per second, far above the 3.3 the stairs rule
  needs ("hat slow" below that).
- All 8 runs said the same 17 messages at almost the same moments: corridor, elevator, corridor, **stairs going
  down** (18.3 s), classroom, person ahead, office, chair ahead, corridor, **stairs going up** (about 38.3 s),
  bathroom, elevator (57 s), office, corridor, **stairs going down** (63.3 s), person ahead, elevator (in one run
  "stairs going up" came first, at 36.4 s, and "corridor" after it). No wrong stairs message.
  The app of 2026-11-16 said "stairs going up" at the first down staircase.
- **The first down staircase (15 to 21 s) is said at 18.3 s**: its first photo (15 to 18 s) is not recognised as
  down, the second one is (at once, 0.3 s after it appears).
- **"stairs going up" came 2 s late in 7 of 8 runs**: "corridor" was said 0.2 to 0.35 s after the up staircase
  appeared (it had been certain for 2 s from the photo before), and every message except "stairs going down" waits
  `min_gap_s` (2 s) after the last one. Not changed (no rule changes were asked for); for later: let "stairs going
  up" skip the gap too, or not say a place while the stairs answer is rising.
- "elevator" at 57 s is said on a "no stairs" test photo: a close-up of a wooden wall panel with a metal rail;
  whether it is an elevator cannot be told from the photo.

**No silent failures, checked** (`tests/test_app.py`, every check PASS, and end to end with the app):

| what | how it was checked | result |
|---|---|---|
| wrong camera | app on camera 0 = the laptop camera (the hat camera was not plugged in) | "WRONG CAMERA? camera 0 gives at most 1280 x 720 ..." on the screen and in the log, "wrong camera" said |
| hat slow | test video, every frame made 0.4 s slower after 10 s | "hat slow" said 1 to 2 s later, "HAT SLOW" on the screen while it lasted |
| voice error | the speech engine failing once, twice, the thread dying (made-up errors) | logged; retried with a fresh engine; "VOICE FAILED" while it fails; a dead thread started again |
| "stairs going down" interrupts | a 4 s message, then "stairs going down" | the long message stopped, "down" started 0.89 s after it was asked for (at the next word) |
| start-up | every library, the voice, a missing model file, the Windows "blocked" error text | clear messages ("run python scripts/2_training/13_export_models.py", "start the app again") |
| GPU fails | a GPU number that does not exist | the models on the CPU, "GPU FAILED" shown |
| GPU = CPU | 60 test photos | the same answers, probabilities within 5e-7 |

Still to do: **the camera test with the hat camera** (camera FPS in good and dim light, the camera check with the
Thronmax, a planned walk).

### Camera check on battery (2026-11-20): the hat camera on the laptop, no walk

The Thronmax on the laptop, the charger unplugged, the camera standing still and facing a wall with some texture,
the room light on. Text only: no frame or video was saved.

**1. Camera speed** (`scripts/4_demo_and_tools/25_camera_fps.py --label bright`, opened exactly as the app opens it: DirectShow,
1280 x 720, MJPG; 10 s per setting; `results/camera_fps_bright.json`):

| setting (room light on) | camera FPS | gap between frames | brightness (0-255) | our light check |
|---|---|---|---|---|
| as set now: auto exposure | **30.0** | 32.2 ms | 141 | bright (V 0.59) |
| auto exposure off, fixed 1/32 s | 30.0 | 32.1 ms | 144 | bright (V 0.60) |
| auto exposure off, fixed 1/64 s | 30.0 | 32.2 ms | 97 | bright (V 0.41) |
| auto exposure on again (fresh open) | 30.0 | 32.1 ms | 146 | bright (V 0.61) |

- With the room light on, the camera gives the full **30 FPS** with every setting; auto exposure is as bright as a
  fixed 1/32 s. (Walk 2 at QU measured 15.2 FPS in good light and 8.9 in dim light; light makes the difference.)
- **The dim test (room light off) was skipped** today, so whether switching auto exposure / low-light compensation
  off helps in the dark is still open. With a fixed exposure the camera cannot lengthen it, so low-light
  compensation has nothing to act on: that is why "auto exposure off" stands for both.
- **The camera keeps a fixed exposure after it is closed.** The first run of the test left it on 1/64 s
  (brightness 96 instead of 137): OpenCV cannot read this camera's auto-exposure switch (it reports -1), so the
  test's "put back" check was fooled. Switching auto exposure on needs the value 0.75 (or 1; tested: 3 does not
  work). The script now does that and checks by the picture (as bright as before, within 20 %); the camera was put
  back on auto exposure and checked from a fresh open (30 FPS, brightness 142). The app itself never changes the
  exposure.

**2. The camera check accepts the Thronmax.** At first Windows did not see the Thronmax (only the laptop camera
was present): the app's check said `WRONG CAMERA? camera 0 gives at most 1280 x 720` and camera 1 did not open.
After plugging it in again: camera 0 = `the hat camera (1920 x 1080 possible)`, camera 1 (the laptop camera) =
`WRONG CAMERA?`. The app's start line also said `camera 0: the hat camera (1920 x 1080 possible)`.

**3. The app for 10 minutes on battery** (`python app.py --seconds 600 --log results/camera_check_battery.txt`,
voice on, settings as in config/app.yaml; battery, GPU and CPU every 30 s: `results/camera_check_battery_samples.txt`):

| | result |
|---|---|
| networks on | **the GPU** (DirectML device 1 = NVIDIA; `device: auto`) |
| camera FPS | **29.8** on average (status lines every 2 s: median 29.9; 1 of 296 lines below 25) |
| screen FPS | **28.5** on average (median 29.6; 32 of 296 lines below 25, lowest 11.8) |
| stairs answers per second | **28.6** on average (17 163 frames in 601 s; median 29.7, lowest 17.0): every camera frame |
| warnings | none (no HAT SLOW, VOICE FAILED, GPU FAILED or MODEL ERROR) |
| battery | **46 % at 12:09:02 -> 30 % at 12:19:04: 16 points in 10 minutes** |
| power | NVIDIA 16 to 20 W (32 to 43 % busy; 6 W idle before the start), CPU 19 to 61 % (other programs open: VS Code, Chrome, other sessions) |

- **How long the hat can run:** at 1.6 % per minute, about **1 hour** from a full battery with the GPU path and
  today's other programs (from 46 %: about 30 minutes; Windows estimated 16 to 30 minutes left during the run).
  On 2026-11-17 the GPU runs used about 1.2 % per minute. Not measured yet: the CPU path on battery for the same
  10 minutes (the GPU draws about 12 W more than idle), and the laptop with the other programs closed.
- **What it said.** You moved the camera by hand during the first 75 s (12:09:18 to 12:10:33): 10 messages (stairs
  going up / down, office, chair ahead twice, corridor, dining table ahead, ...); no frames were saved, so they
  cannot be checked. **Facing the wall it said "stairs going up" 3 times** (12:10:33, 12:16:47, 12:18:42): the
  textured wall is read as stairs going up at about 70 % (the top class; the threshold for "up" is 0 since
  2026-11-17) and flips between that and "none 68 %"; each time "up" comes back after more than 5 s it is said
  again. **These are false alarms.** Not changed (no rule changes were asked for); options for later: a minimum
  probability for "up" (for example 0.75: the wall stayed at 70 % or less), or close-up walls and textures as
  "none" photos in training.
