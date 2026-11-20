# What the Smart Hat camera detects

The hat has two parts. The **ring of 8 distance sensors** (vibration) tells the wearer *where* something is
close. The **camera on the forehead** tells the wearer *what* is in front of them, by a short spoken message.
This page is about the camera. All the words below are exactly what the hat says.

**The hat speaks only when it is almost certain** (since 2026-11-15, after the first walk test at QU, where it
talked far too much). Each model gives a probability; the hat averages it over a short moment and speaks only
when it reaches a limit chosen so that a spoken message was right at least 90 times out of 100 (stairs going
down: 85, because missing it is the dangerous mistake) on photos the model had not been trained on. Since
2026-11-17 the stairs and room models are much better (a new image network, DINOv2), so their best answer already
reaches those limits: the hat says the most likely answer, averaged over a short moment. It says a thing once
when it appears, not again while it stays. The vibration ring works as before.

## 1. Obstacles (ready-made detector: YOLO11n)

YOLO11n is a ready-made, widely used object detector (Ultralytics, trained on the public COCO photo set of 80
kinds of objects). We did not train it. We keep 15 of its 80 kinds, the ones a person walking can bump into or
needs to know about:

| what it sees | what the hat says |
|---|---|
| person, dog | "person ahead", "dog ahead" |
| chair, couch, bench, dining table (any table), potted plant | "chair ahead", "couch ahead", "bench ahead", "dining table ahead", "potted plant ahead" |
| bicycle, motorcycle, car, bus, truck | "bicycle ahead", "car ahead", ... |
| traffic light, stop sign, fire hydrant | "traffic light ahead", "stop sign ahead", "fire hydrant ahead" |

- Only objects **straight ahead** (within about 10 degrees) **and close**: the bottom of the object (where it
  stands on the floor) is in the lowest tenth of the picture. With the camera at head height tilted a little
  down, that is about 2.5 m or nearer. Things further away or to the side are not said: the vibration ring
  covers the sides.
- Only when the detector is at least **60 % sure**, on average over the last 0.6 s.
- The same kind of object at most **once every 10 seconds** ("chair ahead" once, not at every step).
- **Stairs come first**: an obstacle message waits while a stairs message is due (section 6).
- The laptop screen shows every object of these 15 kinds that the detector finds (grey box = too unsure for the
  voice, red box = straight ahead and close). The detector looks at about 15 pictures per second (every 2nd camera
  picture, a small 416 x 256 copy).
- For a demo, the switch **"show ignored objects"** (off at the start) also draws the other 65 kinds the detector
  finds, as thin grey boxes marked "(not said)": the detector sees more than the hat says. They are never spoken.

**The 65 kinds we ignore, and why:**

- things that are not met on foot inside a building: airplane, train, boat, parking meter;
- animals other than dogs: bird, cat, horse, sheep, cow, elephant, bear, zebra, giraffe;
- small things that are carried or lie on tables (too small to walk into, and they would make the hat talk all
  the time): backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball
  bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl,
  banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, laptop, mouse, remote,
  keyboard, cell phone, book, clock, vase, scissors, teddy bear, hair drier, toothbrush;
- fixed room furniture that tells more about the room than about the way ahead: bed, toilet, tv, microwave,
  oven, toaster, sink, refrigerator (the room itself is announced, see section 3).

## 2. Stairs (trained by us)

A model we trained on about 1 250 stair and non-stair photos, including our own hat-camera photos taken at
Qatar University: a ready-made image network (DINOv2 by Meta) turns each camera picture into 384 numbers, and our
own small classifier (an SVM) learnt from those numbers which pictures show stairs going up, going down or no
stairs. It looks at every camera picture and gives the probability of three answers:

| answer | what the hat says |
|---|---|
| up: stairs going up in front | "stairs going up" |
| down: stairs going down in front | "stairs going down" |
| none: no stairs in front | (nothing) |

- The hat says the most likely answer, averaged over the last 0.6 s (no extra limit: on training photos held
  out in turn, never on the test photos, a spoken "up" was right 97 times in 100 and a spoken "down" 92 times in
  100, above the limits of 90 and 85).
- **On those held-out photos**: 9 of 10 pictures of stairs going down and 96 of 100 of stairs going up were
  announced; on our own hat-camera pictures all of them (32 down, 37 up), with no wrong stairs message. On the
  test photos of QU staircases the model had never seen: 21 of 23 down pictures said "stairs going down" (the
  other 2 silent, none said "up"; the old model said "up" for 12 of them), and 1 of 22 up pictures was said
  "stairs going down".
- Said **once** when the stairs appear; said again only when the stairs were gone for more than 5 seconds and
  come back (a new staircase).
- "stairs going down" is never held back. Only "stairs going up" right after "stairs going down" (the same
  staircase, for example at the bottom of it) waits until "up" has held for 1.5 s and 4 s have passed.
- Stairs come first: before any obstacle or room.
- The stairs check also runs in dim light (stairwells are often dark).

## 3. Where am I (trained by us)

A second small classifier we trained (on the same 384 numbers of DINOv2, from public photo collections of rooms
and our own hat-camera photos) names the kind of place. It says the place only when the wearer **enters a new
one** and it has been the most likely answer for at least 2 seconds (on average over the last 2 seconds; in
practice about 4 seconds after entering):

| place | what the hat says | announced on held-out photos (a spoken one right) |
|---|---|---|
| corridor | "corridor" | 96 % (95 %) |
| elevator (the doors, the inside, the lobby) | "elevator" | 92 % (96 %) |
| classroom (also lecture rooms) | "classroom" | 96 % (96 %) |
| office | "office" | 92 % (92 %) |
| bathroom | "bathroom" | 99 % (99.6 %) |
| any other place (library, lobby, gym, ...) | (nothing: "other" is never said) | |

Known weak spots (we have hat-camera photos of only one elevator and one restroom at QU, none of offices): on
those QU photos the restroom was called "corridor" or "elevator" 5 times in 16 and the elevator "corridor" twice,
and in the training check 6 of 24 QU classroom photos were called "office". More QU videos of elevators and
restrooms will fix this.

## 4. Light check (our own code)

The camera measures how bright the picture is. When it is too dark to see well, the hat says **"too dark"**
(at most once a minute). In the dark it does not guess the room, but it keeps checking for stairs and
obstacles.

## 5. Other messages

- **"camera lost"**: the camera stopped sending pictures (for example a loose cable); said once, and the hat
  keeps trying to reconnect by itself.
- **"hat ready"**: said at the start when everything loaded (the models, the voice, the hat camera).
- **"hat not ready"**: something failed at the start (a model file, a library blocked by Windows, no camera);
  the laptop shows what failed, and the hat does not start. Usually starting it again helps.
- **"wrong camera"**: at the start, the camera is probably the laptop's own camera, not the hat camera (the hat
  camera gives bigger pictures). The laptop screen says how to fix it.
- **"hat slow"**: the laptop is too slow for the stairs check (fewer than about 3 stairs answers per second, for
  example when another heavy program runs or the battery saves power), so stairs may be missed. Said once when it
  starts (at most once a minute); the screen shows "HAT SLOW" as long as it lasts.
- When the voice itself fails, the laptop beeps once and shows "VOICE FAILED"; the hat keeps trying to speak.

## 6. Order and amount of messages

At most **one message every 2 seconds**, the most important first: stairs, obstacle ahead, "too dark", a new
room. A message that has to wait is said a moment later if it is still true. Only "stairs going down" never
waits: it is said at once, even right after another message, and it cuts off a message that is being spoken
(at its next word; safety first). The screen of the laptop always
shows everything the models think, with their probabilities, also when the hat is quiet.

## 7. Which model does what

| part | what it is | made by |
|---|---|---|
| obstacles | YOLO11n (80 kinds of objects, 15 kept) | ready-made (Ultralytics, public COCO photos) |
| stairs: up / down / none | DINOv2 network (ready-made, Meta) + our classifier (SVM) for stairs | the classifier trained by us |
| place: 6 kinds of rooms | the same DINOv2 numbers + our classifier (SVM) for rooms | the classifier trained by us |
| light check, left / ahead / right | simple image calculations | written by us |

Everything runs on the laptop the camera is connected to; no picture is sent anywhere or stored.
