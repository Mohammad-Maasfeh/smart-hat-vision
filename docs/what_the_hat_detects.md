# What the Smart Hat camera detects

The hat has two parts. The **ring of 8 distance sensors** (vibration) tells the wearer *where* something is
close. The **camera on the forehead** tells the wearer *what* is in front of them, by a short spoken message.
This page is about the camera. All the words below are exactly what the hat says.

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

- **Ahead** (within about 10 degrees of straight ahead) is always said.
- **"on the left" / "on the right"** is said only when the object is close (it fills at least half of the
  picture's height; for a standing person that is about 3.5 m or nearer). Things further to the side are not
  in the way yet, and the distance sensors cover the sides close by.
- The same kind of object is said at most once every 5 seconds, whichever side it is on, so a person walking
  past is announced once and not at every step.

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
Qatar University. It looks at every camera picture and answers one of three things:

| answer | what the hat says |
|---|---|
| up: stairs going up in front | "stairs going up" |
| down: stairs going down in front | "stairs going down" |
| stairs, but the direction is not clear | "stairs ahead, careful" |
| none: no stairs in front | (nothing) |

- Stairs have the highest priority: they are said before any obstacle or room.
- **Safety first for stairs going down** (no warning at the top of a staircase is the most dangerous mistake):
  the hat treats a picture as stairs even when "down" is only somewhat likely, not only when it is the most
  likely answer. It says the direction only when it is sure of it; otherwise "stairs ahead, careful". Both
  limits were chosen on training photos only, never on the test photos.
- An answer must hold for a short moment (more than half of the pictures in the last 0.6 s) before it is said,
  so one wrong picture does not trigger a message.
- At the top or bottom of a staircase the direction can seem to change; the hat only switches from "up" to
  "down" (or back) when the new direction has held for 1.5 s and at least 4 s have passed since the last
  stairs message.
- The stairs check also runs in dim light (stairwells are often dark).

## 3. Where am I (trained by us)

A second model we trained (on public photo collections of rooms and our own hat-camera photos) names the kind
of place. It says the place only when it changes:

| place | what the hat says |
|---|---|
| corridor | "corridor" |
| elevator (the doors, the inside, the lobby) | "elevator" |
| classroom (also lecture rooms) | "classroom" |
| office | "office" |
| bathroom | "bathroom" |
| any other place (library, lobby, gym, ...) | (nothing: "other" is not useful to say) |

The answer must hold for most of the last 2 seconds before it is said.

## 4. Light check (our own code)

The camera measures how bright the picture is. When it is too dark to see well, the hat says **"too dark"**
(at most once every 30 seconds). In the dark it does not guess the room, but it keeps checking for stairs and
obstacles.

## 5. Other messages

- **"camera lost"**: the camera stopped sending pictures (for example a loose cable); said once, and the hat
  keeps trying to reconnect by itself.

## 6. Order and amount of messages

At most one message at a time, in this order of importance: stairs, obstacle ahead, close obstacle on the side,
"too dark", a new room. A newer message replaces one that is still waiting, so the wearer never hears old news.
The same message is not repeated within 3 seconds (5 seconds for the same kind of obstacle).

## 7. Which model does what

| part | what it is | made by |
|---|---|---|
| obstacles | YOLO11n (80 kinds of objects, 15 kept) | ready-made (Ultralytics, public COCO photos) |
| stairs: up / down / none | ResNet-18 network, retrained for stairs | trained by us |
| place: 6 kinds of rooms | ResNet-18 network, retrained for rooms | trained by us |
| light check, left / ahead / right | simple image calculations | written by us |

Everything runs on the laptop the camera is connected to; no picture is sent anywhere or stored.
