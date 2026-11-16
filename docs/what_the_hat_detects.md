# What the Smart Hat camera detects

The hat has two parts. The **ring of 8 distance sensors** (vibration) tells the wearer *where* something is
close. The **camera on the forehead** tells the wearer *what* is in front of them, by a short spoken message.
This page is about the camera. All the words below are exactly what the hat says.

**The hat speaks only when it is almost certain** (since 2026-11-15, after the first walk test at QU, where it
talked far too much). Each model gives a probability; the hat averages it over a short moment and speaks only
when it reaches a limit chosen so that a spoken message was right at least 95 times out of 100 on photos the
model had not been trained on. It says a thing once when it appears, not again while it stays. The price: some
real stairs and rooms are not announced (numbers below); the vibration ring works as before.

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
Qatar University. It looks at every camera picture and gives the probability of three answers:

| answer | what the hat says |
|---|---|
| up: stairs going up in front | "stairs going up" |
| down: stairs going down in front | "stairs going down" |
| none: no stairs in front | (nothing) |

- The hat speaks only when the answer, averaged over the last 0.6 s, is at least **76 % sure for "up"** and
  **96 % sure for "down"**. These limits were chosen on training photos held out in turn (never on the
  test photos) so that a spoken stairs message was right at least 95 times in 100.
- **What this costs**: on those held-out photos, about 4 of 10 pictures of stairs going down and 2 of 10 of
  stairs going up were not announced (on our own hat-camera pictures about half), and about 1 spoken stairs
  message in 20 was wrong.
- Said **once** when the stairs appear; said again only when the stairs were gone for more than 5 seconds and
  come back (a new staircase).
- "stairs going down" is never held back. Only "stairs going up" right after "stairs going down" (the same
  staircase, for example at the bottom of it) waits until "up" has held for 1.5 s and 4 s have passed.
- Stairs come first: before any obstacle or room.
- The stairs check also runs in dim light (stairwells are often dark).

## 3. Where am I (trained by us)

A second model we trained (on public photo collections of rooms and our own hat-camera photos) names the kind
of place. It says the place only when the wearer **enters a new one** and the model has been sure of it for at
least 2 seconds (on average over the last 2 seconds; in practice about 4 seconds after entering):

| place | what the hat says | sure at least |
|---|---|---|
| corridor | "corridor" | 89 % |
| elevator (the doors, the inside, the lobby) | "elevator" | 89 % |
| classroom (also lecture rooms) | "classroom" | 81 % |
| office | "office" | 97 % |
| bathroom | "bathroom" | 35 % (when the model's top answer is bathroom, it is almost never wrong) |
| any other place (library, lobby, gym, ...) | (nothing: "other" is never said) | |

The price: on photos the model had not been trained on, 83 % of the corridors, 69 % of the elevators, 74 % of
the classrooms, only 36 % of the offices and 91 % of the bathrooms were announced; the others stay silent.

## 4. Light check (our own code)

The camera measures how bright the picture is. When it is too dark to see well, the hat says **"too dark"**
(at most once a minute). In the dark it does not guess the room, but it keeps checking for stairs and
obstacles.

## 5. Other messages

- **"camera lost"**: the camera stopped sending pictures (for example a loose cable); said once, and the hat
  keeps trying to reconnect by itself.

## 6. Order and amount of messages

At most **one message every 2 seconds**, the most important first: stairs, obstacle ahead, "too dark", a new
room. A message that has to wait is said a moment later if it is still true. Only "stairs going down" never
waits: it is said at once, even right after another message (safety first). The screen of the laptop always
shows everything the models think, with their probabilities, also when the hat is quiet.

## 7. Which model does what

| part | what it is | made by |
|---|---|---|
| obstacles | YOLO11n (80 kinds of objects, 15 kept) | ready-made (Ultralytics, public COCO photos) |
| stairs: up / down / none | ResNet-18 network, retrained for stairs | trained by us |
| place: 6 kinds of rooms | ResNet-18 network, retrained for rooms | trained by us |
| light check, left / ahead / right | simple image calculations | written by us |

Everything runs on the laptop the camera is connected to; no picture is sent anywhere or stored.
