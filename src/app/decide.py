"""Turns the results of the frames into at most ONE message to speak. Settings: config/app.yaml.
The voice speaks only when it is almost certain (2026-11-15):
  - stairs / place: the probabilities of the head are AVERAGED over its time window (stairs 0.6 s, place 2 s).
    A class is certain when it is the top class and its average reaches its speak_min_prob (chosen by
    cross-validation: a spoken message is right on >= 90 % of the held-out photos, 85 % for stairs down; with
    DINOv2 all are 0 = the top class is said). Stairs "none" and place "other" are never said.
  - stairs: "stairs going up" / "stairs going down" is said ONCE when it becomes certain, then nothing while it
    stays; the same message again only when it was gone for more than stairs_again_after_s (5 s).
    "up" right after "down" on the same staircase only when "up" has held stairs_flip_hold_s and comes
    stairs_flip_gap_s after the "down" message; "down" is never held back (safety first)
  - place: said when it is a new place (not the last place said) and has been certain for place_hold_s (2 s)
  - obstacles: only ahead AND close (bottom of the box in the lowest part of the frame), with the YOLO
    confidence averaged over obstacle_window_s >= obstacle_min_conf; one type at most once per obstacle_repeat_s
  - "too dark" at most once per too_dark_repeat_s
  - at most one message every min_gap_s, the most important first: stairs > obstacle ahead > "too dark" > place
    (a message that has to wait is still said a moment later if it is still true); "stairs going down" skips
    the gap and is said at once (safety first, 2026-11-16)"""
import collections
import numpy as np

from src.dataset import HEAD_CLASSES, STAIRS_ONLY


def new_state():
    """The memory of the decision: the recent checks of each kind (time, value), and what was said when."""
    return {"light": collections.deque(), "obstacle": collections.deque(), "stairs": collections.deque(),
            "place": collections.deque(),
            "last_t": -1e9,                          # when anything was said (min_gap_s)
            "obstacle_t": {},                        # obstacle type -> when it was said
            "dark_t": -1e9,                          # when "too dark" was said
            "stairs_said": None, "stairs_said_t": -1e9,   # the last stairs direction said, and when
            "stairs_seen_t": -1e9,                   # last time that direction was certain (= same staircase)
            "stairs_now": None, "stairs_since": 0.0,  # the certain stairs answer now, and since when
            "place_said": None, "place_now": None, "place_since": 0.0,
            "stairs_times": collections.deque(),     # when the stairs head answered (hat_speed)
            "first_t": None,                         # the first frame (hat_speed waits until speed_window_s is full)
            "slow_said_t": -1e9, "was_slow": False,  # when "hat slow" was said; whether the hat was slow
            "slow_said": False}                      # "hat slow" said during this slow spell


def recent(history, now, window):
    """Forget the checks older than `window` seconds; return the values of the others."""
    # the checks are in the order of time, so the old ones are always at the left end
    while history and history[0][0] < now - window:
        history.popleft()
    return [v for _, v in history]


def average(history, now, window, min_checks):
    """The probabilities averaged over the checks of the last `window` seconds (None: fewer than min_checks)."""
    values = recent(history, now, window)
    # why the average: one blurred frame alone can never make the hat speak, the whole window has to agree
    return np.mean(values, axis=0) if len(values) >= min_checks else None


def certain(mean, classes, limits):
    """The top class of the averaged probabilities when it reaches its speak_min_prob, else None. A class without
    a limit (stairs "none", place "other") is never certain."""
    if mean is None:
        return None
    # only the top class can be spoken, and only when it reaches its limit (speak_min_prob in config/app.yaml)
    c = classes[int(mean.argmax())]
    return c if limits.get(c) is not None and mean.max() >= limits[c] else None


def close_ahead(objects, cfg):
    """{obstacle type: highest YOLO confidence} of the objects of one frame that are ahead and close."""
    found = {}
    for o in objects:
        # why ahead AND close: the hat's ultrasonic sensors feel things at the side;
        # the voice names what is in the way
        if o["zone"] == "ahead" and o["bottom"] >= cfg["obstacle_close_bottom"]:
            found[o["name"]] = max(found.get(o["name"], 0.0), o["conf"])
    return found


def decide(state, result, now, cfg):
    """Add this frame's result (from pipeline.process) to the memory and pick the message to speak now.
    Returns (message or None, view); view = what the screen shows: the averaged probabilities of the heads,
    the certain answers, the close obstacle ahead with its averaged confidence, and the light."""
    limits = cfg["speak_min_prob"]
    # 1. remember this frame (the heads only when they ran on it)
    state["light"].append((now, result["light"][0]))
    if result["objects"] is not None:                # None = YOLO did not run on this frame (yolo_every)
        state["obstacle"].append((now, close_ahead(result["objects"], cfg)))
    for head in ("stairs", "place"):
        if result[head] is not None:
            state[head].append((now, result[head]))

    # 2. what is certain now
    stairs_mean = average(state["stairs"], now, cfg["stairs_window_s"], cfg["min_checks"])
    place_mean = average(state["place"], now, cfg["place_window_s"], cfg["min_checks"])
    two = stairs_mean is not None and len(stairs_mean) == 2   # app1 (the classic detector): only stairs / none
    stairs = certain(stairs_mean, STAIRS_ONLY if two else HEAD_CLASSES["stairs"], limits)
    place = certain(place_mean, HEAD_CLASSES["place"], limits)
    lights = recent(state["light"], now, cfg["light_window_s"])
    light, count = collections.Counter(lights).most_common(1)[0]
    light = light if 2 * count > len(lights) and len(lights) >= cfg["min_checks"] else None
    frames = recent(state["obstacle"], now, cfg["obstacle_window_s"])
    obstacle = None                                  # (type, confidence averaged over the window; 0 when not seen)
    if len(frames) >= cfg["min_checks"]:
        # an object that is missing in a frame counts as 0, so an object seen only once gets a low average
        means = {name: sum(f.get(name, 0.0) for f in frames) / len(frames) for f in frames for name in f}
        if means:
            name = max(means, key=means.get)
            obstacle = (name, means[name])
    obstacle_sure = obstacle[0] if obstacle and obstacle[1] >= cfg["obstacle_min_conf"] else None
    if stairs != state["stairs_now"]:                # since when the certain answers are what they are
        state["stairs_now"], state["stairs_since"] = stairs, now
    if place != state["place_now"]:
        state["place_now"], state["place_since"] = place, now
    view = {"stairs": stairs_mean, "stairs_certain": stairs, "place": place_mean, "place_certain": place,
            "obstacle": obstacle, "obstacle_certain": obstacle_sure, "light": light}

    # 3. the candidate messages, most important first
    candidates = []
    # the order of the next ifs is the order of danger: stairs, obstacle, too dark, place
    same_staircase = now - state["stairs_seen_t"] <= cfg["stairs_again_after_s"]
    if stairs is not None and stairs == state["stairs_said"] and same_staircase:
        state["stairs_seen_t"] = now                 # the stairs already announced: stay quiet
    elif stairs is not None:
        # why "up" after "down" must wait: on one staircase the answer can flicker; "down" itself is never held back
        up_after_down = stairs == "up" and state["stairs_said"] == "down" and same_staircase
        if not up_after_down or (now - state["stairs_since"] >= cfg["stairs_flip_hold_s"]
                                 and now - state["stairs_said_t"] >= cfg["stairs_flip_gap_s"]):
            candidates.append(("stairs" if two else f"stairs going {stairs}", "stairs"))   # app1: no direction
    if obstacle_sure and now - state["obstacle_t"].get(obstacle_sure, -1e9) >= cfg["obstacle_repeat_s"]:
        candidates.append((f"{obstacle_sure} ahead", "obstacle"))
    # why at most once a minute: the wearer cannot change the light, and repeating it would cover other messages
    if light == "dark" and now - state["dark_t"] >= cfg["too_dark_repeat_s"]:
        candidates.append(("too dark", "dark"))
    # why only a NEW place that held for 2 s: naming the same room again and again would only be noise
    if place is not None and place != state["place_said"] and now - state["place_since"] >= cfg["place_hold_s"]:
        candidates.append((place, "place"))

    # 4. at most one message every min_gap_s: the most important candidate ("stairs going down" never waits)
    if not candidates or (now - state["last_t"] < cfg["min_gap_s"] and candidates[0][0] != "stairs going down"):
        return None, view
    message, kind = candidates[0]
    state["last_t"] = now
    if kind == "stairs":
        state["stairs_said"], state["stairs_said_t"], state["stairs_seen_t"] = stairs, now, now
    elif kind == "obstacle":
        state["obstacle_t"][obstacle_sure] = now
    elif kind == "dark":
        state["dark_t"] = now
    else:
        state["place_said"] = place
    return message, view


def hat_speed(state, stairs_ran, now, cfg):
    """No silent failures (2026-11-17): is the hat fast enough for the stairs answer? Call it once per frame
    (stairs_ran = the stairs head answered on this frame). The stairs answer needs min_checks answers inside
    stairs_window_s (2 in 0.6 s). Below min_checks / stairs_window_s answers per second (3.3) the window does not
    always hold 2 of them, so the stairs answer comes and goes; below about 1.7 per second it never comes (walk 3,
    2026-11-16: no message in 2 minutes). Returns (answers per second over the last speed_window_s, slow,
    "hat slow" when it should be said now: once per slow spell, at most once per hat_slow_repeat_s; a spell that
    starts sooner is said when that time is over, if it still lasts)."""
    times, window = state["stairs_times"], cfg["speed_window_s"]
    state["first_t"] = state["first_t"] or now
    if stairs_ran:
        times.append(now)
    while times and times[0] < now - window:
        times.popleft()
    rate = len(times) / window
    # why wait until the window is full: right after the start every hat would look slow
    slow = now - state["first_t"] >= window and rate < cfg["min_checks"] / cfg["stairs_window_s"]
    if slow and not state["was_slow"]:
        state["slow_said"] = False                   # a new slow spell starts
    message = None
    if slow and not state["slow_said"] and now - state["slow_said_t"] >= cfg["hat_slow_repeat_s"]:
        message, state["slow_said"], state["slow_said_t"] = "hat slow", True, now
    state["was_slow"] = slow
    return rate, slow, message
