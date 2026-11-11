"""Step 5: turns the results of the frames into at most ONE message to speak. Settings: config/app.yaml.
  - an answer counts only when it holds the MAJORITY of the checks in its time window (stairs 0.6 s, place 2 s,
    obstacles 0.6 s, light 1 s): on a faster computer there are more checks, so it reacts faster by itself
  - priority: stairs > obstacle ahead > obstacle left / right > "too dark" > place change
  - obstacles: ahead is always spoken; left / right only when close (box at least side_min_height of the
    frame height); one class at most once per obstacle_repeat_s, whatever its side
  - stairs: the same direction at most once per repeat_block_s; the OTHER direction (up after down) only when
    it has held for stairs_flip_hold_s and comes stairs_flip_gap_s after the last stairs message;
    "stairs ahead, careful" when the stairs head is not sure of the direction ("unsure"), or when stairs
    answers together hold the majority but no single one does
  - "too dark" at most once per too_dark_repeat_s
  - the place is spoken only when it changes; "other" is never spoken (it only resets the place)"""
import collections

ZONE_WORDS = {"ahead": "ahead", "left": "on the left", "right": "on the right"}


def new_state():
    """The memory of the decision: the recent checks of each kind (time, value), and what was said when."""
    return {"light": collections.deque(), "obstacle": collections.deque(), "stairs": collections.deque(),
            "place": collections.deque(), "last_said": {}, "place_said": None,
            "stairs_said": None, "stairs_said_t": -1e9, "stairs_now": None, "stairs_since": 0.0}


def stable(history, now, window, min_checks):
    """Forget the checks older than `window` seconds; return the value held by MORE than half of the rest
    (with at least min_checks checks), else None."""
    while history and history[0][0] < now - window:
        history.popleft()
    if len(history) < min_checks:
        return None
    value, count = collections.Counter(v for _, v in history).most_common(1)[0]
    return value if 2 * count > len(history) else None


def obstacle_of(objects, cfg):
    """The obstacle worth speaking in this frame as (name, zone), or None: the nearest (biggest) one ahead,
    else the nearest one on the left / right if it is close (tall box)."""
    for o in objects:
        if o["zone"] == "ahead":
            return o["name"], o["zone"]
    for o in objects:
        if o["height"] >= cfg["side_min_height"]:
            return o["name"], o["zone"]
    return None


def decide(state, result, now, cfg):
    """Add this frame's result (from pipeline.process) to the memory and pick the message to speak now.
    Returns (message or None, the stable values {light, obstacle, stairs, place} for the screen)."""
    # 1. remember this frame (the heads only when they ran on it)
    state["light"].append((now, result["light"][0]))
    state["obstacle"].append((now, obstacle_of(result["objects"], cfg)))
    for head in ("stairs", "place"):
        if result[head]:
            state[head].append((now, result[head][0]))
    windows = {"light": cfg["light_window_s"], "obstacle": cfg["obstacle_window_s"],
               "stairs": cfg["stairs_window_s"], "place": cfg["place_window_s"]}
    now_stable = {name: stable(state[name], now, w, cfg["min_checks"]) for name, w in windows.items()}
    stairs_checks = [v for _, v in state["stairs"]]  # (already only the last stairs_window_s)
    found = sum(v != "none" for v in stairs_checks)  # checks that saw stairs (up, down or unsure)
    if now_stable["stairs"] is None and len(stairs_checks) >= cfg["min_checks"] and 2 * found > len(stairs_checks):
        now_stable["stairs"] = "unsure"              # stairs for sure, but up / down / unsure mixed
    light, obstacle, stairs, place = (now_stable[name] for name in ("light", "obstacle", "stairs", "place"))
    if stairs != state["stairs_now"]:                # since when the stable stairs answer is what it is
        state["stairs_now"], state["stairs_since"] = stairs, now

    # 2. the candidate messages, most important first: (message, repeat key, seconds before it may come again)
    candidates = []
    if stairs in ("up", "down"):
        opposite = state["stairs_said"] not in (None, stairs)
        if not opposite or (now - state["stairs_since"] >= cfg["stairs_flip_hold_s"]
                            and now - state["stairs_said_t"] >= cfg["stairs_flip_gap_s"]):
            candidates.append((f"stairs going {stairs}", f"stairs going {stairs}", cfg["repeat_block_s"]))
    if stairs == "unsure" and now - state["stairs_said_t"] >= cfg["repeat_block_s"]:   # not right after "going ..."
        candidates.append(("stairs ahead, careful", "stairs ahead, careful", cfg["repeat_block_s"]))
    if obstacle and obstacle[1] == "ahead":
        candidates.append((f"{obstacle[0]} ahead", obstacle[0], cfg["obstacle_repeat_s"]))
    if obstacle and obstacle[1] != "ahead":
        candidates.append((f"{obstacle[0]} {ZONE_WORDS[obstacle[1]]}", obstacle[0], cfg["obstacle_repeat_s"]))
    if light == "dark":
        candidates.append(("too dark", "too dark", cfg["too_dark_repeat_s"]))
    if light != "dark" and place and place != state["place_said"]:
        if place == "other":
            state["place_said"] = "other"            # not worth saying, but a new place after it is
        else:
            candidates.append((place, place, cfg["repeat_block_s"]))

    # 3. the first candidate whose repeat key was not used in its last few seconds
    for message, key, block in candidates:
        if now - state["last_said"].get(key, -1e9) >= block:
            state["last_said"][key] = now
            if message.startswith("stairs going"):
                state["stairs_said"], state["stairs_said_t"] = stairs, now
            if message == "stairs ahead, careful":
                state["stairs_said_t"] = now           # a stairs message too (for the 4 s gap), no direction
            if message == place:
                state["place_said"] = place
            return message, now_stable
    return None, now_stable
