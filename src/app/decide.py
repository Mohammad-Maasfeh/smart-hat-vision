"""Step 5: turns the results of the frames into at most ONE message to speak. Settings: config/app.yaml.
  - a result counts only when it is stable: the same in stable_k of the last stable_n checks
  - priority: "too dark" (once) > stairs > obstacle ahead > obstacle left / right > place change
  - the same message is never repeated within repeat_block_s seconds
  - the place is spoken only when it changes; "other" is never spoken (it only resets the place)"""
import collections

ZONE_WORDS = {"ahead": "ahead", "left": "on the left", "right": "on the right"}


def new_state(cfg):
    """The memory of the decision: the last stable_n checks of each kind, and what was said when."""
    n = cfg["stable_n"]
    return {"light": collections.deque(maxlen=n), "obstacle": collections.deque(maxlen=n),
            "stairs": collections.deque(maxlen=n), "place": collections.deque(maxlen=n),
            "last_said": {}, "dark_said": False, "place_said": None}


def stable(history, k):
    """The value that is in the history at least k times, else None."""
    if not history:
        return None
    value, count = collections.Counter(history).most_common(1)[0]
    return value if count >= k else None


def decide(state, result, now, cfg):
    """Add this frame's result (from pipeline.process) to the memory and pick the message to speak now.
    Returns (message or None, the stable values {light, obstacle, stairs, place} for the screen)."""
    k = cfg["stable_k"]

    # 1. remember this frame (the heads only when they ran on it)
    state["light"].append(result["light"][0])
    nearest = result["objects"][0] if result["objects"] else None
    state["obstacle"].append((nearest["name"], nearest["zone"]) if nearest else None)
    for head in ("stairs", "place"):
        if result[head]:
            state[head].append(result[head][0])
    now_stable = {name: stable(state[name], k) for name in ("light", "obstacle", "stairs", "place")}
    light, obstacle, stairs, place = (now_stable[name] for name in ("light", "obstacle", "stairs", "place"))

    # 2. the candidate messages, most important first
    candidates = []
    if light == "dark":
        if not state["dark_said"]:
            candidates.append("too dark")
    elif light is not None:
        state["dark_said"] = False                   # light again: "too dark" may be said next time
    if light != "dark" and stairs in ("up", "down"):  # in the dark the heads do not run
        candidates.append(f"stairs going {stairs}")
    if obstacle and obstacle[1] == "ahead":
        candidates.append(f"{obstacle[0]} ahead")
    if obstacle and obstacle[1] != "ahead":
        candidates.append(f"{obstacle[0]} {ZONE_WORDS[obstacle[1]]}")
    if light != "dark" and place and place != state["place_said"]:
        if place == "other":
            state["place_said"] = "other"            # not worth saying, but a new place after it is
        else:
            candidates.append(place)

    # 3. the first candidate that was not said in the last repeat_block_s seconds
    for message in candidates:
        if now - state["last_said"].get(message, -1e9) >= cfg["repeat_block_s"]:
            state["last_said"][message] = now
            if message == "too dark":
                state["dark_said"] = True
            if message == place:
                state["place_said"] = place
            return message, now_stable
    return None, now_stable
