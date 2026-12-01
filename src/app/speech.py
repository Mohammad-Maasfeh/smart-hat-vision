"""Speak text without freezing the video: one background thread owns the text-to-speech engine.
pyttsx3 uses SAPI on Windows and espeak on Linux, so the same code runs on the laptop and the Pi.
No silent failures (2026-11-17): an error while speaking is logged and the message is tried once more with a fresh
engine; if the thread itself dies, the next message starts a new one. An urgent message ("stairs going down")
stops the message being spoken at its next word."""
import queue
import threading


def speak_once(text, stop_now=None):
    """Speak one message and wait until it is finished (the live app uses start_speaker instead).
    A fresh engine per message; it is local so it is freed when we return:
    pyttsx3.init() hands back the OLD engine while it still exists, and on Windows that old engine
    stays silent from the second message on (measured: 3.6 s first message, 0.2 s and silent after).
    stop_now: a threading.Event; when it is set while we speak, the message stops at its next word
    (measured 2026-11-17: 0.2 to 0.4 s after that word starts)."""
    import pyttsx3                                  # imported here: the engine must live in the thread that uses it
    engine = pyttsx3.init()
    token = None
    if stop_now is not None:
        def on_word(name, location, length):        # pyttsx3 calls this at the start of every word
            # why at a word: pyttsx3 calls us at the start of every word, so this is the first moment we can stop it
            if stop_now.is_set():
                engine.stop()
        token = engine.connect("started-word", on_word)
    try:
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    finally:
        if token is not None:                       # on_word refers to the engine: disconnect it, so the engine
            engine.disconnect(token)                # is freed and the next message gets a fresh one


def _speech_worker(q, stop_now, voice, log):
    """Runs in the background thread: take a message from the queue and speak it. An error does not end the
    thread: it is logged, and the message is tried once more with a fresh engine."""
    while True:
        text, urgent = q.get()
        if text is None:                            # None = stop the thread
            break
        if urgent:
            stop_now.clear()                        # the "stop" was for the message before this urgent one
        # why try twice: the error is often a short one (Windows blocked a file), and a fresh engine then works
        for attempt in (1, 2):
            try:
                speak_once(text, stop_now)
                voice["error"] = None
                break
            except Exception as e:                  # e.g. Windows blocked a voice file, or no audio device
                voice["error"] = f"{type(e).__name__}: {e}"
                log(f"VOICE ERROR (try {attempt} of 2) saying '{text}': {voice['error']}")


def start_speaker(log=print):
    """Start the speech thread. Returns (say, voice):
    say(text, urgent=False) never waits. If the thread is still speaking, an older waiting message is replaced by
    the new one, so the user never hears a stale message ("chair ahead" after the chair is gone); a waiting urgent
    message is never replaced. urgent=True also stops the message being spoken (at its next word).
    voice = {"error": None or the last error text}: the app shows "VOICE FAILED" while there is an error.
    log(text) writes the voice errors (the app's log file)."""
    # why room for only ONE message: an old message would be wrong by the time it is spoken
    q = queue.Queue(maxsize=1)
    stop_now = threading.Event()
    voice = {"error": None, "thread": None}
    lock = threading.Lock()                         # say() is called from more than one thread

    def start_thread():
        voice["thread"] = threading.Thread(target=_speech_worker, args=(q, stop_now, voice, log), daemon=True)
        voice["thread"].start()

    def say(text, urgent=False):
        """Hand a message to the speech thread and return at once (the rules are in start_speaker's docstring)."""
        with lock:
            if not voice["thread"].is_alive():      # the thread died (should not happen): start a new one
                log("VOICE ERROR: the speech thread had stopped, started again")
                start_thread()
            try:
                waiting = q.get_nowait()            # the message still waiting to be spoken
                if waiting[1] and not urgent:       # an urgent one stays, the new one is dropped
                    q.put_nowait(waiting)
                    return
            except queue.Empty:
                pass
            if urgent:
                stop_now.set()
            q.put_nowait((text, urgent))

    start_thread()
    return say, voice
