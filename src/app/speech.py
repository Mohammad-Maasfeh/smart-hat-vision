"""Speak text without freezing the video: one background thread owns the text-to-speech engine.
pyttsx3 uses SAPI on Windows and espeak on Linux, so the same code runs on the laptop and the Pi."""
import queue
import threading


def speak_once(text):
    """Speak one message and wait until it is finished (the live app uses start_speaker instead).
    A fresh engine per message; it is local so it is freed when we return:
    pyttsx3.init() hands back the OLD engine while it still exists, and on Windows that old engine
    stays silent from the second message on (measured: 3.6 s first message, 0.2 s and silent after)."""
    import pyttsx3                                  # imported here: the engine must live in the thread that uses it
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def _speech_worker(q):
    """Runs in the background thread: take a message from the queue and speak it."""
    while True:
        text = q.get()
        if text is None:                            # None = stop the thread
            break
        speak_once(text)


def start_speaker():
    """Start the speech thread and return a function say(text) that never waits.
    If the thread is still speaking, an older waiting message is replaced by the new one,
    so the user never hears a stale message ("chair ahead" after the chair is gone)."""
    q = queue.Queue(maxsize=1)
    threading.Thread(target=_speech_worker, args=(q,), daemon=True).start()

    def say(text):
        try:
            q.get_nowait()                          # drop the message that is still waiting
        except queue.Empty:
            pass
        q.put_nowait(text)

    return say
