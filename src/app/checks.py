"""Start-up checks of the live app (2026-11-17), so that nothing fails without a word:
  - every library loads (Windows Smart App Control has blocked a file twice: torchvision on 2026-11-11 and
    pywin32's pythoncom312.dll, which the voice needs, on 2026-11-15; a new start usually works)
  - the voice engine starts
  - the camera is the hat camera and not the laptop's own camera (by its largest picture size)
The models are checked where they are loaded (src/app/pipeline.py, one test run each).
Only the standard library is imported at the top: the other libraries are what we check."""
import importlib
import sys

# why really import each one: Windows can block a single file of a package that is installed correctly
LIBRARIES = {"numpy": "NumPy", "cv2": "OpenCV", "onnxruntime": "ONNX Runtime", "sklearn.svm": "scikit-learn",
             "joblib": "joblib", "PIL.ImageTk": "Pillow (the window)", "yaml": "PyYAML"}


def why(error):
    """An error in one line, with what to do when Windows blocked a file."""
    text = f"{type(error).__name__}: {error}"
    if "4551" in text or "Application Control" in text:
        text += " -> Windows Smart App Control blocked a file: start the app again (it usually loads the next time)"
    return text


def check_libraries():
    """The libraries of the app that do not load: a list of problems (empty = all fine)."""
    problems = []
    for module, name in LIBRARIES.items():
        try:
            importlib.import_module(module)
        except Exception as e:
            problems.append(f"{name} does not load: {why(e)}")
    return problems


def check_voice():
    """None when the voice engine starts (on Windows this loads SAPI and pywin32's DLLs), else the problem.
    The engine is freed again at once: the speech thread makes its own (src/app/speech.py)."""
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.stop()
        # why free it now: pyttsx3 would give this old engine to the speech thread, and there it would stay silent
        del engine
        return None
    except Exception as e:
        return f"the voice does not start: {why(e)}"


def check_camera(index, cfg):
    """Is camera `index` the hat camera? Asked for hat_camera_size (1920 x 1080), the hat camera (Thronmax) gives it,
    the laptop's own camera at most 1280 x 720 (checked 2026-11-16). Windows does not tell OpenCV the camera's name,
    so the size is the check that works on Windows and Linux. Returns (problem, warning, text for the screen):
    problem = the camera gives no picture (the app cannot run), warning = it is probably not the hat camera."""
    from src.app.camera import open_camera          # imported here: it needs OpenCV, checked first by check_libraries
    # ask for the hat camera's size: the hat camera gives it, the laptop's own camera gives a smaller picture
    width, height = cfg["hat_camera_size"]
    cap = open_camera(index, width, height)
    # read one picture; "finally" frees the camera in every case, so the app can open it again right after
    try:
        if not cap.isOpened():
            return (f"camera {index} does not open: plug in the hat camera, or change camera_index in "
                    f"config/app.yaml", None, "")
        for _ in range(10):                         # some cameras need a few tries for the first picture
            ok, frame = cap.read()
            if ok:
                break
        else:                                       # (for ... else) no break: 10 tries and still no picture
            return f"camera {index} opens but gives no picture: plug it in again", None, ""
    finally:
        cap.release()
    # the size it really gave (width, height): another size = probably not the hat camera (a warning, not a stop)
    # why the size decides: Windows does not tell OpenCV the camera's name, but their
    # largest pictures have different sizes
    got = (frame.shape[1], frame.shape[0])
    if got != (width, height):
        return (None, f"WRONG CAMERA? camera {index} gives at most {got[0]} x {got[1]}, the hat camera {width} x "
                      f"{height}: plug in the hat camera, or change camera_index in config/app.yaml",
                f"camera {index}: NOT the hat camera?")
    return None, None, f"camera {index}: the hat camera ({width} x {height} possible)"


def stop_with(problems):
    """The app cannot run: print the problems, say "hat not ready" (when the voice works), show them in a window
    (for a helper who can see), then stop."""
    text = "The hat cannot start:\n- " + "\n- ".join(problems)
    print(text, file=sys.stderr)
    try:
        from src.app.speech import speak_once
        # why say it as well: the wearer cannot read the screen
        speak_once("hat not ready")
    except Exception as e:
        print(f"(the voice does not work either: {why(e)})", file=sys.stderr)
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Smart Hat", text)
        root.destroy()
    except Exception:
        pass                                        # no screen: the printed text is enough
    sys.exit(1)


def hat_camera_plugged_in(name="Thronmax"):
    """Used by app.py (and so by approaches/app1.py ... app6.py) before it opens the camera. Is the hat camera (a
    Thronmax, see camera_index in config/app.yaml) plugged in? Another camera: put (part of) its name as Windows shows
    it (Device Manager, "Cameras") in name above, and its number in camera_index. Windows is asked for the names of
    the cameras that are plugged in, and NO camera is opened, so the laptop's own camera is never switched on by
    mistake.
    True / False; None = cannot tell (not Windows, or no answer): then app.py's own check (check_camera) still runs."""
    if sys.platform != "win32":
        return None
    import subprocess
    command = "Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue | ForEach-Object FriendlyName"
    try:
        answer = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if answer.returncode != 0:
        return None
    return name.lower() in answer.stdout.lower()
