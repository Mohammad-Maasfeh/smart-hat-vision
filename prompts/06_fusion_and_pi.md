# Step 6 (optional): ultrasonic fusion and Raspberry Pi

Only after step 5 works. Follow CLAUDE.md.

A. Ultrasonic fusion ("chair ahead, 80 cm")
   - The UNO must run an Arduino sketch that prints one line per scan over USB serial, for example
     `F:85 FR:999 R:120 BR:999 B:999 BL:999 L:60 FL:999` (cm, 999 = nothing). (The MATLAB server
     firmware cannot be used at the same time, so this is a demo mode.)
   - `src/app/ultrasonic.py`: read the serial port (pyserial) in a background thread, keep the
     latest distance per sensor.
   - In decide.py: zone "front-left" -> sensor FL (S8), "ahead" -> F (S1), "front-right" -> FR (S2);
     add the distance to the message when that sensor reads under 200 cm.
   - Port name in config/app.yaml.

B. Raspberry Pi 5 (CPU only)
   - `docs/pi_setup.md`: Raspberry Pi OS 64-bit, venv, install (ultralytics, opencv-python,
     onnxruntime, numpy, pyttsx3 + espeak-ng, pyyaml), copy `models/` and `config/`.
   - Export YOLO11n to ONNX (or NCNN) for speed; heads via onnxruntime.
   - `scripts/40_pi_benchmark.py`: FPS of the full pipeline on the Pi; try 320x320 YOLO input if slow.
   - `results/pi_benchmark.md`: FPS, temperature after 10 minutes (`vcgencmd measure_temp`),
     throttling (`vcgencmd get_throttled`).
