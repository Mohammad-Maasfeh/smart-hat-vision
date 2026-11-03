# Step 5: live app with GUI and voice

Goal: the demo. One app that reads the webcam live, runs YOLO11n + both heads on a schedule, shows
everything in a simple GUI and speaks only what matters. Follow CLAUDE.md. Settings from
config/app.yaml. Must also run on Linux (Raspberry Pi later).

1. `src/app/pipeline.py`: one function `process(frame, n)` that
   - runs our from-scratch light check first (if "dark", say "too dark" once and skip the heads)
   - YOLO11n every frame (kept classes only), zone from our `pixel_to_angle` / `angle_to_zone`
   - stairs head every `stairs_every_n_frames`, place head every `place_every_n_frames`
     (use the model chosen in results/accuracy.md; load ONNX with onnxruntime if it is faster)
   - returns labels + confidences + boxes
2. `src/app/decide.py`: turns results into ONE message:
   - a result counts only if stable in `stable_k` of the last `stable_n` checks
   - priority: stairs > obstacle ahead > obstacle left/right > place change
   - never repeat the same message within `repeat_block_s`; place is only spoken when it changes
3. `src/app/speech.py`: pyttsx3 in a background thread with a queue; newest message replaces old
   unspoken ones.
4. `app.py`, GUI with Tkinter (built in, works on Windows and Linux):
   - live video with boxes and labels drawn
   - side panel: current stairs / place / nearest obstacle with confidences, FPS
   - toggles: voice on/off, obstacles on/off, stairs on/off, place on/off
   - a log of spoken messages with time
   - button "Save frame" (saves to results/snapshots/) and "Record" (saves an mp4 for the report)
5. Test it walking around with the webcam on the hat. Write `results/live_test.md`: FPS, what worked,
   and the failure cases you saw (with saved frames).

Show me `results/live_test.md`.
