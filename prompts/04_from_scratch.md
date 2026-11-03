# Step 4: from-scratch lecture functions + classic stair detector

Goal: the course's from-scratch requirement and lecture topics, in plain NumPy, each checked against
a library result, plus a classic (non-deep-learning) stair detector to compare with the trained head.
Follow CLAUDE.md. Code must be short and readable: students will change it live in the oral exam.

1. `src/scratch/` (plain NumPy, loops or array maths, no OpenCV inside these functions):
   - `to_gray(rgb)`, `rgb_to_hsv(rgb)`
   - `conv2d(img, kernel)` (zero padding), `gaussian_kernel(size, sigma)`, `gaussian_blur`
   - `sobel(gray)` -> gradient magnitude and direction
   - `median_filter(gray, k)`
   - `otsu_threshold(gray)` -> threshold value and binary image
   - `erode`, `dilate`, `opening`, `closing` with a given structuring element
   - `hough_lines(binary, theta_range)` -> accumulator and the strongest lines
   - `pixel_to_angle(x, width, fov_deg)` -> horizontal angle, and `angle_to_zone` -> left/ahead/right
   - `light_level(rgb)` -> "dark" / "dim" / "bright" from the mean V channel
2. `tests/test_scratch.py`: compare each function with OpenCV / scikit-image on 5 real photos
   (mean absolute difference or IoU), print a table.
3. `src/scratch/stair_lines.py`, classic stair detector:
   gray -> Gaussian -> Sobel -> Otsu -> opening with a horizontal line element -> Hough limited to
   near-horizontal angles -> "stairs" if 4 or more roughly parallel, roughly evenly spaced lines in
   the lower 2/3 of the image. Output `stairs` / `none` (up vs down is NOT attempted here).
4. `scripts/30_eval_stair_lines.py`: run it on the stairs test split (merge up+down into `stairs`),
   report accuracy and a confusion matrix next to the trained stairs head (also merged to 2 classes).
5. `scripts/31_scratch_demo.py`: one webcam frame shown in a 2x4 grid: original, gray, blur, Sobel,
   Otsu, morphology, Hough lines drawn, HSV V channel. Saved to `results/scratch_demo.jpg` (for the
   report and the oral exam).
6. `results/from_scratch.md`: the comparison tables and the demo image.

Show me `results/from_scratch.md`.
