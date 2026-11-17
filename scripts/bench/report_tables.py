"""Investigation (2026-11-16): print every saved measurement (.venv_bench/data/runs/*.json and the other result
files) as Markdown tables, for results/benchmark_v2.md. Nothing is measured here.
usage: .venv_bench\\Scripts\\python scripts/bench/report_tables.py > tables.md"""
import json
import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / ".venv_bench" / "data"
RUNS = BENCH / "runs"


def load(pattern):
    return [(Path(p).stem, json.loads(Path(p).read_text())) for p in sorted(glob.glob(str(RUNS / pattern)))]


def env_text(e):
    if not e:
        return "-"
    power = "charger" if e.get("on_charger") else f"battery {e.get('battery_percent')}%"
    busy = ", ".join(e.get("busy_processes", [])[:4]) or "nothing else busy"
    return f"{e['time'][11:16]}, {power}, CPU load before {e.get('cpu_load_percent_2s')}% ({busy}); GPU {e.get('gpu')}"


print("## Conditions of every run\n\n| run | conditions at the start |\n|---|---|")
for name, d in load("*.json"):
    if "env" in d:
        print(f"| {name} | {env_text(d['env'])} |")

for name, d in load("variants_*.json"):
    print(f"\n## Model variants alone ({name}): ms per frame, one frame at a time\n")
    print("| group | variant | device | median ms | p90 ms | NVIDIA busy (max %) | note |\n|---|---|---|---|---|---|---|")
    for r in d["rows"]:
        print(f"| {r['group']} | {r['variant']} | {r['device']} | {r.get('median', '-')} | {r.get('p90', '-')} | "
              f"{r.get('nvidia_util_max', '')} | {r.get('note', '')} |")

for name, d in load("spin_*.json"):
    print(f"\n## ONNX Runtime thread spinning ({name}; {env_text(d['env'])})\n")
    print("| sequence | median ms | p90 ms | n |\n|---|---|---|---|")
    for k, s in d["rows"].items():
        print(f"| {k} | {s['median']} | {s['p90']} | {s['n']} |")

for name, d in load("heads_*.json"):
    print(f"\n## Both heads on the CPU, separate vs shared trunk, spinning off ({name}; {env_text(d['env'])})\n")
    print("| heads | median ms | p90 ms | n |\n|---|---|---|---|")
    for k, s in d["rows"].items():
        print(f"| {k} | {s['median']} | {s['p90']} | {s['n']} |")

for name, d in load("cuda_*.json"):
    print(f"\n## ONNX Runtime CUDA provider ({name}, onnxruntime-gpu {d['ort']}, preload: {d['preload_dlls']}; "
          f"GPU after: {d.get('gpu')})\n")
    print("| model | CPU median ms | CUDA median ms | CUDA p90 ms | largest difference vs CPU | note |\n|---|---|---|---|---|---|")
    for r in d["rows"]:
        print(f"| {r['model']} | {r['cpu_median_ms']} | {r.get('cuda_median_ms', '-')} | {r.get('cuda_p90_ms', '-')} | "
              f"{r.get('max_diff_vs_cpu', '-')} | {r.get('cuda', '')[:150]} |")

for name, d in load("stages_*.json"):
    print(f"\n## Today's app, per stage ({name}, source {d['source']}, {d['frames']} frames)\n")
    if d.get("camera_alone"):
        print(f"Camera alone (no models): {d['camera_alone']}\n")
    print("| stage | mean ms | median ms | p90 ms |\n|---|---|---|---|")
    for k, s in d["stages_ms"].items():
        print(f"| {k} | {s.get('mean')} | {s.get('median')} | {s.get('p90')} |")
    print(f"\nFPS with both heads on every frame: **{d['fps_every_head_every_frame']}**; with the app's place schedule "
          f"(about once per second): **{d['fps_app_schedule_estimate']}**")

runs = load("pipeline_*.json")
if runs:
    print("\n## Pipelines: camera FPS, display FPS, model answers per second, reaction\n")
    print("| run | mode | source | YOLO | heads | place every | camera FPS | display FPS | answers/s (yolo / stairs / "
          "place) | model pass ms (median) | frame age at answer ms (median) | reaction up / down (s) | CPU % | "
          "power |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in runs:
        a = d["args"]
        ans = d["model_answers_per_s"]
        print(f"| {a['label']} (video {a['start']}-{a['start'] + a['seconds']:.0f} s) | {a['mode']} | {a['source']} | "
              f"{a['yolo']} every {a['yolo_every']} | {a['heads']} "
              f"{a['heads_device']} ({a['pre']}) | {a['place_every_s']} s | {d['camera_fps']} | {d['display_fps']} | "
              f"{ans['yolo']} / {ans['stairs']} / {ans['place']} | {d['model_pass_ms'].get('median')} | "
              f"{d['frame_age_at_answer_ms'].get('median')} | {d.get('reaction_s_up', '-')} / "
              f"{d.get('reaction_s_down', '-')} | {d['cpu_load_percent']} | "
              f"{'charger' if d['env'].get('on_charger') else 'battery'} |")
    print("\nWhat each run said (video time in s: message; candidates `svm:<backbone>` use their own speak thresholds "
          "from their 5-fold CV):\n")
    for name, d in runs:
        print(f"- {d['args']['label']}: " + "; ".join(f"{t} {m}" for t, m in d["messages"]))

for name, d in load("camera_*.json"):
    print(f"\n## Camera ({name}, index {d['index']})\n")
    print("| backend | open s | as opened | default FPS | old frames waiting after 500 ms | with BUFFERSIZE 1 | "
          "threaded capture (busy 100 ms) | asking 30 FPS | manual exposure -5 | restored |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    for b, r in d["backends"].items():
        if "error" in r:
            print(f"| {b} | {r.get('open_s')} | {r['error']} | | | | | | | |")
            continue
        o = r["as_opened"]
        print(f"| {b} | {r['open_s']} | {o['size']} {o['fourcc']}, reported fps {o['fps']}, auto exp {o['auto_exposure']}, "
              f"exp {o['exposure']} | {r['default']} | {r['buffer_old_frames_after_500ms']} | "
              f"{r['buffer_old_frames_after_500ms_with_buffersize_1']} (accepted {r['buffersize_1_accepted']}) | "
              f"{r['threaded_capture_busy_100ms']} | {r['ask_30fps']} | {r['manual_exposure_-5']} | "
              f"{r['restored_exposure_settings']} -> {r['after_restore']} |")
    print(f"\nFresh open after the test (the app's way): {d['fresh_open_after_test']}")

for name, d in load("voice_*.json"):
    print(f"\n## Voice ({name})\n\n| message | engine start ms | until speech starts ms | whole message ms |\n|---|---|---|---|")
    for r in d["rows"]:
        print(f"| {r['text']} | {r['init_ms']} | {r['to_start_ms']} | {r['total_ms']} |")

for name, d in load("coco_eval_*.json"):
    if d["photos"] < 5000:
        continue
    print(f"\n## YOLO11n input size vs accuracy (COCO val2017, {d['photos']} photos, the app's 15 classes)\n")
    print("| imgsz | AP 50-95 | AP50 | AP small | AP medium | AP large | AR100 | recall of LARGE objects at conf 0.6 |\n"
          "|---|---|---|---|---|---|---|---|")
    for s, r in d["sizes"].items():
        print(f"| {s} | {r['AP']} | {r['AP50']} | {r['AP_small']} | {r['AP_medium']} | {r['AP_large']} | {r['AR100']} | "
              f"{r['recall_large_at_conf_0.6_iou_0.5']} |")

cv = BENCH / "backbones_cv.json"
if cv.exists():
    d = json.loads(cv.read_text())
    for head, rows in d.items():
        print(f"\n## Frozen backbone + SVM, 5-fold cross-validation ({head}; the folds of 22_choose_model.py)\n")
        print("| backbone | features | accuracy | macro F1 | QU accuracy | QU macro F1 | QU recall per class | QU said right "
              "(at its own 0.95 thresholds) / real |\n|---|---|---|---|---|---|---|---|")
        for name, r in rows.items():
            said = ", ".join(f"{c} {int(v)}/{r['real_qu'][c]}" for c, v in r["spoken_qu"].items())
            print(f"| {name} | {r['dims']} | {r['accuracy']} | {r['macro_f1']} | {r['accuracy_qu']} | {r['macro_f1_qu']} | "
                  f"{r['recall_qu']} | {said} |")

th = BENCH / "thresholds_table.json"
if th.exists():
    d = json.loads(th.read_text())
    print("\n## Speak thresholds at precision 0.85 / 0.90 / 0.95 (today's models, held-out photos of the 5-fold CV)\n")
    print("| class | target | threshold | all: real / said right / missed (silent + as other) / false alarms / precision | "
          "QU: real / said right / missed / false alarms / precision |\n|---|---|---|---|---|")
    for key, rows in d["tables"].items():
        for t in (0.85, 0.9, 0.95):
            a = next(r for r in rows if r["target"] == t and r["part"] == "all")
            q = next(r for r in rows if r["target"] == t and r["part"] == "QU")
            f = lambda r: (f"{r['real']} / {r['said_right']} / {r['missed']} ({r['silent']} + {r['as_other']}) / "
                           f"{r['false_alarms']} / {r['precision']}")
            print(f"| {key} | {t} | {a['threshold']} | {f(a)} | {f(q)} |")
    print("\nTest video (72 s), the app's decide() replayed with these thresholds:\n\n| thresholds | messages | per minute | "
          "kinds | when (frame: message) |\n|---|---|---|---|---|")
    for name, r in d["video"].items():
        print(f"| {name} | {len(r['said'])} | {r['per_minute']:.1f} | {r['kinds']} | "
              f"{'; '.join(f'{f}: {m}' for f, m in r['said'])} |")

for cand in sorted(BENCH.glob("thresholds_*.json")):
    if cand.name == "thresholds_table.json":
        continue
    d = json.loads(cand.read_text())
    print(f"\n## Speak thresholds for the candidate {cand.stem[11:]} + SVM (held-out photos of the 5-fold CV)\n")
    print("| class / target | threshold | all: real / said right / false alarms / precision | QU: real / said right / "
          "false alarms |\n|---|---|---|---|")
    for key, r in d.items():
        a, q = r["all"], r["qu"]
        print(f"| {key} | {r['threshold']} | {a['real']} / {a['spoken_right']} / {a['spoken'] - a['spoken_right']} / "
              f"{a['precision']} | {q['real']} / {q['spoken_right']} / {q['spoken'] - q['spoken_right']} |")

judge = BENCH / "judge_test.json"
if judge.exists():
    d = json.loads(judge.read_text())
    print("\n## Frozen backbone + SVM judged on the test sets (NOT used for choosing; SVM trained on train, kernel / C "
          "chosen on val, speak thresholds from the 5-fold CV)\n")
    print("| head | backbone | test set | photos | accuracy | recall per class | voice: said right | voice: false |\n"
          "|---|---|---|---|---|---|---|---|")
    for head, rows in d.items():
        for name, r in rows.items():
            for part in ("public test", "QU test"):
                if part in r:
                    p = r[part]
                    print(f"| {head} | {name} | {part} | {p['photos']} | {p['accuracy']:.3f} | "
                          f"{', '.join(f'{c} {v}' for c, v in p['recall'].items())} | "
                          f"{', '.join(f'{c} {v}' for c, v in p['voice_said_right'].items())} | "
                          f"{', '.join(f'{c} {v}' for c, v in p['voice_false'].items())} |")
