# AV Scenario Data Pipeline (real nuScenes data)

A self-directed mini-project: turning raw autonomous-driving sensor logs into
a validated, tagged, model-ready dataset. Built to explore the kind of data
engineering problems described in Wayve's Data Engineer (Machine Learning)
job posting — data ingestion, quality checks, and scenario/taxonomy tagging.

I don't have professional experience in robotics or autonomous-driving data.
This project is how I taught myself the shape of that data and its real
problems, using the [nuScenes](https://www.nuscenes.org/) `v1.0-mini` dataset
plus its CAN bus expansion — both real, publicly released driving logs.

## The data, explained simply

If you haven't worked with autonomous-driving data before, here's the
vocabulary this project actually uses:

| Term | What it means here |
|---|---|
| **Scene** | One ~20-second clip of a car driving, recorded by all its sensors at once. This project uses 10 real scenes from Singapore and Boston. |
| **Sample** | A synchronized snapshot across all sensors, taken twice per second (2 Hz) — the "keyframes" of a scene. |
| **Sample data** | An individual sensor reading (one camera image, one LIDAR sweep) tied to a timestamp. |
| **Ego-motion** | How the car itself is moving — position, speed, heading, and how fast it's turning. This is the vehicle's own trajectory, not the world around it. |
| **CAN bus** | The vehicle's internal data bus. Here it gives us **`pose`** messages at 50 Hz: position, orientation, acceleration, and turn rate — the real GNSS/IMU-derived ego-motion signal the job description calls out. |
| **Ego pose** | nuScenes' own estimate of the car's position, linked to each LIDAR sweep (~20 Hz). A second, independent way of knowing where the car is — useful for cross-checking against the CAN bus stream. |
| **Maneuver** | What the car is doing at a given moment: cruising, turning, changing lanes, stopping. This project labels every moment of every scene with one of these. |

## What the pipeline does

```
load_nuscenes.py  →  data_quality.py  →  scenario_tagging.py  →  pipeline.py  →  visualize.py
   (real data)        (find problems)      (label maneuvers)      (orchestrates)   (charts)
```

1. **Load** (`src/load_nuscenes.py`) — reads the real nuScenes metadata tables
   and CAN bus files for a small, fast-to-test sample of scenes (2 by
   default; the full mini split has 10). No camera images or LIDAR point
   clouds are read — only timestamps, positions, and motion signals, since
   that's all the rest of the pipeline needs.
2. **Validate** (`src/data_quality.py`) — checks each scene for real problems:
   out-of-order timestamps, duplicate camera frames, gaps in the position
   data, and physically implausible speed or turning-rate spikes. It also
   cross-checks the two independent position sources (CAN bus vs. LIDAR-linked
   ego pose) against each other.
3. **Tag** (`src/scenario_tagging.py`) — turns the raw turn-rate and speed
   signal into a maneuver label (cruise / turn / lane change / stop) for
   every moment of the scene, using simple, explainable rules — not a
   trained model. Each scene also has a short human-written description
   from nuScenes (e.g. *"...intersection, turn left..."*), which I use as a
   sanity check: does the tagger's output actually agree with what a human
   said was happening?
4. **Publish** (`src/pipeline.py`) — ties the above together, writes a
   tagged, quality-flagged dataset, and a coverage report summarizing it.
5. **Visualize** (`src/visualize.py`) — turns the coverage report into charts.

`dags/scenario_pipeline_dag.py` shows the same four steps as an Airflow DAG —
how this would run as scheduled, retryable, monitored production tasks. It's
not executed here; `src/pipeline.py` is the runnable version for local
development.

## Running it

```bash
pip install pandas numpy pyarrow matplotlib
cd src
python pipeline.py     # loads a sample, validates, tags, publishes
python visualize.py    # produces outputs/scenario_coverage_and_quality_impact.png
```

## Results (2-scene sample)

- **1 of 2 scenes flagged** for a real data quality issue: `scene-0061` has
  two brief LIDAR frame-rate drops (spacing momentarily doubling from ~0.05s
  to ~0.10s) — a genuine, small gap in the actual sensor stream, not a
  synthetic problem.
- **Tagging validated against a real, independent source.** `scene-0061`'s
  own nuScenes description says *"...intersection, turn left..."* — and the
  tagger, using only the raw CAN bus turn-rate signal, independently found a
  `turn_left` segment. Nobody told it to look for one.
- **Maneuver time coverage** across the sample: 63.6% cruising, 19.9%
  turning left, the rest lane changes — the expected shape for real urban
  driving, where most time is spent going straight and safety-relevant
  maneuvers are comparatively rare.

![Scenario coverage and quality outcome](outputs/scenario_coverage_and_quality_impact.png)

*Left: how scene time splits across maneuvers. Right: how many scenes passed
or were flagged by the quality checks.*

## Honest limitations

- Only a 2-scene sample is shown above for fast iteration; the full 10-scene
  mini split can be run with one parameter change (`max_scenes=None`).
- Tagging is rule-based, not learned — a transparent first pass. A real
  system would likely train a classifier once labelled data existed.
- No camera images or LIDAR point clouds are processed — this project only
  goes as deep as timestamps and motion signals allow.

## What I'd explore next

- Run the full 10-scene mini split and compare quality/coverage results.
- A learned scenario classifier, benchmarked against this rule-based
  baseline.
- Extending the taxonomy toward ODD (Operational Design Domain) definitions —
  explicit weather/lighting/road-type combinations that define where a
  model is expected to operate reliably.
