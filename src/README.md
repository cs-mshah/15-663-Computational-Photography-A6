# Assignment 6

Use Python 3.12 or newer and run from the repository root. Extract the supplied
archives into one directory containing `frog/` and `calib/`.

```sh
python -m pip install -r src/requirements.txt
python src/run.py --data /path/to/extracted --output data/part1
python src/bonus.py --data /path/to/extracted --part1 data/part1 --output data/bonus
```

The bonus command can use the included full-resolution archives in
`data/part1`. For low-resolution runs, add `--low-res` to both commands and
give Part 1 a separate output directory. Point `--part1` at that directory.
The low-resolution calibration images are in `calib-lr/`.
