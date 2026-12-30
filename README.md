# Egg segmentation and tracking

## Setup
    pip install -r requirements.txt

Download the Roboflow dataset into `data/`. Run all commands from the repo root.

## Run
    python src/split.py data
    python src/sam_segment.py                                  # Task 1, GPU
    python src/evaluate.py --subset dev --note "baseline"      # Tasks 2 and 3
    python src/evaluate.py --subset eval --note "final"        # once, at the end
    yt-dlp -f "mp4" -o data/video.mp4 "https://www.youtube.com/watch?v=Y4JyV94y2_A"
    python src/track.py data/video.mp4                         # Task 4
