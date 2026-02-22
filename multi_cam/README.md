# Multi-cam object tracking using Lang2SegTrack

## Code Structure
1. main.py: driver code.
2. sort.py: Local tracker.
3. homography_tracker.py: Algorithm for homography-based tracking for multiple cameras.


To run the code:

```bash
python main.py --video1 /data/dataset/demo_video/output.mp4 --video2 /data/dataset/demo_video/output.mp4
```

## TODO

[ ] Modify the association logic using YOLO features.
