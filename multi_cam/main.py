#@Author: Akash Manna
#@Date: 21/02/2026
"""
python main.py --video1 /data/dataset/demo_video/output.mp4 --video2 /data/dataset/demo_video/output.mp4
python main.py --use-camera (for live Sentech camera capture)
"""

import os
import sys
import ctypes

# --- Set up StApi library paths for Sentech cameras ---
# This must be done BEFORE importing stapipy
STAPI_ROOT = "/opt/sentech"
if os.path.exists(STAPI_ROOT):
    lib_path = os.path.join(STAPI_ROOT, "lib")
    genicam_path = os.path.join(STAPI_ROOT, "lib/GenICam")
    
    # Add to library path
    if "LD_LIBRARY_PATH" in os.environ:
        os.environ["LD_LIBRARY_PATH"] = f"{lib_path}:{genicam_path}:{os.environ['LD_LIBRARY_PATH']}"
    else:
        os.environ["LD_LIBRARY_PATH"] = f"{lib_path}:{genicam_path}"
    
    os.environ["STAPI_ROOT_PATH"] = STAPI_ROOT
    os.environ["GENICAM_GENTL64_PATH"] = f"{lib_path}:{os.environ.get('GENICAM_GENTL64_PATH', '')}"
    
    # Pre-load StApi library
    try:
        ctypes.cdll.LoadLibrary(os.path.join(lib_path, "libStApi_TL.so.1.2"))
    except OSError as e:
        print(f"Warning: Could not pre-load StApi library: {e}")

import torch
import numpy as np
import cv2
from pathlib import Path
import sort
import json
# import utilities
import homography_tracker
import global_counter
from models.yolo.detection import YOLODetector
from models.sam2.sam import SAM
from concurrent.futures import ThreadPoolExecutor
import track_utilities
import time
import numpy as np
from icecream import ic
import threading

class BboxDrawer:
    def __init__(self, image):
        self.image = image.copy()
        self.original = image.copy()
        self.drawing = False
        self.start_x = 0
        self.start_y = 0
        self.end_x = 0
        self.end_y = 0
        self.bbox = None
        
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_x = x
            self.start_y = y
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.image = self.original.copy()
                # Draw semi-transparent rectangle while dragging
                cv2.rectangle(self.image, (self.start_x, self.start_y), (x, y), (0, 255, 0), 2)
                # Add corner circles for clarity
                cv2.circle(self.image, (self.start_x, self.start_y), 5, (255, 0, 0), -1)
                cv2.circle(self.image, (x, y), 5, (0, 0, 255), -1)
                # Add text showing coordinates
                cv2.putText(self.image, f"({self.start_x}, {self.start_y})", 
                           (self.start_x - 50, self.start_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                cv2.putText(self.image, f"({x}, {y})", 
                           (x + 10, y + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.imshow('Draw Incision Area', self.image)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_x = x
            self.end_y = y
            self.bbox = [self.start_x, self.start_y, self.end_x, self.end_y]
            # Display final box
            self.image = self.original.copy()
            cv2.rectangle(self.image, (self.start_x, self.start_y), (self.end_x, self.end_y), (0, 255, 0), 3)
            cv2.circle(self.image, (self.start_x, self.start_y), 7, (255, 0, 0), -1)
            cv2.circle(self.image, (self.end_x, self.end_y), 7, (0, 0, 255), -1)
            cv2.putText(self.image, f"({self.start_x}, {self.start_y})", 
                       (self.start_x - 50, self.start_y - 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(self.image, f"({self.end_x}, {self.end_y})", 
                       (self.end_x + 10, self.end_y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('Draw Incision Area', self.image)
            
    def get_bbox(self):
        window_name = 'Draw Incision Area'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, self.image)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        print("Draw bounding box on the image (click and drag).")
        print("Press 'c' to confirm, 'r' to reset, or 'q' to quit.")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):  # Confirm
                if self.bbox is not None:
                    print(f"Bounding box confirmed: {self.bbox}")
                    cv2.destroyWindow(window_name)
                    return self.bbox
                else:
                    print("Please draw a bounding box first.")
            elif key == ord('r'):  # Reset
                self.image = self.original.copy()
                self.bbox = None
                cv2.imshow(window_name, self.image)
                print("Reset. Draw again.")
            elif key == ord('q'):  # Quit
                cv2.destroyWindow(window_name)
                return None


# --- Global StApi initialization (singleton pattern) ---
class StApiManager:
    """Singleton manager for StApi initialization shared across all cameras."""
    _initialized = False
    _st_system = None
    _st_converter = None
    _st_module = None
    _devices = []
    _lock = threading.Lock()
    
    @classmethod
    def initialize(cls):
        """Initialize StApi system and discover all cameras once."""
        if cls._initialized:
            return
        
        with cls._lock:
            if cls._initialized:
                return
            
            try:
                import stapipy as st
                cls._st_module = st
                
                st.initialize()
                cls._st_converter = st.create_converter(st.EStConverterType.PixelFormat)
                cls._st_converter.destination_pixel_format = st.EStPixelFormatNamingConvention.BGR8
                cls._st_system = st.create_system()
                
                # Discover all available devices
                cls._devices = []
                while True:
                    try:
                        device = cls._st_system.create_first_device()
                        cls._devices.append(device)
                        print(f"Found camera: {device.info.display_name}")
                    except:
                        break
                
                if not cls._devices:
                    raise RuntimeError("No cameras found!")
                
                cls._initialized = True
                print(f"StApi system initialized with {len(cls._devices)} camera(s)")
            except ImportError:
                print("ERROR: stapipy not available. Install with: pip install stapipy")
                raise
            except Exception as e:
                print(f"ERROR initializing StApi system: {e}")
                raise
    
    @classmethod
    def get_device(cls, index):
        """Get a specific camera device by index."""
        if not cls._initialized:
            cls.initialize()
        if index >= len(cls._devices):
            raise RuntimeError(f"Camera {index} not found. Only {len(cls._devices)} cameras available.")
        return cls._devices[index]
    
    @classmethod
    def get_converter(cls):
        """Get the global converter."""
        if not cls._initialized:
            cls.initialize()
        return cls._st_converter
    
    @classmethod
    def num_devices(cls):
        """Get number of available devices."""
        if not cls._initialized:
            cls.initialize()
        return len(cls._devices)


class CameraStreamCapture:
    """
    Real-time camera capture using StApi (Sentech cameras).
    Provides frame streaming as an alternative to cv2.VideoCapture for video files.
    """
    def __init__(self, camera_index=0, use_stapi=False):
        self.camera_index = camera_index
        self.use_stapi = use_stapi
        self.device = None
        self.datastream = None
        self.st_converter = None
        self.is_running = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.acquisition_thread = None
        self.frame_count = 0
        self.fps = 0.0
        self._prev_frame_time = time.time()
        
        if self.use_stapi:
            self._initialize_stapi()
    
    def _initialize_stapi(self):
        """Initialize camera from global StApi system."""
        try:
            # Initialize global system and discover all cameras
            StApiManager.initialize()
            
            # Get device for this camera index
            self.device = StApiManager.get_device(self.camera_index)
            self.st_converter = StApiManager.get_converter()
            self.datastream = self.device.create_datastream()
            
            print(f"StApi Camera {self.camera_index} initialized: {self.device.info.display_name}")
        except Exception as e:
            print(f"ERROR initializing camera {self.camera_index}: {e}")
            raise
    
    def start_capture(self):
        """Start capturing frames in a background thread."""
        if self.is_running:
            return
        
        self.is_running = True
        if self.use_stapi:
            # IMPORTANT: datastream must start BEFORE device
            self.datastream.start_acquisition()
            self.device.acquisition_start()
            self.acquisition_thread = threading.Thread(
                target=self._acquisition_loop,
                daemon=True
            )
            self.acquisition_thread.start()
            print(f"Camera {self.camera_index} capture started")
    
    def stop_capture(self):
        """Stop capturing frames."""
        self.is_running = False
        if self.use_stapi:
            try:
                # Reverse order of start: device first, then datastream
                self.device.acquisition_stop()
                self.datastream.stop_acquisition()
            except:
                pass
            if self.acquisition_thread:
                self.acquisition_thread.join(timeout=2)
    
    def _acquisition_loop(self):
        """Background thread loop for continuous frame acquisition."""
        while self.is_running:
            if self.datastream.is_grabbing:
                try:
                    with self.datastream.retrieve_buffer(5000) as st_buffer:
                        if st_buffer.info.is_image_present:
                            # Convert StApi buffer to numpy array
                            raw_image = st_buffer.get_image()
                            converted_image = self.st_converter.convert(raw_image)
                            data = converted_image.get_image_data()
                            nparr = np.frombuffer(data, np.uint8)
                            frame = nparr.reshape(
                                converted_image.height, 
                                converted_image.width, 
                                3
                            )
                            
                            # Update metrics
                            curr_time = time.time()
                            self.fps = 1.0 / (curr_time - self._prev_frame_time) \
                                if (curr_time - self._prev_frame_time) > 0 else 0
                            self._prev_frame_time = curr_time
                            self.frame_count += 1
                            
                            # Store frame thread-safely
                            with self.frame_lock:
                                self.current_frame = frame
                except Exception as e:
                    print(f"ERROR in acquisition loop for camera {self.camera_index}: {e}")
            time.sleep(0.001)  # Small delay to prevent CPU spinning
    
    def read(self):
        """
        Read next frame (mimics cv2.VideoCapture.read()).
        Returns (ret, frame) tuple for compatibility.
        """
        if self.use_stapi:
            with self.frame_lock:
                if self.current_frame is not None:
                    return True, self.current_frame.copy()
            return False, None
        else:
            raise RuntimeError("CameraStreamCapture must be initialized with use_stapi=True")
    
    def isOpened(self):
        """Check if camera stream is open (mimics cv2.VideoCapture.isOpened())."""
        if self.use_stapi:
            return self.is_running
        return False
    
    def wait_for_first_frame(self, timeout=10):
        """
        Wait for the first frame to arrive from the camera.
        Returns True if frame arrived, False if timeout.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            with self.frame_lock:
                if self.current_frame is not None:
                    return True
            time.sleep(0.1)  # Poll every 100ms
        return False
    
    def release(self):
        """Release camera resources."""
        self.stop_capture()
        if self.use_stapi:
            try:
                if self.datastream:
                    self.datastream.destroy()
                if self.device:
                    self.device.destroy()
            except:
                pass
    
    def get_frame_count(self):
        """Get total frames captured."""
        return self.frame_count
    
    def get_fps(self):
        """Get current FPS."""
        return self.fps


def run_tracker(tracker, incision_area, prompt):
    tracker.set_incision_area(incision_area)
    tracker.current_text_prompt = prompt
    tracker.track()

def main(opts):
    # Initialize video sources (can be files or live cameras)
    if opts.use_camera:
        print("Initializing cameras for live capture...")
        video1 = CameraStreamCapture(camera_index=0, use_stapi=True)
        video2 = CameraStreamCapture(camera_index=1, use_stapi=True)
        
        # Start capture threads
        video1.start_capture()
        video2.start_capture()
        
        # Wait for frames to be available from both cameras
        print("Waiting for camera frames...")
        print("  Camera 0...", end="", flush=True)
        if not video1.wait_for_first_frame(timeout=15):
            raise RuntimeError("Camera 0 did not receive frames within 15 seconds")
        print(" OK")
        
        print("  Camera 1...", end="", flush=True)
        if not video2.wait_for_first_frame(timeout=15):
            raise RuntimeError("Camera 1 did not receive frames within 15 seconds")
        print(" OK")
        
        assert video1.isOpened(), "Camera 0 is not open"
        assert video2.isOpened(), "Camera 1 is not open"
        print("Both cameras ready!")
    else:
        print(f"Loading video files: {opts.video1}, {opts.video2}")
        video1 = cv2.VideoCapture(opts.video1)
        assert video1.isOpened(), f"Could not open video1 source {opts.video1}"
        video2 = cv2.VideoCapture(opts.video2)
        assert video2.isOpened(), f"Could not open video2 source {opts.video2}"

    cam4_H_cam1 = np.load(opts.homography)#np.eye(3)#
    cam1_H_cam4 = np.linalg.inv(cam4_H_cam1)

    homographies = list()
    homographies.append(np.eye(3))
    homographies.append(cam1_H_cam4)


    ic("Initializing Global tracker")
    global_tracker= homography_tracker.MultiCameraTracker(homographies, iou_thres=0.2)
    # Initialize shared models once
    print("Initializing shared YOLO model...")
    shared_yolo = YOLODetector(
        # "/data/dataset/weights/base_weight/weights/best_wo_specialised_training.pt", 
        opts.yolo_chkpt,
        conf_thres=0.15,
        iou_thres=0.25,
        imgsz= 2496
    )
    print("YOLO classes: ", shared_yolo.names)
    print("Initializing shared SAM model...")
    shared_sam = SAM()
    shared_sam.build_model(
        "sam2.1_hiera_large",
        opts.sam_chkpt,
        predictor_type="video",
        device="cuda:0",
        use_txt_prompt=True
    )

    output_dirs = [
        Path("./output/camera1"),
        Path("./output/camera2")
    ]

    for out_dir in output_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "frames").mkdir(exist_ok=True)
        (out_dir / "class_counts").mkdir(exist_ok=True)

    # Create global class counts output directory
    global_counts_dir = Path("./output/global_class_counts")
    global_counts_dir.mkdir(parents=True, exist_ok=True)

    # Initialize global counter for deduplicated IN/OUT counting
    global_counter_manager = global_counter.GlobalCountManager()

    # Create trackers with shared models
    trackers = [
        sort.Sort(
            shared_yolo=shared_yolo,
            shared_sam=shared_sam,
            video_path=video,
            save_video=True,
            use_txt_prompt=True,
            mode="realtime",
            output_path=output_path,
        )
        for video, output_path in zip([video1, video2], ["video1.mp4", "video2.mp4"])
    ]

    # Configure trackers with interactive bounding box drawing
    for i, tracker in enumerate(trackers):
        print(f"\n{'='*50}")
        print(f"Setting incision area for Camera {i+1}")
        print(f"{'='*50}")
        
        # Read first frame to draw bbox on
        video_source = [video1, video2][i]
        
        if opts.use_camera:
            # For camera streams, read from the already-initialized camera
            ret, frame = video_source.read()
        else:
            # For video files, create a new capture for first frame
            cap = cv2.VideoCapture([opts.video1, opts.video2][i])
            ret, frame = cap.read()
            cap.release()
        
        if ret:
            drawer = BboxDrawer(frame)
            bbox = drawer.get_bbox()
            
            if bbox is not None:
                # Convert [x1, y1, x2, y2] to [x1, y1, x2, y2] format expected
                incision_area = [bbox[0], bbox[1], bbox[2], bbox[3]]
                tracker.set_incision_area(incision_area)
                print(f"Camera {i+1} incision area set to: {incision_area}")
            else:
                print(f"No bounding box drawn for Camera {i+1}, using default")
                tracker.set_incision_area([700, 1040+200, 1490-200, 1790])
        else:
            print(f"Could not read frame from source {i+1}, using default")
            tracker.set_incision_area([700, 1040+200, 1490-200, 1790])
        
        tracker.current_text_prompt = 'car'
        tracker.initialize_tracking()
    
    # Process frames synchronously
    combined_video_writer = None
    fps = 10  # Default FPS

    frame_count = 0
    while True:
        active_trackers = 0
        
        per_frame_class_count= []
        frames= []
        all_tracks= []
        for i, tracker in enumerate(trackers):
            
            frame ,class_count, ret = tracker.process_frame(opts.classes)
            per_frame_class_count.append(class_count)
            #NOTE:testing framedata_manager
            bboxes, obj_ids, feats= tracker.get_current_frame_bboxes_and_ids()
            if len(bboxes)>0 and len(obj_ids)>0:
                tracks_array = np.zeros((len(bboxes), 5+len(feats[0])))
                for idx, (bbox, obj_id, feat) in enumerate(zip(bboxes, obj_ids, feats)):
                    tracks_array[idx, 0:5]= [bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3], obj_id]
                    tracks_array[idx, 5:]=feat
                all_tracks.append(tracks_array)
            else:
                all_tracks.append(np.empty((0, 5)))
            frames.append(frame)
            #Saving the result
            if frame is not None:
                frame_filename= "frame.jpg"
                frame_path= output_dirs[i]/"frames"/frame_filename
                cv2.imwrite(str(frame_path), frame)
            
            if class_count:
                counts_data = {
                    "frame_number": frame_count,
                    "classes": {}
                    }
                count_filename= "counts.json"
                count_path = output_dirs[i]/"class_counts"/count_filename
                with open(count_path, 'w') as f:
                    for category, counts in class_count.items():
                        counts_data["classes"][category] = {
                            "IN": int(counts['IN']),
                            "OUT": int(counts['OUT']),
                            "total": int(counts['IN'] + counts['OUT'])
                        }
                    json.dump(counts_data, f, indent=2)
            else:
                counts_data = {
                    "frame_number": frame_count,
                    "classes": {}
                    }
                counts_data["classes"]["clamp"] = {
                            "IN": 0,
                            "OUT": 0,
                            "total": 0
                        }
                count_filename= "counts.json"
                count_path = output_dirs[i]/"class_counts"/count_filename
                with open(count_path, 'w') as f:
                    json.dump(counts_data, f, indent=2)


            if ret:
                active_trackers += 1
            else:
                print(f"Tracker {i+1} finished")
        
        if active_trackers == 0:
            break
        
        # Update global tracker with tracks from all cameras
        if len(all_tracks) == len(trackers):
            global_ids = global_tracker.update(all_tracks)

            # --- Global-ID-based IN/OUT counting (deduplicated across cameras) ---
            frame_events = [tracker.get_frame_events() for tracker in trackers]
            global_counts = global_counter_manager.update(global_ids, frame_events)

            # Write global per-frame counts to JSON
            global_counts_data = {
                "frame_number": frame_count,
                "classes": {}
            }
            for category, counts in global_counts.items():
                global_counts_data["classes"][category] = {
                    "IN": counts["IN"],
                    "OUT": counts["OUT"],
                    "total": counts["IN"] + counts["OUT"]
                }
            if not global_counts:
                global_counts_data["classes"]["clamp"] = {"IN": 0, "OUT": 0, "total": 0}
            global_count_path = global_counts_dir / f"counts_.json"
            with open(global_count_path, 'w') as f:
                json.dump(global_counts_data, f, indent=2)

            # Log global tracking results
            print(f"\n{'='*50}")
            print(f"Frame {frame_count} - Global Tracking Results:")
            print(f"{'='*50}")
            for cam_idx, (local_to_global, tracks) in enumerate(zip(global_ids, all_tracks)):
                print(f"\nCamera {cam_idx + 1}:")
                print(f"  Active tracks: {len(tracks)}")
                if len(tracks) > 0:
                    print(f"  Local ID -> Global ID mapping:")
                    for local_id, global_id in local_to_global.items():
                        print(f"    Local ID {local_id} -> Global ID {global_id}")
            if global_counts:
                print(f"\n  Global counts (deduplicated): {global_counts}")

        homography_dict = {
        (0, 1): cam4_H_cam1,
        (1, 0): cam1_H_cam4,
        }
        frames = track_utilities.draw_all_projected_tracks(frames, all_tracks, global_ids, homography_dict)


        if all(f is not None for f in frames):
            # Resize frames to same height if needed
            max_height = max(f.shape[0] for f in frames)
            resized_frames = []
            for f in frames:
                if f.shape[0] != max_height:
                    scale = max_height / f.shape[0]
                    new_width = int(f.shape[1] * scale)
                    f = cv2.resize(f, (new_width, max_height))
                resized_frames.append(f)
            
            # Stack frames horizontally
            vis = np.hstack(resized_frames)
            
            # Initialize video writer on first frame
            if combined_video_writer is None:
                video_height, video_width = vis.shape[:2]
                combined_video_path = Path("./output") / "combined_tracking.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                combined_video_writer = cv2.VideoWriter(
                    str(combined_video_path),
                    fourcc,
                    fps,
                    (video_width, video_height)
                )
                print(f"\nCreating combined video: {combined_video_path}")
                print(f"Resolution: {video_width}x{video_height}, FPS: {fps}")
            
            # Write frame to video
            combined_video_writer.write(vis)
                        
        frame_count += 1
        print(f"\nProcessed frame {frame_count}")
        print("="*50)
    
        # Now save the frame and the output
        
        # for i, class_count in enumerate(per_frame_class_count):
        #     print(f"Tracker {i+1} class counts: {class_count}")

        print("="*20)

        time.sleep(0.5)
    
    # Cleanup
    for tracker in trackers:
        tracker.cleanup_tracking()
    
    # Release video sources
    if opts.use_camera:
        video1.release()
        video2.release()
        print("Camera streams released")
    else:
        video1.release()
        video2.release()
        print("Video files released")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video1", type=str, default="./epfl/cam1.mp4")
    parser.add_argument("--video2", type=str, default="./epfl/cam4.mp4")
    parser.add_argument("--homography", type=str, default="./calib_mat/camera_0_1_050526.npy")
    parser.add_argument("--classes", type=int, nargs='*', default=None, help="List of class IDs to detect.")
    parser.add_argument("--yolo_chkpt", type= str, default= "./checkpoints/checkpoints/yolo_model/best.pt")
    parser.add_argument("--sam_chkpt", type= str, default= "./checkpoints/checkpoints/sam_model/model_large_38000.pt")
    parser.add_argument(
        "--iou-thres",
        type=float,
        default=0.3,
        help="IOU threshold to consider a match between two bounding boxes.",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=30,
        help="Max age of a track, i.e., how many frames will we keep a track alive.",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Minimum number of matches to consider a track.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.30,
        help="Confidence value for the YoloV5 detector.",
    )
    parser.add_argument(
        "--use-camera",
        action="store_true",
        default=False,
        help="Use live cameras (StApi) instead of video files.",
    )

    opts = parser.parse_args()

    main(opts)
