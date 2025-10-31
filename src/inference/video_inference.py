"""
Video inference with plate detection and cropping
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Optional
from ultralytics import YOLO


class VideoInference:
    """Video inference with plate extraction"""
    
    def __init__(self, model_path: str, conf_threshold: float = 0.25):
        """
        Initialize video inference
        
        Args:
            model_path: Path to YOLO model
            conf_threshold: Confidence threshold for detection
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
    
    def extract_plates(
        self,
        video_path: str,
        output_folder: str,
        frame_skip: int = 5,
        save_annotated: bool = False
    ) -> int:
        """
        Extract license plates from video
        
        Args:
            video_path: Path to input video
            output_folder: Folder to save cropped plates
            frame_skip: Process every Nth frame (default: 5)
            save_annotated: Save annotated video (default: False)
            
        Returns:
            Number of plates extracted
        """
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\nVideo info: {width}x{height} @ {fps}fps, {total_frames} frames")
        print(f"Processing every {frame_skip} frames...")
        
        # Setup video writer if needed
        writer = None
        if save_annotated:
            output_video = output_path / f"annotated_{Path(video_path).name}"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
        
        frame_idx = 0
        plate_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Skip frames
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue
            
            # Run inference
            results = self.model(frame, conf=self.conf_threshold, verbose=False)
            
            # Process detections
            for result in results:
                boxes = result.boxes
                
                for box in boxes:
                    # Get coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    # Crop plate
                    plate_img = frame[y1:y2, x1:x2]
                    
                    if plate_img.size > 0:
                        # Save cropped plate
                        plate_filename = f"plate_frame{frame_idx:06d}_{plate_count:04d}.jpg"
                        plate_path = output_path / plate_filename
                        cv2.imwrite(str(plate_path), plate_img)
                        plate_count += 1
                    
                    # Draw on frame if saving annotated video
                    if save_annotated:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"Plate {conf:.2f}"
                        cv2.putText(
                            frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                        )
            
            # Write annotated frame
            if writer:
                writer.write(frame)
            
            # Progress
            if frame_idx % (frame_skip * 10) == 0:
                progress = (frame_idx / total_frames) * 100
                print(f"Progress: {progress:.1f}% - Plates extracted: {plate_count}")
            
            frame_idx += 1
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        
        print(f"\nExtraction complete! Total plates extracted: {plate_count}")
        print(f"Saved to: {output_path}")
        
        return plate_count
