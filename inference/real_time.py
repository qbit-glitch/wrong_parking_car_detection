"""Real-time inference module for video streams."""

import cv2
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple
import time
import argparse
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from inference.detector import Detector
from inference.visualize import draw_boxes, highlight_wrong_parking, draw_fps
from utils.preprocessing import get_preprocessing_transform
from utils.config import load_config


class RealTimeDetector:
    """
    Real-time detector for video streams.
    """
    
    def __init__(
        self,
        detector: Detector,
        input_source: Union[int, str, Path] = 0,
        output_path: Optional[Union[str, Path]] = None,
        show_display: bool = True,
        highlight_wrong: bool = True,
        class_names: Optional[list] = None
    ):
        """
        Initialize real-time detector.
        
        Args:
            detector: Detector instance
            input_source: Input source (camera index, video file path, or RTSP URL)
            output_path: Optional path to save output video
            show_display: Whether to show display window
            highlight_wrong: Whether to highlight wrong parking
            class_names: List of class names
        """
        self.detector = detector
        self.input_source = input_source
        self.output_path = output_path
        self.show_display = show_display
        self.highlight_wrong = highlight_wrong
        self.class_names = class_names or ['Background', 'Wrongly Parked', 'Vehicle']
        
        # Initialize video capture
        self.cap = cv2.VideoCapture(input_source)
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video source: {input_source}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize video writer if output path is provided
        self.writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                self.fps if self.fps > 0 else 30.0,
                (self.width, self.height)
            )
        
        # Preprocessing transform
        self.transform = get_preprocessing_transform(
            image_size=(self.height, self.width),
            normalize=True
        )
        
        # FPS tracking
        self.fps_history = []
        self.frame_count = 0
        self.start_time = time.time()
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame.
        
        Args:
            frame: Input frame (H, W, C) in BGR format
            
        Returns:
            Processed frame with detections
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        frame_tensor = self.transform(frame_rgb)
        frame_tensor = frame_tensor.unsqueeze(0)  # Add batch dimension
        
        # Predict
        predictions = self.detector.predict(frame_tensor)
        detection = predictions[0] if len(predictions) > 0 else {
            'boxes': torch.zeros((0, 4)),
            'labels': torch.zeros((0,), dtype=torch.long),
            'scores': torch.zeros((0,))
        }
        
        # Visualize
        if self.highlight_wrong:
            result_frame = highlight_wrong_parking(
                frame,
                detection['boxes'],
                detection['labels'],
                detection['scores']
            )
        else:
            result_frame = draw_boxes(
                frame,
                detection['boxes'],
                detection['labels'],
                detection['scores'],
                self.class_names
            )
        
        # Calculate FPS
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        if elapsed_time > 0:
            current_fps = self.frame_count / elapsed_time
            self.fps_history.append(current_fps)
            if len(self.fps_history) > 30:  # Keep last 30 FPS values
                self.fps_history.pop(0)
            
            avg_fps = sum(self.fps_history) / len(self.fps_history)
            result_frame = draw_fps(result_frame, avg_fps)
        
        return result_frame
    
    def run(self) -> None:
        """Run real-time detection."""
        print("Starting real-time detection...")
        print("Press 'q' to quit")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Write to output video if specified
                if self.writer:
                    self.writer.write(processed_frame)
                
                # Display frame
                if self.show_display:
                    cv2.imshow('Wrong Parking Detection', processed_frame)
                    
                    # Check for quit
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        
        except KeyboardInterrupt:
            print("\nStopping detection...")
        
        finally:
            # Cleanup
            self.cap.release()
            if self.writer:
                self.writer.release()
            if self.show_display:
                cv2.destroyAllWindows()
            
            # Print statistics
            if len(self.fps_history) > 0:
                avg_fps = sum(self.fps_history) / len(self.fps_history)
                print(f"\nAverage FPS: {avg_fps:.2f}")
                print(f"Total frames processed: {self.frame_count}")


def main():
    parser = argparse.ArgumentParser(description='Real-time wrong parking vehicle detection')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--model-type', type=str, choices=['yolo', 'faster_rcnn', 'retinanet', 'efficientdet'],
                       required=True, help='Type of model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, default='0', help='Input source (camera index, video file, or RTSP URL)')
    parser.add_argument('--output', type=str, default=None, help='Output video path (optional)')
    parser.add_argument('--no-display', action='store_true', help='Disable display window')
    parser.add_argument('--no-highlight', action='store_true', help='Disable wrong parking highlight')
    parser.add_argument('--confidence-threshold', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to run inference on')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config = dict(config)
    
    # Parse input source
    if args.input.isdigit():
        input_source = int(args.input)
    else:
        input_source = args.input
    
    # Create detector
    detector = Detector(
        model_type=args.model_type,
        checkpoint_path=args.checkpoint,
        config=config,
        device=torch.device(args.device),
        confidence_threshold=args.confidence_threshold
    )
    
    # Create real-time detector
    real_time_detector = RealTimeDetector(
        detector=detector,
        input_source=input_source,
        output_path=args.output,
        show_display=not args.no_display,
        highlight_wrong=not args.no_highlight
    )
    
    # Run detection
    real_time_detector.run()


if __name__ == '__main__':
    main()

