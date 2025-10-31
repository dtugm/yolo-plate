"""
Main inference script for license plate detection and OCR
"""

import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.inference.video_inference import VideoInference
from src.ocr.plate_ocr import PlateOCR


def parse_args():
    parser = argparse.ArgumentParser(description='License Plate Detection and OCR')
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['detect', 'ocr', 'full'],
        help='Mode: detect (extract plates), ocr (run OCR), full (both)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='runs/train/exp/weights/best.pt',
        help='Path to YOLO model'
    )
    
    parser.add_argument(
        '--video',
        type=str,
        help='Path to input video (for detect/full mode)'
    )
    
    parser.add_argument(
        '--plates-folder',
        type=str,
        default='output/plates',
        help='Folder containing cropped plates (for ocr mode) or output folder (for detect mode)'
    )
    
    parser.add_argument(
        '--ocr-output',
        type=str,
        default='output/ocr_results',
        help='Output folder for OCR results'
    )
    
    parser.add_argument(
        '--csv-output',
        type=str,
        default='output/plate_numbers.csv',
        help='CSV file for OCR results'
    )
    
    parser.add_argument(
        '--conf-threshold',
        type=float,
        default=0.25,
        help='Confidence threshold for detection'
    )
    
    parser.add_argument(
        '--frame-skip',
        type=int,
        default=5,
        help='Process every Nth frame'
    )
    
    parser.add_argument(
        '--save-annotated',
        action='store_true',
        help='Save annotated video'
    )
    
    parser.add_argument(
        '--ocr-confidence',
        type=float,
        default=0.5,
        help='Minimum OCR confidence threshold'
    )
    
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Disable GPU for OCR'
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("="*60)
    print("License Plate Detection and OCR System")
    print("="*60)
    
    # Mode: Detect plates from video
    if args.mode in ['detect', 'full']:
        if not args.video:
            print("Error: --video is required for detect/full mode")
            return
        
        print("\n[STEP 1] Detecting and extracting license plates...")
        print("-"*60)
        
        detector = VideoInference(
            model_path=args.model,
            conf_threshold=args.conf_threshold
        )
        
        num_plates = detector.extract_plates(
            video_path=args.video,
            output_folder=args.plates_folder,
            frame_skip=args.frame_skip,
            save_annotated=args.save_annotated
        )
        
        if num_plates == 0:
            print("No plates detected. Exiting.")
            return
    
    # Mode: Run OCR on extracted plates
    if args.mode in ['ocr', 'full']:
        print("\n[STEP 2] Running OCR on extracted plates...")
        print("-"*60)
        
        ocr = PlateOCR(
            languages=['en'],
            gpu=not args.no_gpu
        )
        
        results_df = ocr.process_batch(
            input_folder=args.plates_folder,
            output_folder=args.ocr_output,
            csv_output=args.csv_output,
            confidence_threshold=args.ocr_confidence
        )
        
        # Print summary
        print("\n" + "="*60)
        print("OCR SUMMARY")
        print("="*60)
        print(f"Total images processed: {len(results_df)}")
        print(f"Successfully recognized: {len(results_df[results_df['status'] == 'success'])}")
        print(f"Low confidence: {len(results_df[results_df['status'] == 'low_confidence'])}")
        print(f"\nAverage confidence: {results_df['confidence'].mean():.2f}")
        print(f"\nTop 10 detected plates:")
        print(results_df.nlargest(10, 'confidence')[['plate_number', 'confidence']])
        print("\n" + "="*60)


if __name__ == '__main__':
    main()
