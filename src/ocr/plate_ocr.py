"""
License Plate OCR Module
Handles text extraction from cropped plate images
"""

import os
import cv2
import easyocr
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
import re


class PlateOCR:
    """OCR processor for license plates"""
    
    def __init__(self, languages=['en'], gpu=True):
        """
        Initialize OCR reader
        
        Args:
            languages: List of languages for OCR (default: ['en'])
            gpu: Use GPU if available (default: True)
        """
        print("Initializing OCR reader...")
        self.reader = easyocr.Reader(languages, gpu=gpu)
        print("OCR reader initialized successfully!")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to reduce noise while keeping edges sharp
        denoised = cv2.bilateralFilter(gray, 11, 17, 17)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            denoised, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 
            11, 2
        )
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        return morph
    
    def clean_plate_text(self, text: str) -> str:
        """
        Clean and format plate text
        
        Args:
            text: Raw OCR text
            
        Returns:
            Cleaned plate text
        """
        # Remove special characters and spaces
        text = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Common OCR mistakes correction
        replacements = {
            'O': '0',  # Letter O to number 0
            'I': '1',  # Letter I to number 1
            'S': '5',  # Letter S to number 5 (context-dependent)
            'B': '8',  # Letter B to number 8 (context-dependent)
        }
        
        # Apply replacements (you can customize based on your plate format)
        # For now, we'll keep it simple
        
        return text
    
    def extract_text(self, image: np.ndarray, preprocess: bool = True) -> Tuple[str, float]:
        """
        Extract text from license plate image
        
        Args:
            image: Input image (BGR format)
            preprocess: Apply preprocessing (default: True)
            
        Returns:
            Tuple of (extracted_text, confidence)
        """
        if preprocess:
            processed = self.preprocess_image(image)
            # Convert back to BGR for EasyOCR
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        else:
            processed = image
        
        # Perform OCR
        results = self.reader.readtext(processed)
        
        if not results:
            return "", 0.0
        
        # Get the result with highest confidence
        best_result = max(results, key=lambda x: x[2])
        text = best_result[1]
        confidence = best_result[2]
        
        # Clean the text
        cleaned_text = self.clean_plate_text(text)
        
        return cleaned_text, confidence
    
    def process_batch(
        self, 
        input_folder: str, 
        output_folder: str,
        csv_output: str = None,
        confidence_threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Process batch of plate images
        
        Args:
            input_folder: Folder containing cropped plate images
            output_folder: Folder to save renamed images
            csv_output: Path to save CSV results (optional)
            confidence_threshold: Minimum confidence to accept result
            
        Returns:
            DataFrame with results
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = []
        image_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.png'))
        
        print(f"\nProcessing {len(image_files)} images...")
        
        for idx, img_file in enumerate(image_files, 1):
            # Read image
            image = cv2.imread(str(img_file))
            
            if image is None:
                print(f"Warning: Could not read {img_file}")
                continue
            
            # Extract text
            plate_text, confidence = self.extract_text(image)
            
            # Prepare result
            result = {
                'original_filename': img_file.name,
                'plate_number': plate_text if confidence >= confidence_threshold else 'UNKNOWN',
                'confidence': confidence,
                'status': 'success' if confidence >= confidence_threshold else 'low_confidence'
            }
            
            results.append(result)
            
            # Save image with plate number as filename
            if plate_text and confidence >= confidence_threshold:
                output_filename = f"{plate_text}_{idx}.jpg"
            else:
                output_filename = f"UNKNOWN_{idx}.jpg"
            
            output_file = output_path / output_filename
            cv2.imwrite(str(output_file), image)
            
            # Print progress
            print(f"[{idx}/{len(image_files)}] {img_file.name} -> {plate_text} (conf: {confidence:.2f})")
        
        # Create DataFrame
        df = pd.DataFrame(results)
        
        # Save to CSV if specified
        if csv_output:
            df.to_csv(csv_output, index=False)
            print(f"\nResults saved to: {csv_output}")
        
        return df
    
    def visualize_result(self, image: np.ndarray, text: str, confidence: float) -> np.ndarray:
        """
        Draw OCR result on image
        
        Args:
            image: Input image
            text: Detected text
            confidence: Confidence score
            
        Returns:
            Image with text overlay
        """
        result_img = image.copy()
        h, w = result_img.shape[:2]
        
        # Draw background rectangle
        cv2.rectangle(result_img, (0, 0), (w, 40), (0, 0, 0), -1)
        
        # Draw text
        label = f"{text} ({confidence:.2f})"
        cv2.putText(
            result_img, label, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )
        
        return result_img
