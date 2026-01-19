import os
from typing import List, Dict, Any
from PIL import Image
import torch
from transformers import DetrImageProcessor, DetrForObjectDetection


class TableDetectionError(Exception):
    pass


class TableDetector:
    
    def __init__(self, model_name: str = "TahaDouaji/detr-doc-table-detection"):
        """
        Initialize the table detector with specified model.
        
        Args:
            model_name: Hugging Face model identifier
        """
        try:
            self.processor = DetrImageProcessor.from_pretrained(model_name)
            self.model = DetrForObjectDetection.from_pretrained(model_name)
            self.model.eval()
        except Exception as e:
            raise TableDetectionError(f"Failed to load model: {str(e)}")
    
    def detect(self, image_path: str, confidence_threshold: float = 0.9) -> List[Dict[str, Any]]:
        """
        Detect tables in a document image.
        
        Args:
            image_path: Path to the image file
            confidence_threshold: Minimum confidence score (0.0 to 1.0)
            
        Returns:
            List of detections with 'label', 'score', and 'box' keys
            
        Raises:
            FileNotFoundError: If image file doesn't exist
            TableDetectionError: For processing errors
        """
        # Validate file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        try:
           
            image = Image.open(image_path).convert("RGB")
            
            inputs = self.processor(images=image, return_tensors="pt")
            
           
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            target_sizes = torch.tensor([image.size[::-1]])  # [height, width]
            results = self.processor.post_process_object_detection(
                outputs, 
                target_sizes=target_sizes, 
                threshold=confidence_threshold
            )[0]
            
            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                detection = {
                    "label": self.model.config.id2label[label.item()],
                    "score": round(score.item(), 4),
                    "box": [round(coord, 2) for coord in box.tolist()]
                }
                detections.append(detection)
            
            return detections
            
        except Exception as e:
            raise TableDetectionError(f"Error processing image: {str(e)}")