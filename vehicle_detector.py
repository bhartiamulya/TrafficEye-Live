import cv2
import numpy as np
from ultralytics import YOLO
from config import Config
from datetime import datetime
import time


class VehicleDetector:
    """Vehicle detection and classification using YOLOv8"""
    
    def __init__(self, model_path=None):
        """Initialize the vehicle detector with YOLOv8 model"""
        self.model_path = model_path or Config.YOLO_MODEL
        print(f"Loading YOLO model: {self.model_path}")
        self.model = YOLO(self.model_path)
        
        self.vehicle_categories = Config.VEHICLE_CATEGORIES
        self.confidence_threshold = Config.CONFIDENCE_THRESHOLD
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.fps = 0
        self.last_time = time.time()
        
    def classify_vehicle(self, label):
        """Classify detected vehicle into small, medium, or large category"""
        label_lower = label.lower()
        
        for category, vehicle_types in self.vehicle_categories.items():
            if any(vtype in label_lower for vtype in vehicle_types):
                return category
        
        # Default classification for unknown vehicles
        if 'vehicle' in label_lower:
            return 'medium'
        
        return None
    
    def detect_vehicles(self, frame):
        """
        Detect vehicles in a frame and return categorized counts
        
        Returns:
            dict: Contains counts, density, annotated_frame, and detection details
        """
        self.frame_count += 1
        
        # Run YOLOv8 detection
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        
        # Initialize counts
        counts = {'small': 0, 'medium': 0, 'large': 0}
        detections = []
        
        # Process detections
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get class and confidence
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.model.names[cls]
                
                # Classify vehicle
                category = self.classify_vehicle(label)
                
                if category:
                    counts[category] += 1
                    self.total_detections += 1
                    
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    # Store detection info
                    detections.append({
                        'label': label,
                        'category': category,
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2]
                    })
                    
                    # Draw bounding box and label
                    color = self._get_category_color(category)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Add label with background
                    label_text = f"{label} ({category}): {conf:.2f}"
                    (text_width, text_height), _ = cv2.getTextSize(
                        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    )
                    cv2.rectangle(frame, (x1, y1 - text_height - 10), 
                                (x1 + text_width, y1), color, -1)
                    cv2.putText(frame, label_text, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Calculate traffic density
        total_vehicles = sum(counts.values())
        density = self._calculate_density(total_vehicles)
        
        # Calculate FPS
        current_time = time.time()
        self.fps = 1 / (current_time - self.last_time) if (current_time - self.last_time) > 0 else 0
        self.last_time = current_time
        
        # Add statistics overlay
        self._add_stats_overlay(frame, counts, total_vehicles, density)
        
        return {
            'counts': counts,
            'total': total_vehicles,
            'density': density,
            'annotated_frame': frame,
            'detections': detections,
            'timestamp': datetime.now().isoformat(),
            'fps': round(self.fps, 2)
        }
    
    def _calculate_density(self, total_vehicles):
        """Calculate traffic density level based on vehicle count"""
        if total_vehicles < Config.LOW_TRAFFIC_THRESHOLD:
            return "Low"
        elif total_vehicles < Config.MEDIUM_TRAFFIC_THRESHOLD:
            return "Medium"
        else:
            return "High"
    
    def _get_category_color(self, category):
        """Get color for vehicle category"""
        colors = {
            'small': (0, 255, 255),    # Yellow
            'medium': (255, 165, 0),   # Orange
            'large': (0, 0, 255)       # Red
        }
        return colors.get(category, (255, 255, 255))
    
    def _get_density_color(self, density):
        """Get color for traffic density"""
        colors = {
            'Low': (0, 255, 0),      # Green
            'Medium': (0, 165, 255), # Orange
            'High': (0, 0, 255)      # Red
        }
        return colors.get(density, (255, 255, 255))
    
    def _add_stats_overlay(self, frame, counts, total, density):
        """Add statistics overlay to the frame"""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Add text
        y_offset = 35
        cv2.putText(frame, "TrafficEye Live", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Small Vehicles: {counts['small']}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        y_offset += 25
        cv2.putText(frame, f"Medium Vehicles: {counts['medium']}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)
        
        y_offset += 25
        cv2.putText(frame, f"Large Vehicles: {counts['large']}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        y_offset += 30
        cv2.putText(frame, f"Total: {total}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 30
        density_color = self._get_density_color(density)
        cv2.putText(frame, f"Density: {density}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, density_color, 2)
        
        # Add FPS counter
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 120, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


class VideoStream:
    """Video stream handler for camera/video file input"""
    
    def __init__(self, source=None):
        """Initialize video stream"""
        self.source = source or Config.CAMERA_SOURCE
        self.cap = None
        self.is_running = False
        
    def start(self):
        """Start video capture"""
        print(f"Starting video stream from: {self.source}")
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video source: {self.source}")
        
        self.is_running = True
        
        # Get video properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        print(f"Video stream started: {self.width}x{self.height} @ {self.fps} FPS")
        
        return self
    
    def read(self):
        """Read a frame from the video stream"""
        if not self.is_running or self.cap is None:
            return None, None
        
        ret, frame = self.cap.read()
        
        if not ret:
            return False, None
        
        return True, frame
    
    def stop(self):
        """Stop video capture"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        print("Video stream stopped")
    
    def __enter__(self):
        return self.start()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


if __name__ == "__main__":
    """Test the vehicle detector"""
    print("Initializing TrafficEye Live Vehicle Detector...")
    
    detector = VehicleDetector()
    
    with VideoStream() as stream:
        print("Press 'q' to quit, 's' to save screenshot")
        
        frame_skip_counter = 0
        
        while True:
            ret, frame = stream.read()
            
            if not ret:
                print("End of video stream")
                break
            
            # Process every nth frame for performance
            if frame_skip_counter % Config.FRAME_SKIP == 0:
                result = detector.detect_vehicles(frame)
                display_frame = result['annotated_frame']
            else:
                display_frame = frame
            
            frame_skip_counter += 1
            
            # Display the frame
            cv2.imshow("TrafficEye Live - Vehicle Detection", display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, display_frame)
                print(f"Screenshot saved: {filename}")
    
    cv2.destroyAllWindows()
    print("Vehicle detector test completed")
