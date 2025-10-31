import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Configuration class for TrafficEye Live application"""
    
    # Gemini AI API Configuration
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
    
    # Camera Configuration
    CAMERA_SOURCE = os.getenv('CAMERA_SOURCE', '0')
    # Convert to int if it's a webcam index
    try:
        CAMERA_SOURCE = int(CAMERA_SOURCE)
    except ValueError:
        pass  # Keep as string for file paths or RTSP URLs
    
    CAMERA_LATITUDE = float(os.getenv('CAMERA_LATITUDE', '12.9716'))
    CAMERA_LONGITUDE = float(os.getenv('CAMERA_LONGITUDE', '77.5946'))
    CAMERA_LOCATION_NAME = os.getenv('CAMERA_LOCATION_NAME', 'Traffic Junction')
    
    # Traffic Density Thresholds
    LOW_TRAFFIC_THRESHOLD = int(os.getenv('LOW_TRAFFIC_THRESHOLD', '10'))
    MEDIUM_TRAFFIC_THRESHOLD = int(os.getenv('MEDIUM_TRAFFIC_THRESHOLD', '25'))
    
    # Model Configuration
    YOLO_MODEL = os.getenv('YOLO_MODEL', 'yolov8n.pt')
    
    # Server Configuration
    FLASK_PORT = int(os.getenv('FLASK_PORT', '5000'))
    STREAMLIT_PORT = int(os.getenv('STREAMLIT_PORT', '8501'))
    
    # Firebase Configuration (Optional)
    FIREBASE_CREDENTIALS_PATH = os.getenv('FIREBASE_CREDENTIALS_PATH', '')
    FIREBASE_DATABASE_URL = os.getenv('FIREBASE_DATABASE_URL', '')
    
    # MongoDB Configuration (Optional)
    MONGODB_URI = os.getenv('MONGODB_URI', 'mongodb://localhost:27017/')
    MONGODB_DATABASE = os.getenv('MONGODB_DATABASE', 'trafficeye')
    
    # Vehicle Classification
    VEHICLE_CATEGORIES = {
        'small': ['motorcycle', 'bicycle', 'motorbike'],
        'medium': ['car', 'auto', 'jeep'],
        'large': ['truck', 'bus', 'lorry']
    }
    
    # Detection Confidence Threshold
    CONFIDENCE_THRESHOLD = 0.5
    
    # Frame Processing
    FRAME_SKIP = 2  # Process every nth frame for performance
    MAX_FPS = 30
