# TrafficEye Live - Smart Traffic Analyzer

Real-time traffic monitoring and analysis system using YOLOv8 object detection and Google Gemini AI.

## Features

- **Real-time Vehicle Detection**: YOLOv8-powered detection of cars, bikes, trucks, and buses
- **AI-Powered Recommendations**: Google Gemini AI provides intelligent traffic advice
- **Interactive Chatbot**: Ask questions about traffic conditions and get AI responses
- **Traffic Statistics**: Live vehicle counts, density analysis, and FPS monitoring
- **Video Analysis**: Supports video files, webcam, or RTSP streams

## Technology Stack

- **Backend**: Flask, Flask-SocketIO
- **Computer Vision**: YOLOv8 (Ultralytics), OpenCV
- **AI**: Google Gemini API
- **Frontend**: HTML5, JavaScript, Socket.IO
- **Real-time Communication**: WebSockets

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd TrafficEyeLive
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure environment variables**
Create a `.env` file with:
```env
GEMINI_API_KEY=your_gemini_api_key_here
CAMERA_SOURCE=0  # 0 for webcam, or path to video file
CAMERA_LOCATION_NAME=Your Location Name
```

4. **Get Gemini API Key** (Free)
- Visit: https://makersuite.google.com/app/apikey
- Create an API key
- Add to `.env` file

## Usage

1. **Start the application**
```bash
python app_simple.py
```

2. **Access the web interface**
```
http://localhost:5000
```

3. **Features**
- View live traffic video with vehicle detection overlays
- Monitor real-time vehicle counts and traffic density
- Get AI-powered traffic recommendations
- Ask the chatbot questions about traffic conditions

## Configuration

Edit `.env` file to customize:

- `GEMINI_API_KEY`: Your Google Gemini API key
- `CAMERA_SOURCE`: Video source (0 for webcam, file path, or RTSP URL)
- `CAMERA_LOCATION_NAME`: Display name for your location
- `LOW_TRAFFIC_THRESHOLD`: Vehicle count for low traffic (default: 10)
- `MEDIUM_TRAFFIC_THRESHOLD`: Vehicle count for medium traffic (default: 25)

## Project Structure

```
TrafficEyeLive/
├── app_simple.py           # Main Flask application
├── vehicle_detector.py     # YOLOv8 vehicle detection
├── gemini_advisor.py       # Gemini AI integration
├── config.py              # Configuration management
├── templates/
│   └── index_simple.html  # Web interface
├── static/
│   └── background.jpg     # Background image
├── requirements.txt       # Python dependencies
└── .env                   # Environment variables
```

## Requirements

- Python 3.8+
- Webcam or video file
- Internet connection (for Gemini AI)
- 4GB+ RAM recommended

## License

See LICENSE file for details.

## Acknowledgments

- YOLOv8 by Ultralytics
- Google Gemini AI
- OpenCV community
