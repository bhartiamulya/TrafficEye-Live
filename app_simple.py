from flask import Flask, render_template, Response, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import cv2
import threading
import time
from datetime import datetime
from vehicle_detector import VehicleDetector, VideoStream
from gemini_advisor import GeminiTrafficAdvisor
from config import Config

app = Flask(__name__)
app.config['SECRET_KEY'] = 'trafficeye-secret-key-2024'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables
detector = None
video_stream = None
gemini_advisor = None

# Initialize Gemini if API key available
if Config.GEMINI_API_KEY and Config.GEMINI_API_KEY != 'your_gemini_api_key_here':
    try:
        gemini_advisor = GeminiTrafficAdvisor(Config.GEMINI_API_KEY)
        print("✅ Gemini AI Advisor initialized")
    except Exception as e:
        print(f"⚠️ Gemini initialization failed: {e}")
        gemini_advisor = None
else:
    print("⚠️ No Gemini API key - Using basic recommendations")

current_traffic_data = {
    'counts': {'small': 0, 'medium': 0, 'large': 0},
    'total': 0,
    'density': 'Low',
    'timestamp': datetime.now().isoformat(),
    'recommendations': [],
    'alerts': [],
    'summary': 'Initializing traffic analysis...'
}
processing_lock = threading.Lock()


def initialize_detector():
    """Initialize the vehicle detector and video stream"""
    global detector, video_stream
    
    if detector is None:
        print("Initializing YOLOv8 vehicle detector...")
        detector = VehicleDetector()
    
    if video_stream is None:
        print(f"Initializing video stream from: {Config.CAMERA_SOURCE}")
        video_stream = VideoStream()
        video_stream.start()


def generate_frames():
    """Generate video frames with vehicle detection"""
    global current_traffic_data
    
    initialize_detector()
    
    frame_skip_counter = 0
    last_gemini_call = 0
    gemini_interval = 10  # Call Gemini every 10 seconds to save API calls
    
    while True:
        ret, frame = video_stream.read()
        
        if not ret:
            print("Video ended, looping...")
            video_stream.stop()
            time.sleep(0.1)
            video_stream.start()
            time.sleep(0.1)
            continue
        
        # Process every nth frame for performance
        if frame_skip_counter % Config.FRAME_SKIP == 0:
            with processing_lock:
                result = detector.detect_vehicles(frame)
                annotated_frame = result['annotated_frame']
                
                # Call Gemini AI for recommendations (every 10 seconds)
                current_time = time.time()
                if gemini_advisor and (current_time - last_gemini_call) >= gemini_interval:
                    try:
                        advice = gemini_advisor.get_recommendations(
                            result['counts'],
                            result['density'],
                            result['total'],
                            Config.CAMERA_LOCATION_NAME
                        )
                        last_gemini_call = current_time
                    except Exception as e:
                        print(f"Gemini error: {e}")
                        advice = {
                            'summary': f"{result['total']} vehicles detected. Density: {result['density']}",
                            'recommendations': ["Analyzing traffic..."],
                            'alerts': []
                        }
                else:
                    # Use cached recommendations
                    advice = {
                        'summary': current_traffic_data.get('summary', 'Analyzing...'),
                        'recommendations': current_traffic_data.get('recommendations', []),
                        'alerts': current_traffic_data.get('alerts', [])
                    }
                
                # Update current traffic data
                current_traffic_data = {
                    'counts': result['counts'],
                    'total': result['total'],
                    'density': result['density'],
                    'timestamp': result['timestamp'],
                    'fps': result['fps'],
                    'recommendations': advice['recommendations'],
                    'alerts': advice['alerts'],
                    'summary': advice['summary'],
                    'using_gemini': gemini_advisor is not None
                }
                
                # Emit real-time data via WebSocket
                socketio.emit('traffic_update', current_traffic_data)
        else:
            annotated_frame = frame
        
        frame_skip_counter += 1
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/')
def index():
    """Render the main page"""
    return render_template('index_simple.html')


@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/traffic_data')
def get_traffic_data():
    """Get current traffic data as JSON"""
    with processing_lock:
        return jsonify(current_traffic_data)


@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    print('Client connected')
    emit('traffic_update', current_traffic_data)


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')


@socketio.on('request_update')
def handle_request_update():
    """Handle request for traffic data update"""
    with processing_lock:
        emit('traffic_update', current_traffic_data)


@socketio.on('chat_message')
def handle_chat_message(data):
    """Handle chat messages from users"""
    user_message = data.get('message', '')
    
    if not gemini_advisor:
        emit('chat_response', {
            'response': 'AI chatbot not available. Please add Gemini API key.',
            'timestamp': datetime.now().isoformat()
        })
        return
    
    try:
        # Get current traffic context
        with processing_lock:
            traffic_context = current_traffic_data.copy()
        
        # Build context-aware prompt
        prompt = f"""You are a traffic assistant helping users make travel decisions.

Current Traffic Situation:
- Location: {Config.CAMERA_LOCATION_NAME}
- Small Vehicles (bikes): {traffic_context['counts']['small']}
- Medium Vehicles (cars): {traffic_context['counts']['medium']}
- Large Vehicles (trucks): {traffic_context['counts']['large']}
- Total Vehicles: {traffic_context['total']}
- Traffic Density: {traffic_context['density']}

User Question: {user_message}

Provide a helpful, concise answer (2-3 sentences max) based on current traffic conditions. Be practical and safety-focused."""

        print(f"Sending to Gemini: {user_message}")
        response = gemini_advisor.model.generate_content(prompt)
        print(f"Gemini response: {response.text}")
        
        emit('chat_response', {
            'response': response.text,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        error_msg = str(e)
        print(f"Chat error: {error_msg}")
        
        # Provide fallback response
        if traffic_context['density'] == 'Low':
            fallback = f"Based on current LOW traffic ({traffic_context['total']} vehicles), all routes are clear. Ambulance can reach in good time. Bikes are fastest option."
        elif traffic_context['density'] == 'Medium':
            fallback = f"Current MODERATE traffic ({traffic_context['total']} vehicles). Ambulance should use siren. Bikes can navigate better than cars."
        else:
            fallback = f"HEAVY traffic detected ({traffic_context['total']} vehicles). Ambulance may face delays. Bikes recommended for faster travel."
        
        emit('chat_response', {
            'response': fallback,
            'timestamp': datetime.now().isoformat()
        })


def cleanup():
    """Cleanup resources on shutdown"""
    global video_stream
    if video_stream:
        video_stream.stop()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        print("=" * 60)
        print("TrafficEye Live - AI-Powered Traffic Analyzer")
        print("=" * 60)
        print(f"Video Source: {Config.CAMERA_SOURCE}")
        print(f"AI Advisor: {'Gemini AI ✅' if gemini_advisor else 'Basic Rules ⚠️'}")
        print("=" * 60)
        print(f"\nAccess: http://localhost:{Config.FLASK_PORT}")
        print("Press Ctrl+C to stop\n")
        
        socketio.run(app, 
                    host='0.0.0.0', 
                    port=Config.FLASK_PORT, 
                    debug=False,
                    allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        print("\nShutting down...")
        cleanup()
    except Exception as e:
        print(f"Error: {e}")
        cleanup()
