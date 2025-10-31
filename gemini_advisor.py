"""
Gemini AI Traffic Advisor
Uses Google's Gemini AI for intelligent traffic recommendations
"""

import google.generativeai as genai
from datetime import datetime
import os


class GeminiTrafficAdvisor:
    """AI-powered traffic advisor using Gemini"""
    
    def __init__(self, api_key):
        """Initialize Gemini AI"""
        genai.configure(api_key=api_key)
        # Use Gemini 2.0 Flash (fast and free)
        self.model = genai.GenerativeModel('models/gemini-2.0-flash')
        
    def get_recommendations(self, counts, density, total, location="Traffic Junction"):
        """Get AI-powered traffic recommendations"""
        
        # Get current time context
        now = datetime.now()
        hour = now.hour
        day = now.strftime("%A")
        time_str = now.strftime("%I:%M %p")
        
        # Build prompt for Gemini
        prompt = f"""You are a traffic management AI assistant analyzing real-time traffic data.

Current Traffic Data:
- Location: {location}
- Time: {day}, {time_str}
- Small Vehicles (bikes/motorcycles): {counts['small']}
- Medium Vehicles (cars/autos): {counts['medium']}
- Large Vehicles (trucks/buses): {counts['large']}
- Total Vehicles: {total}
- Traffic Density: {density}

Provide traffic recommendations in this EXACT format:

SUMMARY: [One clear sentence about current traffic situation]

RECOMMENDATIONS:
- Bikes/Motorcycles: [Can go/Wait/Caution - brief reason]
- Cars: [Can go/Avoid/Expect delays - brief reason]
- Trucks/Buses: [Clear/Wait/Do not enter - brief reason]
- Overall: [General advice]

ALERTS: [Any critical warnings or none]

Keep it concise, practical, and actionable. Focus on safety and efficiency."""

        try:
            # Get response from Gemini
            response = self.model.generate_content(prompt)
            
            # Parse response
            text = response.text
            
            # Extract sections
            summary = self._extract_section(text, "SUMMARY:")
            recommendations = self._extract_recommendations(text)
            alerts = self._extract_alerts(text)
            
            return {
                'summary': summary,
                'recommendations': recommendations,
                'alerts': alerts,
                'raw_response': text,
                'source': 'gemini_ai'
            }
            
        except Exception as e:
            print(f"Gemini API error: {e}")
            return self._get_fallback_recommendations(counts, density, total)
    
    def _extract_section(self, text, marker):
        """Extract text after a marker"""
        try:
            if marker in text:
                start = text.index(marker) + len(marker)
                # Find next section or end
                end = len(text)
                for next_marker in ["RECOMMENDATIONS:", "ALERTS:", "\n\n"]:
                    if next_marker in text[start:]:
                        end = start + text[start:].index(next_marker)
                        break
                return text[start:end].strip()
            return "Analyzing traffic conditions..."
        except:
            return "Analyzing traffic conditions..."
    
    def _extract_recommendations(self, text):
        """Extract recommendation lines"""
        try:
            if "RECOMMENDATIONS:" in text:
                start = text.index("RECOMMENDATIONS:") + len("RECOMMENDATIONS:")
                end = text.index("ALERTS:") if "ALERTS:" in text else len(text)
                rec_text = text[start:end].strip()
                
                # Split into lines and clean
                lines = [line.strip() for line in rec_text.split('\n') if line.strip() and line.strip().startswith('-')]
                return lines if lines else ["Analyzing traffic patterns..."]
            return ["Analyzing traffic patterns..."]
        except:
            return ["Analyzing traffic patterns..."]
    
    def _extract_alerts(self, text):
        """Extract alert lines"""
        try:
            if "ALERTS:" in text:
                start = text.index("ALERTS:") + len("ALERTS:")
                alert_text = text[start:].strip()
                
                if alert_text.lower() in ['none', 'none.', '']:
                    return []
                
                # Split into lines
                lines = [line.strip() for line in alert_text.split('\n') if line.strip()]
                return lines if lines else []
            return []
        except:
            return []
    
    def _get_fallback_recommendations(self, counts, density, total):
        """Fallback recommendations if Gemini fails"""
        recommendations = []
        alerts = []
        
        # Simple rule-based fallback
        if density == "Low":
            summary = f"Light traffic with {total} vehicles. All routes clear."
            recommendations = [
                "- Bikes/Motorcycles: Clear to go - Light traffic",
                "- Cars: Smooth flow - Good time to travel",
                "- Trucks/Buses: Clear passage",
                "- Overall: Excellent conditions for all vehicles"
            ]
        elif density == "Medium":
            summary = f"Moderate traffic with {total} vehicles. Expect some delays."
            recommendations = [
                "- Bikes/Motorcycles: Proceed with caution",
                "- Cars: Moderate delays expected",
                "- Trucks/Buses: Consider alternate timing",
                "- Overall: Manageable but slower than usual"
            ]
        else:
            summary = f"Heavy traffic with {total} vehicles. Significant congestion."
            recommendations = [
                "- Bikes/Motorcycles: Heavy traffic - use caution",
                "- Cars: Avoid if possible - major delays",
                "- Trucks/Buses: Do not enter - severe congestion",
                "- Overall: Consider alternate routes"
            ]
            alerts = ["High vehicle density detected", "Consider using alternate routes"]
        
        if counts['large'] > 5:
            alerts.append(f"{counts['large']} large vehicles causing congestion")
        
        return {
            'summary': summary,
            'recommendations': recommendations,
            'alerts': alerts,
            'source': 'fallback'
        }


if __name__ == "__main__":
    """Test Gemini advisor"""
    print("Gemini Traffic Advisor Test")
    print("=" * 60)
    
    # Test data
    test_counts = {'small': 15, 'medium': 25, 'large': 8}
    test_density = "High"
    test_total = 48
    
    api_key = "YOUR_GEMINI_API_KEY"  # Replace with actual key
    
    if api_key == "YOUR_GEMINI_API_KEY":
        print("⚠️ Please add your Gemini API key to test")
        print("Get free key at: https://makersuite.google.com/app/apikey")
    else:
        advisor = GeminiTrafficAdvisor(api_key)
        result = advisor.get_recommendations(test_counts, test_density, test_total)
        
        print("\nSummary:")
        print(result['summary'])
        
        print("\nRecommendations:")
        for rec in result['recommendations']:
            print(rec)
        
        if result['alerts']:
            print("\nAlerts:")
            for alert in result['alerts']:
                print(alert)
