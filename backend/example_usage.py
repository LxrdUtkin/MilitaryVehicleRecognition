"""
Example usage of the Tank Identifier AI API

This script demonstrates how to use the API to identify tank types from images.
"""

import requests
import sys

API_URL = "http://localhost:8000"

def check_health():
    """Check if the API is running"""
    try:
        response = requests.get(f"{API_URL}/health")
        print("API Health Check:")
        print(response.json())
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to API. Make sure the backend server is running.")
        return False

def predict_tank(image_path):
    """Predict tank type from an image file"""
    try:
        with open(image_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(f"{API_URL}/predict", files=files)
        
        if response.status_code == 200:
            result = response.json()
            print("\n" + "="*50)
            print("Prediction Results:")
            print("="*50)
            print(f"Tank Type: {result['tank_type']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print("\nAll Probabilities:")
            for tank_type, prob in sorted(result['probabilities'].items(), 
                                         key=lambda x: x[1], reverse=True):
                print(f"  {tank_type}: {prob:.2%}")
            print("="*50)
            return result
        else:
            print(f"Error: {response.status_code}")
            print(response.json())
            return None
    except FileNotFoundError:
        print(f"Error: Image file not found: {image_path}")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python example_usage.py <image_path>")
        print("\nExample:")
        print("  python example_usage.py ../images/m1_abrams/m1_abrams_main.jpg")
        sys.exit(1)
    
    # Check API health
    if not check_health():
        sys.exit(1)
    
    # Make prediction
    image_path = sys.argv[1]
    predict_tank(image_path)

