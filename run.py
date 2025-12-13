"""
Cryptocurrency Price Predictor Web Application
Run this file to start the web server
"""

import os
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    os.system("pip install -r requirements.txt")

def run_app():
    """Run the Flask application"""
    print("Starting Cryptocurrency Price Predictor...")
    print("Open your browser and go to: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    
    from app import app
    app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == "__main__":
    # Check if requirements are installed
    try:
        import flask
        import tensorflow
        import yfinance
    except ImportError:
        print("Installing missing dependencies...")
        install_requirements()
    
    # Run the application
    run_app()
