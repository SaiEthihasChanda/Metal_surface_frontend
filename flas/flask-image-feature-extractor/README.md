# Flask Image Feature Extractor

This project is a Flask web application that allows users to upload images and extract features using YOLO and GLCM methods. The extracted features can be used for various image analysis tasks.

## Project Structure

```
flask-image-feature-extractor
├── app
│   ├── __init__.py          # Initializes the Flask application and sets up configurations
│   ├── routes.py            # Defines the routes for uploading and processing images
│   ├── static               # Directory for static files (CSS, JavaScript, images)
│   ├── templates            # Directory for HTML templates
│   │   └── index.html       # Main page template with image upload form
│   └── utils                # Directory for utility functions
│       ├── feature_extraction.py  # Functions for feature extraction using YOLO and GLCM
│       └── image_processing.py    # Functions for image processing tasks
├── images                   # Directory containing images for processing
│   └── Testing_data         # Subdirectory for test images
├── requirements.txt         # Lists project dependencies
├── run.py                   # Entry point for running the Flask application
└── README.md                # Documentation for the project
```

## Setup Instructions

1. **Clone the repository:**
   ```
   git clone <repository-url>
   cd flask-image-feature-extractor
   ```

2. **Create a virtual environment:**
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the required packages:**
   ```
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```
   python run.py
   ```

5. **Access the application:**
   Open your web browser and go to `http://127.0.0.1:5000` to access the image feature extractor.

## Usage

- Use the upload form on the main page to select and upload images.
- The application will process the images and extract features using the specified methods.
- Results will be displayed on the same page after processing.

## Dependencies

- Flask
- OpenCV
- NumPy
- PyTorch
- scikit-image
- tqdm
- ultralytics

## License

This project is licensed under the MIT License. See the LICENSE file for details.