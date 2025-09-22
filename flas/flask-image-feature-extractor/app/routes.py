from flask import Blueprint, request, jsonify, render_template
import os
from app.utils.feature_extraction import process_images

main = Blueprint('main', __name__)

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        # Save the uploaded file to the Testing_data directory
        file_path = os.path.join('images/Testing_data', file.filename)
        file.save(file_path)

        # Process the images and extract features
        df_combined = process_images('images/Testing_data')

        # Convert DataFrame to JSON for response
        result = df_combined.to_json(orient='records')
        return jsonify({'data': result}), 200

    return jsonify({'error': 'File processing failed'}), 500