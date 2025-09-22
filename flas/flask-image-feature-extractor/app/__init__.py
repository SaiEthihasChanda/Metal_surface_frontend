from flask import Flask

def create_app():
    app = Flask(__name__)
    
    # Load configuration
    app.config['UPLOAD_FOLDER'] = 'images/Testing_data'
    
    # Register blueprints
    from .routes import main as main_blueprint
    app.register_blueprint(main_blueprint)

    return app