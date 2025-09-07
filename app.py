import os
from flask import Flask, render_template

# 导入配置
from config.settings import config, Config

# 导入API模块
from api.import_api import (
    upload_file, import_data, get_import_progress, 
    get_file_info, test_db_connection, verify_data
)
from api.device_api import (
    get_devices, get_device_data, get_sliding_window_data, get_time_range
)
from api.anomaly_api import (
    analyze_data_characteristics_route, detect_anomalies,
    start_full_sequence_detection, get_detection_progress,
    get_detection_results_window, get_detection_statistics
)
from api.cleaning_api import (
    start_data_cleaning, get_cleaning_progress,
    get_cleaning_comparison, get_cleaning_statistics
)

def create_app(config_name=None):
    """应用工厂函数"""
    app = Flask(__name__)
    
    # 配置应用
    config_name = config_name or os.environ.get('FLASK_CONFIG') or 'default'
    app.config.from_object(config[config_name])
    config[config_name].init_app(app)
    
    # 页面路由
    @app.route('/')
    def index():
        return render_template('index.html')

    @app.route('/visualization')
    def visualization():
        return render_template('visualization.html')

    @app.route('/anomaly_detection')
    def anomaly_detection():
        return render_template('anomaly_detection.html')

    @app.route('/data_cleaning')
    def data_cleaning():
        return render_template('data_cleaning.html')

    # 数据导入API路由
    @app.route('/upload', methods=['POST'])
    def upload():
        return upload_file(app.config['UPLOAD_FOLDER'], app.config['MAX_CONTENT_LENGTH'])

    @app.route('/import_data', methods=['POST'])
    def import_data_route():
        return import_data()

    @app.route('/import_progress', methods=['GET'])
    def import_progress():
        return get_import_progress()

    @app.route('/get_file_info', methods=['GET'])
    def file_info():
        return get_file_info()

    @app.route('/test_connection', methods=['GET'])
    def test_connection():
        return test_db_connection()

    @app.route('/verify_data', methods=['GET'])
    def verify():
        return verify_data()

    # 设备数据API路由
    @app.route('/get_devices', methods=['GET'])
    def devices():
        return get_devices()

    @app.route('/get_device_data', methods=['POST'])
    def device_data():
        return get_device_data()

    @app.route('/get_sliding_window_data', methods=['POST'])
    def sliding_window_data():
        return get_sliding_window_data()

    @app.route('/get_time_range', methods=['GET'])
    def time_range():
        return get_time_range()

    # 异常检测API路由
    @app.route('/analyze_data_characteristics', methods=['POST'])
    def analyze_characteristics():
        return analyze_data_characteristics_route()

    @app.route('/detect_anomalies', methods=['POST'])
    def detect():
        return detect_anomalies()

    @app.route('/start_full_sequence_detection', methods=['POST'])
    def start_detection():
        return start_full_sequence_detection()

    @app.route('/get_detection_progress', methods=['GET'])
    def detection_progress():
        return get_detection_progress()

    @app.route('/get_detection_results_window', methods=['POST'])
    def detection_results():
        return get_detection_results_window()

    @app.route('/get_detection_statistics', methods=['POST'])
    def detection_statistics():
        return get_detection_statistics()

    # 数据清洗API路由
    @app.route('/start_data_cleaning', methods=['POST'])
    def start_cleaning():
        return start_data_cleaning()

    @app.route('/get_cleaning_progress', methods=['GET'])
    def cleaning_progress():
        return get_cleaning_progress()

    @app.route('/get_cleaning_comparison', methods=['POST'])
    def cleaning_comparison():
        return get_cleaning_comparison()

    @app.route('/get_cleaning_statistics', methods=['POST'])
    def cleaning_statistics():
        return get_cleaning_statistics()

    # 错误处理
    @app.errorhandler(413)
    def too_large(e):
        from flask import jsonify
        return jsonify({'error': '文件太大，请上传小于100MB的文件'}), 413

    return app

# 创建应用实例
app = create_app()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
