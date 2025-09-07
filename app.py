from flask import Flask, render_template
import os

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

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = '/home/yu/BigData2025/Demo/uploads' # 上传文件目录
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 文件最大限制100MB
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0  # 禁用缓存

# 确保上传目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 页面路由
@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/visualization')
def visualization():
    """数据可视化页面"""
    return render_template('visualization.html')

@app.route('/anomaly_detection')
def anomaly_detection_page():
    """异常检测页面"""
    return render_template('anomaly_detection.html')

@app.route('/data_cleaning')
def data_cleaning_page():
    """数据清洗页面"""
    return render_template('data_cleaning.html')

# 错误处理
@app.errorhandler(413)
def too_large(e):
    """处理文件过大错误"""
    from flask import jsonify
    return jsonify({'error': '文件太大，请上传小于100MB的文件'}), 413

# 导入相关API路由
@app.route('/upload', methods=['POST'])
def upload_file_route():
    return upload_file(app.config['UPLOAD_FOLDER'], app.config['MAX_CONTENT_LENGTH'])

@app.route('/import_data', methods=['POST'])
def import_data_route():
    return import_data()

@app.route('/import_progress')
def get_import_progress_route():
    return get_import_progress()

@app.route('/get_file_info')
def get_file_info_route():
    return get_file_info()

@app.route('/test_connection')
def test_connection_route():
    return test_db_connection()

@app.route('/verify_data')
def verify_data_route():
    return verify_data()

# 设备相关API路由
@app.route('/get_devices')
def get_devices_route():
    return get_devices()

@app.route('/get_device_data', methods=['POST'])
def get_device_data_route():
    return get_device_data()

@app.route('/get_sliding_window_data', methods=['POST'])
def get_sliding_window_data_route():
    return get_sliding_window_data()

@app.route('/get_time_range')
def get_time_range_route():
    return get_time_range()

# 异常检测相关API路由
@app.route('/analyze_data_characteristics', methods=['POST'])
def analyze_data_characteristics_api():
    return analyze_data_characteristics_route()

@app.route('/detect_anomalies', methods=['POST'])
def detect_anomalies_route():
    return detect_anomalies()

@app.route('/start_full_sequence_detection', methods=['POST'])
def start_full_sequence_detection_route():
    return start_full_sequence_detection()

@app.route('/get_detection_progress')
def get_detection_progress_route():
    return get_detection_progress()

@app.route('/get_detection_results_window', methods=['POST'])
def get_detection_results_window_route():
    return get_detection_results_window()

@app.route('/get_detection_statistics', methods=['POST'])
def get_detection_statistics_route():
    return get_detection_statistics()

# 数据清洗相关API路由
@app.route('/start_data_cleaning', methods=['POST'])
def start_data_cleaning_route():
    return start_data_cleaning()

@app.route('/get_cleaning_progress')
def get_cleaning_progress_route():
    return get_cleaning_progress()

@app.route('/get_cleaning_comparison', methods=['POST'])
def get_cleaning_comparison_route():
    return get_cleaning_comparison()

@app.route('/get_cleaning_statistics', methods=['POST'])
def get_cleaning_statistics_route():
    return get_cleaning_statistics()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
