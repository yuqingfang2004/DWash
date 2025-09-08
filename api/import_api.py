from flask import request, jsonify
import os
import pandas as pd
import threading
from datetime import datetime
from werkzeug.utils import secure_filename
from database.connection import test_connection
from core.data_manager import data_manager_service

# 全局变量存储当前处理的文件信息和导入进度
current_file_info = {}

def update_progress(percentage=None, processed=None, total=None, batches=None, status=None):
    """更新导入进度"""
    data_manager_service.update_progress(
        percentage=percentage,
        processed_records=processed,
        total_records=total,
        completed_batches=batches,
        status=status
    )

def upload_file(upload_folder, max_content_length):
    """处理文件上传"""
    global current_file_info
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': '没有文件被上传'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        if file and file.filename.lower().endswith('.csv'):
            filename = secure_filename(file.filename)
            filepath = os.path.join(upload_folder, filename)
            
            # 保存文件
            try:
                file.save(filepath)
                print(f"文件已保存到: {filepath}")
            except Exception as e:
                return jsonify({'error': f'文件保存失败: {str(e)}'}), 500
            
            # 分析CSV文件
            try:
                file_info = data_manager_service.analyze_csv_file(filepath)
                file_info.update({
                    'filename': filename,
                    'filepath': filepath
                })
                current_file_info = file_info
                
                return jsonify({
                    'success': True,
                    **file_info
                })
                
            except Exception as e:
                # 如果读取失败，删除已上传的文件
                if os.path.exists(filepath):
                    os.remove(filepath)
                return jsonify({'error': f'读取CSV文件失败: {str(e)}'}), 400
        else:
            return jsonify({'error': '请上传CSV文件'}), 400
            
    except Exception as e:
        return jsonify({'error': f'上传失败: {str(e)}'}), 500

def import_data():
    """导入选定的列数据"""
    global current_file_info
    
    try:
        if not current_file_info:
            return jsonify({'error': '没有可用的文件信息'}), 400
        
        data = request.get_json()
        selected_columns = data.get('selected_columns', [])
        import_mode = data.get('import_mode', 'parallel')
        clear_existing = data.get('clear_existing', False)
        batch_size = data.get('batch_size', 2000)
        max_workers = data.get('max_workers', 4)
        
        if not selected_columns:
            return jsonify({'error': '请至少选择一列进行导入'}), 400
        
        # 验证参数
        if import_mode == 'parallel':
            if not (100 <= batch_size <= 10000):
                return jsonify({'error': '批次大小应在100-10000之间'}), 400
            if not (1 <= max_workers <= 16):
                return jsonify({'error': '工作线程数应在1-16之间'}), 400
        
        # 测试IoTDB连接
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        session.close()
        
        # 如果需要清除已有数据
        if clear_existing:
            data_manager_service.delete_data("storage_group")
        
        # 创建时间序列
        data_manager_service.create_timeseries_for_columns(
            current_file_info['filepath'], 
            selected_columns
        )
        
        # 导入数据
        use_parallel = (import_mode == 'parallel')
        total_imported, total_records = data_manager_service.import_csv_data(
            current_file_info['filepath'],
            selected_columns,
            use_parallel=use_parallel,
            batch_size=batch_size,
            max_workers=max_workers
        )
        
        return jsonify({
            'success': True,
            'message': f'数据导入完成！共导入 {total_imported}/{total_records} 条记录',
            'imported_count': total_imported,
            'total_count': total_records,
            'selected_columns': selected_columns
        })
        
    except Exception as e:
        return jsonify({'error': f'导入失败: {str(e)}'}), 500

def get_import_progress():
    """获取导入进度"""
    progress = data_manager_service.get_progress()
    return jsonify({
        'success': True,
        'progress': progress
    })

def get_file_info():
    """获取当前文件信息"""
    global current_file_info
    if current_file_info:
        return jsonify({
            'success': True,
            'file_info': current_file_info
        })
    else:
        return jsonify({'success': False, 'message': '没有文件信息'}), 400

def test_db_connection():
    """测试数据库连接"""
    session = test_connection()
    if session:
        session.close()
        return jsonify({'success': True, 'message': 'IoTDB连接正常'})
    else:
        return jsonify({'success': False, 'message': 'IoTDB连接失败'}), 500

# def verify_data():
#     """验证数据导入"""
#     try:
#         session = test_connection()
#         if session is None:
#             return jsonify({'error': 'IoTDB连接失败'}), 500
        
#         try:
#             from database.operations import IoTDBOperations
#             from utils.data_utils import convert_to_json_serializable, parse_device_value
            
#             db_ops = IoTDBOperations()
            
#             # ...existing verification logic...
            
#             return jsonify({
#                 'success': True,
#                 'verification': {'message': '数据验证功能需要进一步实现'}
#             })
            
#         except Exception as e:
#             print(f"验证数据异常: {e}")
#             return jsonify({'error': f'验证数据失败: {str(e)}'}), 500
#         finally:
#             session.close()
            
#     except Exception as e:
#         return jsonify({'error': f'验证失败: {str(e)}'}), 500
