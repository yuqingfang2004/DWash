from flask import request, jsonify
import os
import pandas as pd
import threading
from datetime import datetime
from werkzeug.utils import secure_filename
from data_manager import test_connection, create_timeseries_from_csv_columns, import_csv_data_selective, delete_timeseries

# 全局变量存储当前处理的文件信息和导入进度
current_file_info = {}
import_progress = {
    'is_importing': False,
    'percentage': 0,
    'processed_records': 0,
    'total_records': 0,
    'completed_batches': 0,
    'total_batches': 0,
    'status': '未开始',
    'start_time': None
}
progress_lock = threading.Lock()

def update_progress(percentage=None, processed=None, total=None, batches=None, status=None):
    """更新导入进度"""
    global import_progress
    with progress_lock:
        if percentage is not None:
            import_progress['percentage'] = percentage
        if processed is not None:
            import_progress['processed_records'] = processed
        if total is not None:
            import_progress['total_records'] = total
        if batches is not None:
            import_progress['completed_batches'] = batches
        if status is not None:
            import_progress['status'] = status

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
            
            # 读取CSV文件获取列名
            try:
                file_info = _process_uploaded_file(filepath, filename)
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
    global current_file_info, import_progress
    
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
        if not _validate_import_parameters(import_mode, batch_size, max_workers):
            return jsonify({'error': '参数验证失败'}), 400
        
        # 重置进度
        _reset_import_progress()
        
        # 测试IoTDB连接
        session = test_connection()
        if session is None:
            update_progress(status='IoTDB连接失败')
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            # 执行导入流程
            total_imported, total_records = _execute_import_process(
                session, selected_columns, import_mode, clear_existing, 
                batch_size, max_workers
            )
            
            update_progress(100, total_imported, total_records, status='导入完成')
            
            return jsonify({
                'success': True,
                'message': f'数据导入完成！共导入 {total_imported}/{total_records} 条记录',
                'imported_count': total_imported,
                'total_count': total_records,
                'selected_columns': selected_columns
            })
            
        except Exception as e:
            update_progress(status=f'导入失败: {str(e)}')
            return jsonify({'error': f'导入过程中出错: {str(e)}'}), 500
        finally:
            session.close()
            with progress_lock:
                import_progress['is_importing'] = False
            
    except Exception as e:
        update_progress(status=f'导入失败: {str(e)}')
        with progress_lock:
            import_progress['is_importing'] = False
        return jsonify({'error': f'导入失败: {str(e)}'}), 500

def get_import_progress():
    """获取导入进度"""
    global import_progress
    with progress_lock:
        return jsonify({
            'success': True,
            'progress': import_progress.copy()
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

def verify_data():
    """验证数据导入情况"""
    try:
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            verification_result = _perform_data_verification(session)
            
            return jsonify({
                'success': True,
                'verification': verification_result
            })
            
        except Exception as e:
            print(f"验证数据异常: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'验证数据失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'验证失败: {str(e)}'}), 500

# 辅助函数
def _process_uploaded_file(filepath, filename):
    """处理上传的文件"""
    # 先读取少量数据获取列名和基本信息
    df_sample = pd.read_csv(filepath, nrows=100)
    columns = df_sample.columns.tolist()
    
    # 获取总行数
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            row_count = sum(1 for line in f) - 1  # 减去标题行
    except UnicodeDecodeError:
        with open(filepath, 'r', encoding='gbk') as f:
            row_count = sum(1 for line in f) - 1
    
    # 分离date列和数据列
    date_columns = [col for col in columns if col.lower() == 'date']
    data_columns = [col for col in columns if col.lower() != 'date']
    
    return {
        'filename': filename,
        'filepath': filepath,
        'columns': columns,
        'row_count': row_count,
        'date_columns': date_columns,
        'data_columns': data_columns,
        'total_columns': len(columns),
        'file_size_mb': round(os.path.getsize(filepath) / (1024*1024), 2)
    }

def _validate_import_parameters(import_mode, batch_size, max_workers):
    """验证导入参数"""
    if import_mode == 'parallel':
        if not (100 <= batch_size <= 10000):
            return False
        if not (1 <= max_workers <= 16):
            return False
    return True

def _reset_import_progress():
    """重置导入进度"""
    global import_progress
    with progress_lock:
        import_progress = {
            'is_importing': True,
            'percentage': 0,
            'processed_records': 0,
            'total_records': 0,
            'completed_batches': 0,
            'total_batches': 0,
            'status': '开始导入...',
            'start_time': datetime.now()
        }

def _execute_import_process(session, selected_columns, import_mode, clear_existing, batch_size, max_workers):
    """执行导入流程"""
    global current_file_info
    
    update_progress(status='准备导入环境...')
    
    # 如果需要清除已有数据
    if clear_existing:
        update_progress(status='清除已有数据...')
        delete_timeseries(session, "storage_group")
    
    # 创建时间序列
    update_progress(status='创建时间序列...')
    create_timeseries_from_csv_columns(session, current_file_info['filepath'], selected_columns)
    
    # 导入数据
    update_progress(status='开始导入数据...')
    use_parallel = (import_mode == 'parallel')
    total_imported, total_records = import_csv_data_selective(
        session, 
        current_file_info['filepath'], 
        selected_columns,
        use_parallel=use_parallel,
        batch_size=batch_size,
        max_workers=max_workers,
        progress_callback=update_progress
    )
    
    return total_imported, total_records

def _perform_data_verification(session):
    """执行数据验证"""
    from utils.data_utils import convert_to_json_serializable
    
    verification_result = {
        'storage_groups': [],
        'devices': [],
        'timeseries': [],
        'sample_data': [],
        'summary': {}
    }
    
    # 检查存储组
    verification_result['storage_groups'] = _check_storage_groups(session)
    
    # 检查设备
    verification_result['devices'] = _check_devices(session)
    
    # 检查时间序列
    verification_result['timeseries'] = _check_timeseries(session)
    
    # 获取示例数据
    verification_result['sample_data'] = _get_sample_data(session, verification_result['devices'])
    
    # 统计信息
    verification_result['summary'] = {
        'storage_group_count': len(verification_result['storage_groups']),
        'device_count': len(verification_result['devices']),
        'timeseries_count': len(verification_result['timeseries']),
        'has_data': any(item.get('total_count', 0) > 0 for item in verification_result['sample_data'])
    }
    
    return convert_to_json_serializable(verification_result)

def _check_storage_groups(session):
    """检查存储组"""
    storage_groups = []
    try:
        sg_result = session.execute_query_statement("SHOW STORAGE GROUP")
        while sg_result.has_next():
            record = sg_result.next()
            sg_name = str(record.get_fields()[0])
            storage_groups.append(sg_name)
    except Exception as e:
        print(f"查询存储组失败: {e}")
    return storage_groups

def _check_devices(session):
    """检查设备"""
    devices = []
    try:
        devices_result = session.execute_query_statement("SHOW DEVICES root.noise_data.**")
        while devices_result.has_next():
            record = devices_result.next()
            device_path = str(record.get_fields()[0])
            devices.append(device_path)
    except Exception as e:
        print(f"查询设备失败: {e}")
    return devices

def _check_timeseries(session):
    """检查时间序列"""
    timeseries = []
    try:
        ts_result = session.execute_query_statement("SHOW TIMESERIES root.noise_data.**")
        while ts_result.has_next():
            record = ts_result.next()
            fields = record.get_fields()
            ts_info = {
                'path': str(fields[0]) if len(fields) > 0 else 'unknown',
                'alias': str(fields[1]) if len(fields) > 1 else 'unknown',
                'storage_group': str(fields[2]) if len(fields) > 2 else 'unknown',
                'data_type': str(fields[3]) if len(fields) > 3 else 'unknown',
                'encoding': str(fields[4]) if len(fields) > 4 else 'unknown',
                'compression': str(fields[5]) if len(fields) > 5 else 'unknown'
            }
            timeseries.append(ts_info)
    except Exception as e:
        print(f"查询时间序列失败: {e}")
    return timeseries

def _get_sample_data(session, devices):
    """获取示例数据"""
    from utils.data_utils import parse_device_value
    
    sample_data = []
    for device_path in devices[:3]:  # 只处理前3个设备
        try:
            # 统计数据量
            count_sql = f"SELECT count(*) FROM {device_path}"
            count_result = session.execute_query_statement(count_sql)
            total_count = 0
            if count_result.has_next():
                record = count_result.next()
                total_count = record.get_fields()[0].get_long_value()
            
            if total_count > 0:
                # 获取示例数据
                sample_sql = f"SELECT * FROM {device_path} LIMIT 5"
                sample_result = session.execute_query_statement(sample_sql)
                
                sample_records = []
                while sample_result.has_next():
                    record = sample_result.next()
                    timestamp = record.get_timestamp()
                    fields = record.get_fields()
                    
                    if len(fields) > 0:
                        try:
                            value = parse_device_value(fields[0])
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                value = float(value)
                            elif value is None:
                                value = "NULL"
                        except Exception as e:
                            value = f"解析错误: {str(e)}"
                    else:
                        value = "无字段数据"
                    
                    sample_records.append({
                        'timestamp': timestamp,
                        'readable_time': pd.to_datetime(timestamp, unit='ms').strftime('%Y-%m-%d %H:%M:%S'),
                        'value': value
                    })
                
                sample_data.append({
                    'device': device_path,
                    'total_count': total_count,
                    'records': sample_records
                })
            else:
                sample_data.append({
                    'device': device_path,
                    'total_count': 0,
                    'records': []
                })
                
        except Exception as e:
            print(f"获取 {device_path} 数据失败: {e}")
            sample_data.append({
                'device': device_path,
                'total_count': -1,
                'records': [],
                'error': str(e)
            })
    
    return sample_data
