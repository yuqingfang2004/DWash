from flask import request, jsonify
import threading
from datetime import datetime
from data_manager import test_connection
from utils.data_utils import convert_to_json_serializable, parse_device_value
from iotdb.utils.IoTDBConstants import TSDataType
import pandas as pd
import numpy as np
from scipy import interpolate
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 全局变量存储数据清洗进度
cleaning_progress = {
    'is_running': False,
    'overall_progress': 0,
    'overall_status': '未开始',
    'overall_completed': False,
    'current_device': None,
    'total_chunks': 0,
    'processed_chunks': 0,
    'point_anomalies_fixed': 0,
    'segment_anomalies_fixed': 0,
    'start_time': None
}
cleaning_progress_lock = threading.Lock()

def update_cleaning_progress(overall=None, overall_status=None, completed=None, point_fixed=None, segment_fixed=None, processed_chunks=None):
    """更新数据清洗进度"""
    global cleaning_progress
    with cleaning_progress_lock:
        if overall is not None:
            cleaning_progress['overall_progress'] = overall
        if overall_status is not None:
            cleaning_progress['overall_status'] = overall_status
        if completed is not None:
            cleaning_progress['overall_completed'] = completed
        if point_fixed is not None:
            cleaning_progress['point_anomalies_fixed'] += point_fixed
        if segment_fixed is not None:
            cleaning_progress['segment_anomalies_fixed'] += segment_fixed
        if processed_chunks is not None:
            cleaning_progress['processed_chunks'] = processed_chunks

def start_data_cleaning():
    """启动数据清洗"""
    try:
        data = request.get_json()
        device = data.get('device')
        chunk_size = data.get('chunk_size', 5000)
        window_size = data.get('window_size', 10)
        polynomial_degree = data.get('polynomial_degree', 2)
        
        if not device:
            return jsonify({'error': '请选择设备'}), 400
        
        if not (1000 <= chunk_size <= 20000):
            return jsonify({'error': '数据块大小应在1000-20000之间'}), 400
        
        global cleaning_progress
        with cleaning_progress_lock:
            if cleaning_progress['is_running']:
                return jsonify({'error': '数据清洗正在进行中，请稍候'}), 400
            
            # 重置清洗进度
            cleaning_progress = {
                'is_running': True,
                'overall_progress': 0,
                'overall_status': '正在准备...',
                'overall_completed': False,
                'current_device': device,
                'total_chunks': 0,
                'processed_chunks': 0,
                'point_anomalies_fixed': 0,
                'segment_anomalies_fixed': 0,
                'start_time': datetime.now()
            }
        
        # 启动后台清洗任务
        def cleaning_task():
            try:
                from api.cleaning_engine import perform_data_cleaning
                perform_data_cleaning(device, chunk_size, window_size, polynomial_degree)
            except Exception as e:
                print(f"清洗任务异常: {e}")
                update_cleaning_progress(overall_status=f'清洗失败: {str(e)}', completed=True)
            finally:
                with cleaning_progress_lock:
                    cleaning_progress['is_running'] = False
        
        thread = threading.Thread(target=cleaning_task)
        thread.daemon = True
        thread.start()
        
        # 获取总数据量
        total_data_points = _get_device_total_count(device)
        
        return jsonify({
            'success': True,
            'message': '数据清洗已启动',
            'total_data_points': total_data_points
        })
        
    except Exception as e:
        print(f"启动清洗异常: {e}")
        import traceback
        traceback.print_exc()
        with cleaning_progress_lock:
            cleaning_progress['is_running'] = False
        return jsonify({'error': f'启动清洗失败: {str(e)}'}), 500

def get_cleaning_progress():
    """获取清洗进度"""
    global cleaning_progress
    with cleaning_progress_lock:
        return jsonify({
            'success': True,
            'progress': cleaning_progress.copy()
        })

def get_cleaning_comparison():
    """获取清洗前后数据对比"""
    try:
        data = request.get_json()
        device = data.get('device')
        window_start = data.get('window_start', 0)
        window_size = data.get('window_size', 1000)
        
        if not device:
            return jsonify({'error': '请指定设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            result = _get_cleaning_comparison_data(session, device, window_start, window_size)
            serializable_result = convert_to_json_serializable(result)
            return jsonify({
                'success': True,
                'result': serializable_result
            })
            
        except Exception as e:
            print(f"获取清洗对比数据失败: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取对比数据失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取对比数据失败: {str(e)}'}), 500

def get_cleaning_statistics():
    """获取清洗统计信息"""
    try:
        data = request.get_json()
        device = data.get('device')
        
        if not device:
            return jsonify({'error': '请指定设备'}), 400
        
        session = test_connection()
        if session is None:
            return jsonify({'error': 'IoTDB连接失败'}), 500
        
        try:
            statistics = _calculate_cleaning_statistics(session, device)
            return jsonify({
                'success': True,
                'statistics': statistics
            })
            
        except Exception as e:
            print(f"获取清洗统计失败: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500
        finally:
            session.close()
            
    except Exception as e:
        return jsonify({'error': f'获取统计信息失败: {str(e)}'}), 500

# 辅助函数
def _get_device_total_count(device):
    """获取设备总数据量"""
    try:
        session = test_connection()
        if session is None:
            return 0
        
        try:
            device_path = f"root.noise_data.{device}"
            count_sql = f"SELECT count(value) FROM {device_path}"
            count_result = session.execute_query_statement(count_sql)
            total_data_points = 0
            if count_result.has_next():
                record = count_result.next()
                count_field = record.get_fields()[0]
                if hasattr(count_field, 'get_long_value'):
                    total_data_points = int(count_field.get_long_value())
                elif hasattr(count_field, 'get_int_value'):
                    total_data_points = int(count_field.get_int_value())
            return total_data_points
        finally:
            session.close()
    except Exception as e:
        print(f"获取数据量失败: {e}")
        return 0

def _get_cleaning_comparison_data(session, device, window_start, window_size):
    """获取清洗前后对比数据"""
    device_path = f"root.noise_data.{device}"
    
    # 查询原始数据
    original_sql = f"SELECT value FROM {device_path} ORDER BY time LIMIT {window_size} OFFSET {window_start}"
    original_result = session.execute_query_statement(original_sql)
    
    timestamps = []
    original_values = []
    
    while original_result.has_next():
        record = original_result.next()
        timestamp = record.get_timestamp()
        try:
            value = parse_device_value(record.get_fields()[0])
            timestamps.append(timestamp)
            original_values.append(float(value))
        except Exception as e:
            print(f"解析原始数值失败: {e}")
            continue
    
    # 查询清洗后数据
    cleaned_values = []
    if len(timestamps) > 0:
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        try:
            cleaned_sql = f"SELECT cleaned_value FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
            cleaned_result = session.execute_query_statement(cleaned_sql)
            
            cleaned_dict = {}
            while cleaned_result.has_next():
                record = cleaned_result.next()
                timestamp = record.get_timestamp()
                try:
                    value = parse_device_value(record.get_fields()[0])
                    cleaned_dict[timestamp] = float(value)
                except Exception as e:
                    print(f"解析清洗数值失败: {e}")
                    continue
            
            # 匹配时间戳
            for ts in timestamps:
                cleaned_values.append(cleaned_dict.get(ts, None))
        
        except Exception as e:
            print(f"查询清洗数据失败: {e}")
            cleaned_values = [None] * len(timestamps)
    
    # 查询异常标志
    statistical_flags = [0] * len(timestamps)
    ml_flags = [0] * len(timestamps)
    
    if len(timestamps) > 0:
        start_time = timestamps[0]
        end_time = timestamps[-1]
        
        statistical_flags = _get_anomaly_flags(session, device_path, "Statistical_ZScore", timestamps, start_time, end_time)
        ml_flags = _get_anomaly_flags(session, device_path, "ML_IsolationForest", timestamps, start_time, end_time)
    
    return {
        'timestamps': timestamps,
        'original_values': original_values,
        'cleaned_values': cleaned_values,
        'statistical_flags': statistical_flags,
        'ml_flags': ml_flags
    }

def _get_anomaly_flags(session, device_path, flag_column, timestamps, start_time, end_time):
    """获取异常标志"""
    try:
        sql = f"SELECT {flag_column} FROM {device_path} WHERE time >= {start_time} AND time <= {end_time}"
        result = session.execute_query_statement(sql)
        
        flag_dict = {}
        while result.has_next():
            record = result.next()
            timestamp = record.get_timestamp()
            try:
                flag_field = record.get_fields()[0]
                if hasattr(flag_field, 'get_int_value'):
                    flag = int(flag_field.get_int_value())
                elif hasattr(flag_field, 'get_long_value'):
                    flag = int(flag_field.get_long_value())
                else:
                    flag_value = parse_device_value(flag_field)
                    flag = int(float(flag_value)) if flag_value is not None else 0
                
                flag_dict[timestamp] = flag
            except Exception as e:
                print(f"解析异常标志失败: {e}")
                flag_dict[timestamp] = 0
        
        # 匹配时间戳
        flags = []
        for ts in timestamps:
            flags.append(flag_dict.get(ts, 0))
        
        return flags
        
    except Exception as e:
        print(f"查询异常标志失败: {e}")
        return [0] * len(timestamps)

def _calculate_cleaning_statistics(session, device):
    """计算清洗统计信息"""
    device_path = f"root.noise_data.{device}"
    
    # 统计原始数据总数
    count_sql = f"SELECT count(value) FROM {device_path}"
    count_result = session.execute_query_statement(count_sql)
    total_points = 0
    if count_result.has_next():
        record = count_result.next()
        count_field = record.get_fields()[0]
        if hasattr(count_field, 'get_long_value'):
            total_points = int(count_field.get_long_value())
        elif hasattr(count_field, 'get_int_value'):
            total_points = int(count_field.get_int_value())
    
    # 统计异常点数量
    statistical_anomalies = _count_anomalies(session, device_path, "Statistical_ZScore")
    ml_anomalies = _count_anomalies(session, device_path, "ML_IsolationForest")
    both_anomalies = _count_both_anomalies(session, device_path)
    
    # 统计清洗后数据数量
    cleaned_count = _count_cleaned_data(session, device_path)
    
    return {
        'total_points': int(total_points),
        'statistical_anomalies': int(statistical_anomalies),
        'ml_anomalies': int(ml_anomalies),
        'both_anomalies': int(both_anomalies),
        'cleaned_points': int(cleaned_count),
        'cleaning_rate': (cleaned_count / total_points * 100) if total_points > 0 else 0
    }

def _count_anomalies(session, device_path, flag_name):
    """统计异常点数量"""
    try:
        sql = f"SELECT count({flag_name}) FROM {device_path} WHERE {flag_name} = 1"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                return int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                return int(count_field.get_int_value())
            else:
                return 0
    except Exception as e:
        print(f"统计异常点失败: {e}")
    return 0

def _count_both_anomalies(session, device_path):
    """统计两种方法都检出的异常点"""
    try:
        sql = f"SELECT count(*) FROM {device_path} WHERE Statistical_ZScore = 1 AND ML_IsolationForest = 1"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                return int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                return int(count_field.get_int_value())
            else:
                return 0
    except Exception as e:
        print(f"统计共同异常点失败: {e}")
        return 0
    return 0

def _count_cleaned_data(session, device_path):
    """统计清洗后数据数量"""
    try:
        sql = f"SELECT count(cleaned_value) FROM {device_path}"
        result = session.execute_query_statement(sql)
        if result.has_next():
            record = result.next()
            count_field = record.get_fields()[0]
            if hasattr(count_field, 'get_long_value'):
                return int(count_field.get_long_value())
            elif hasattr(count_field, 'get_int_value'):
                return int(count_field.get_int_value())
            else:
                return 0
    except Exception as e:
        print(f"统计清洗数据失败: {e}")
    return 0
